// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ADIOS2IO.hpp
 * @brief ADIOS2-based I/O for MaterialField, L-BFGS history, and Adam state
 *
 * All ranks write to a single .bp file using ADIOS2 parallel I/O (BP5 engine).
 * Each rank writes its local elements as a contiguous block.
 *
 * Data layout per .bp file:
 *   Variable "data": shape {ne_global * nglly * ngllx} (1D flat)
 *   Each rank writes {ne_local * nglly * ngllx} starting at its offset
 *   Attributes: ne_global, ngllx, nglly [, ngllz], nprocs [, quantity];
 *   `ngllz` in 3D only
 *   Variable "ne_local": one entry per writing rank
 *
 * An older layout wrote an isotropic 3D model as (ne, ngllx*nglly*ngllz, 1)
 * with no `ngllz`. Such a file still reads, as the 3D field it holds.
 */

#ifndef SEM_ADIOS2IO_HPP
#define SEM_ADIOS2IO_HPP

#include "material/MaterialField.hpp"
#include <mfem.hpp>
#include <mpi.h>
#include <map>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace SEM {

/**
 * @brief Save a MaterialField to a .bp file (all ranks write in parallel)
 *
 * The dimensions share one schema; a 3D field's file also has the attribute
 * `ngllz`, which is how a reader tells the two apart.
 *
 * @param filename  Output .bp path
 * @param var_name  Variable name inside BP file (e.g., "data")
 * @param field     MaterialField to save (local partition)
 * @param comm      MPI communicator
 * @param quantity  What the values are, e.g. "qinv". Written as the `quantity`
 *                  attribute when non-empty, and checked by a loader that asks
 *                  for it. Use this wherever the same field could plausibly be
 *                  stored under more than one convention — `qinv_kappa.bp`
 *                  holds 1/Q while the material holds Q, so the file says so
 *                  itself rather than relying on its name. See
 *                  `Q_PARAMETERISATION.md`.
 */
template <int Dim>
void SaveFieldBP(const std::string& filename,
                 const std::string& var_name,
                 const MaterialFieldT<Dim>& field,
                 MPI_Comm comm,
                 const std::string& quantity = "");

/// What a field .bp declares about itself, read without its values.
struct FieldHeaderBP {
    int ngllx = 0, nglly = 0;
    int ngllz = 0;          ///< 0 for a 2D field
    int ne_local = 0;       ///< this rank's elements in the stored partition
    std::string quantity;   ///< "" when the file carries none
    int PerElement() const { return ngllx * nglly * (ngllz > 0 ? ngllz : 1); }
};

/**
 * @brief A field's header: shape, quantity and this rank's element count.
 *
 * One open, no values read. Refuses, as every reader here does, a file written
 * at another rank count and one whose ranks' parts do not add up to the
 * element count it declares.
 */
FieldHeaderBP ReadFieldHeaderBP(const std::string& filename, MPI_Comm comm);

/// Write @a values, this rank's `header.ne_local` elements of the header's
/// shape, under its `quantity` (none when empty): a field rewritten in the
/// layout of a template whose header was read once.
void SaveFieldShapedBP(const std::string& filename,
                       const std::string& var_name,
                       const FieldHeaderBP& header,
                       const mfem::Vector& values,
                       MPI_Comm comm);

/// What a material's exported parameters are handed to: the file's name, its
/// `quantity` and the values.
template <class Field>
using ExportSink = std::function<void(const std::string& name,
                                      const std::string& quantity,
                                      const Field& values)>;

/// The sink that writes each parameter to <dir>/<name>.bp.
template <class Field>
ExportSink<Field> WriteFieldsBP(const std::string& dir, MPI_Comm comm) {
    return [dir, comm](const std::string& name, const std::string& quantity,
                       const Field& values) {
        SaveFieldBP(dir + "/" + name + ".bp", "data", values, comm, quantity);
    };
}

/**
 * @brief Load a MaterialField from a .bp file (all ranks read in parallel)
 *
 * Reads per-rank ne_local, ngllx, nglly from the .bp file metadata
 * to reconstruct the exact partition used when saving.
 * Must be called with the same number of MPI ranks as when saved.
 *
 * @param filename  Input .bp path
 * @param var_name  Variable name inside BP file (e.g., "data")
 * @param comm      MPI communicator
 * @param expect_quantity  When non-empty, the file's `quantity` attribute must
 *                  equal this. A file with no such attribute is rejected too:
 *                  it predates the tag and so follows the older convention.
 * @return MaterialField with local partition data
 */
MaterialField LoadFieldBP(const std::string& filename,
                          const std::string& var_name,
                          MPI_Comm comm,
                          const std::string& expect_quantity = "");

/**
 * @brief One read per file, for a material that names a .bp file more than once
 *
 * An FWI model given band by band (`by_attribute_mixed` with `mode: adios2`)
 * names the same whole-mesh files in every band. This reads each
 * (file, quantity) once and hands out the same field. A `qinv` field is
 * returned as Q (Q_PARAMETERISATION.md), so
 * the conversion is applied once as well.
 */
class FieldBPCache {
public:
    explicit FieldBPCache(MPI_Comm comm) : comm_(comm) {}
    std::shared_ptr<MaterialField> Get(const std::string& filename,
                                       const std::string& quantity);
private:
    MPI_Comm comm_;
    std::map<std::pair<std::string, std::string>,
             std::shared_ptr<MaterialField>> fields_;
};

/// 3D counterpart. A 2D field is refused.
MaterialField3D LoadFieldBP3D(const std::string& filename,
                              const std::string& var_name,
                              MPI_Comm comm,
                              const std::string& expect_quantity = "");

/**
 * @brief Rewrite a field under the GLL shape the file it came from declares
 *
 * The tools load a field with `LoadFieldBP` and write it back with
 * `SaveFieldBP`, and that pair does not round-trip a 3D field. `LoadFieldBP`
 * builds a 2D `MaterialField(ne, ngllx, nglly)` and then assigns the flat
 * buffer into it, which resizes the buffer without changing the declared
 * shape: the values are all there, and the object says there are (N+1)^2 of
 * them per element when there are (N+1)^3. `SaveFieldBP` takes its count from
 * the declared shape, so it wrote a fifth of an order-4 field and returned 0.
 *
 * Rather than teach every tool to dispatch on the dimension, this reads the
 * shape back off `like_file` -- the tool's own input, which it already has --
 * and writes through the dimension that matches it. A tool that transforms
 * values in place keeps the shape it was handed, which is what it means.
 *
 * @param like_file  The .bp this field was loaded from; whether it is a 3D
 *                   field decides how the output is written. From a 3D model
 *                   in the older packed layout the output is a 3D field.
 */
void SaveFieldLikeBP(const std::string& filename,
                     const std::string& var_name,
                     const MaterialField& field,
                     const std::string& like_file,
                     MPI_Comm comm,
                     const std::string& quantity = "");

/// The GLL points along z of a 3D field .bp, or 0 for a 2D one.
int ReadFieldNgllzBP(const std::string& filename, MPI_Comm comm);

/// What a field .bp says it holds, or "" when it carries no `quantity`.
///
/// A tool that rewrites a field must pass this from its input to its output.
/// Being agnostic about what a field *means* is what makes these tools
/// reusable; dropping what the file *says* it is turns that into a silent
/// loss, and the next reader that asks for a quantity would reject a file
/// that is in fact correct.
std::string ReadFieldQuantityBP(const std::string& filename, MPI_Comm comm);

/**
 * @brief Load a field .bp as raw per-rank data, 2D or 3D
 *
 * @param[out] ne_local  Elements owned by this rank, from the stored partition
 * @param[out] per_elem  Values per element
 * @param expect_quantity  As LoadFieldBP's
 * @return Flat data for this rank, of size ne_local * per_elem
 */
mfem::Vector LoadFieldFlatBP(const std::string& filename,
                             const std::string& var_name,
                             MPI_Comm comm,
                             int& ne_local, int& per_elem,
                             const std::string& expect_quantity = "");

/**
 * @brief Save L-BFGS history vectors to a .bp file
 *
 * @param filename   Output .bp path
 * @param s          Step vectors s_k = x_{k+1} - x_k
 * @param y          Gradient difference vectors y_k = g_{k+1} - g_k
 * @param iteration  Current iteration number
 * @param comm       MPI communicator
 */
void SaveLBFGSHistoryBP(const std::string& filename,
                        const std::vector<mfem::Vector>& s,
                        const std::vector<mfem::Vector>& y,
                        int iteration, MPI_Comm comm);

/**
 * @brief L-BFGS history loaded from a .bp file
 */
struct LBFGSHistory {
    std::vector<mfem::Vector> s;  ///< Step vectors
    std::vector<mfem::Vector> y;  ///< Gradient difference vectors
    int iteration;                ///< Iteration number when saved
};

/**
 * @brief Load L-BFGS history from a .bp file
 *
 * @param filename  Input .bp path
 * @param comm      MPI communicator
 * @return LBFGSHistory with vectors and iteration number
 */
LBFGSHistory LoadLBFGSHistoryBP(const std::string& filename, MPI_Comm comm);

/**
 * @brief Adam optimizer state
 */
struct AdamState {
    mfem::Vector m;  ///< First moment estimate
    mfem::Vector v;  ///< Second moment estimate
    int iteration;  ///< Step count k (for bias correction: 1-β^k)
};

/**
 * @brief Save Adam optimizer state to a .bp file
 */
void SaveAdamStateBP(const std::string& filename,
                     const mfem::Vector& m, const mfem::Vector& v,
                     int iteration, MPI_Comm comm);

/**
 * @brief Load Adam optimizer state from a .bp file
 */
AdamState LoadAdamStateBP(const std::string& filename, MPI_Comm comm);

}  // namespace SEM

#endif  // SEM_ADIOS2IO_HPP
