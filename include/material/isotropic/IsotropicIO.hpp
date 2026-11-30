// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicIO.hpp
 * @brief File I/O for isotropic materials, acoustic and elastic
 */

#ifndef SEM_ISOTROPIC_IO_HPP
#define SEM_ISOTROPIC_IO_HPP

#include "material/ADIOS2IO.hpp"
#include "material/MaterialFwd.hpp"
#include "material/isotropic/IsotropicInput.hpp"

#include <mfem.hpp>
#include <string>
#include <vector>

namespace SEM {

/**
 * @brief Read an attribute-based material file
 *
 * File format:
 * ```
 * # attribute vp [vs] rho [Qkappa [Qmu]]      vs and Qmu for a solid only
 * 1 3000.0 1732.0 2500.0
 * 2 2000.0 1000.0 2000.0
 * ```
 *
 * Plain `format: by_attribute` is the one table in the repo that is not read
 * through SEM::ColumnTable, and deliberately -- it is a key/value list, not a
 * lattice, so there is no ordering to recover and nothing to interpolate
 * between. The reasoning is in docs/gr/GR_TOMO_PLAN.md, under "Why plain
 * `by_attribute` stays on its own reader".
 *
 * Its columns are `attribute vp vs rho` (a fluid's `attribute vp rho`), then
 * `qkappa qmu` (`qkappa`) for attenuation, in that order -- or in any order
 * named by a first line `columns attribute vp vs rho ...`, as the anisotropic
 * table and the grid files are written.
 *
 * @param filename Path to attribute material file
 * @param elastic  A solid's file, with `vs` and `Qmu`
 * @param dim      The run's dimension, which a solid's bulk modulus depends on
 * @param[out] bands One constant band per row
 * @param read_Q If true, the rows must carry Q, and it is kept
 * @throws std::invalid_argument (config/ConfigError.hpp) for a file that is
 *         missing or empty, or a row that is not a material
 */
void ReadIsotropicAttributeMaterial(const std::string& filename, bool elastic, int dim,
                                    std::vector<IsotropicBand>& bands,
                                    bool read_Q = false);

/**
 * @brief Hand the parameters a model of the material is written in to @a sink,
 *        as (name, quantity, values), one after another
 *
 * vp, [vs,] rho and, when the material attenuates, qinv_kappa [and qinv_mu],
 * holding 1/Q. The velocities are the model's, at f0: the unrelaxed correction
 * the stored moduli carry is divided out.
 */
template <int Dim>
void ExportFields(const AcousticMaterialBaseT<Dim>& material,
                  const ExportSink<MaterialFieldT<Dim>>& sink);
template <int Dim>
void ExportFields(const ElasticMaterialBaseT<Dim>& material,
                  const ExportSink<MaterialFieldT<Dim>>& sink);

/**
 * @brief Export a material to ADIOS2 .bp files, as `format: adios2` reads it
 *
 * Each of ExportFields' parameters as <name>.bp.
 *
 * @param material    Acoustic or elastic material
 * @param export_dir  Directory to write output files
 * @param comm        MPI communicator
 */
template <class Material>
void ExportMaterialBP(const Material& material, const std::string& export_dir,
                      MPI_Comm comm) {
    ExportFields(material, WriteFieldsBP<typename Material::Field>(export_dir, comm));
}

}  // namespace SEM

#endif  // SEM_ISOTROPIC_IO_HPP
