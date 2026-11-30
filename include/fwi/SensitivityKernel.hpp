// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SensitivityKernel.hpp
 * @brief Sensitivity kernel base class for FWI
 *
 * Accumulates sensitivity kernels from forward and adjoint wavefields.
 * Material-specific subclasses implement the actual kernel computation.
 *
 * For isotropic acoustic the bare sums s_vp = -Σ_t p̈_fwd · p_adj · dt and
 * s_rho = -Σ_t ∇p_fwd · ∇p_adj · dt are taken by the material's
 * ChainToParameters to K_Vp and K_ρ at fixed Vp (IsotropicChainRule.hpp).
 */

#ifndef SEM_SENSITIVITY_KERNEL_HPP
#define SEM_SENSITIVITY_KERNEL_HPP

#include <mfem.hpp>
#include <cmath>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"

namespace SEM {

/// The `_src<NNN>` every per-shot kernel and Hessian file name carries.
inline std::string SourceSuffix(int source_id) {
    std::ostringstream oss;
    oss << "_src" << std::setfill('0') << std::setw(3) << source_id;
    return oss.str();
}

using mfem::real_t;
using mfem::Vector;
using mfem::ParMesh;
using mfem::ParFiniteElementSpace;
using mfem::ParGridFunction;

/**
 * @brief The units a kernel was accumulated in, for a run solved in scaled
 *        units (simulation.scaling: auto).
 *
 * Every kernel and pseudo-Hessian here is a time integral of a product of
 * fields: forward times adjoint for a kernel, forward times forward for a
 * Hessian. The fields are handed over in the units of the time loop, so the
 * sums are kept in those units -- near 1, where a single-precision product
 * does not underflow -- and Save multiplies them back to SI, once. Each sum
 * says which forward field it takes: the displacement-like one (no time
 * derivative) or the acceleration (two). The geometry and the materials are
 * in SI throughout; the one other unit is the stiffness one, for a sum over
 * the operator's own stiffness action. All 1 for an unscaled run.
 */
class KernelUnits {
public:
    void SetUnits(double forward_field, double adjoint_field, double time,
                  double stiffness) {
        fwd_unit_ = forward_field;
        adj_unit_ = adjoint_field;
        time_unit_ = time;
        stiffness_unit_ = stiffness;
    }

protected:
    /// A forward field with `fwd_derivs` time derivatives, times the adjoint.
    double KernelUnit(int fwd_derivs) const {
        return fwd_unit_ * adj_unit_ / std::pow(time_unit_, fwd_derivs);
    }
    /// The operator's stiffness unit. A sum that takes the stiffness action
    /// itself -- the viscoacoustic memory drive is K phi, moduli included --
    /// carries it on top of the field units.
    double StiffnessUnit() const { return stiffness_unit_; }
    /// The same forward field, squared.
    double HessianUnit(int fwd_derivs) const {
        const double f = fwd_unit_ / std::pow(time_unit_, fwd_derivs);
        return f * f;
    }
    /// A copy of `v` in SI.
    static Vector InUnits(const Vector& v, double unit) {
        Vector out(v.Size());
        const real_t* src = v.HostRead();
        real_t* dst = out.HostWrite();
        const real_t u = static_cast<real_t>(unit);
        for (int i = 0; i < v.Size(); i++) { dst[i] = src[i] * u; }
        return out;
    }

private:
    double fwd_unit_ = 1.0;
    double adj_unit_ = 1.0;
    double time_unit_ = 1.0;
    double stiffness_unit_ = 1.0;
};

/**
 * @brief What an attenuating run adds to one step's accumulation
 *
 * Handed to `Accumulate` with the step's own fields, so the memory term is
 * formed in the same element pass as the rest of the kernel rather than in a
 * second launch that gathers and differentiates the same fields again.
 * Absent (nullptr) without attenuation, and every kernel that does not handle
 * attenuation ignores it.
 *
 * This is NOT only about a Q kernel. Under attenuation the *moduli*
 * kernels are wrong without it, because the memory variables enter the
 * stress multiplied by the moduli:
 *
 *     sigma_xx = kappa*ekk + 2*mu*d11 - sum_l (kappa*m1_l + mu*m2_l)
 *
 * so `d sigma/d lambda` is `ekk - sum_l m1_l`, not `ekk`. The step's own
 * fields only ever give `ekk`. Verified against finite differences by
 * `test/consistency/test_visco_kernel_fd.py`, which carries the numbers.
 *
 * At the same time index as the step's own adjoint field. The stress of
 * step n reads the memory of step n (the memory is advanced first in the
 * same pass), so the discrete gradient pairs M^n with lambda^n and the
 * adjoint memory N^n with e(u^n): AdjointSide::Accumulate hands over the
 * adjoint field and memory as they are. (While the stress read the previous
 * step's memory, both pairs were one step apart and the sweep kept copies a
 * step behind; that order was first order in dt.)
 *
 * The acoustic kernels (IsotropicAcousticSensitivity2D/3D) do not read
 * `adj_mem`: they drive their own xi recursion from `adj_p`, lambda^n,
 * advancing xi before accumulating so that z1 + z2 is Xi^n
 * (see IsotropicAcousticSensitivity2D::AccumulateKernel).
 * `test/consistency/test_visco_acoustic_kernel_fd.py` checks it.
 *
 * On the first step both adjoint fields are zero, which is the right
 * terminal condition: there is no lambda past the end of the record.
 */
struct AttenuationFields {
    /// Forward memory variables of the step, read live off the operator.
    const Vector& fwd_mem;
    /// Adjoint wavefield of the same step.
    const Vector& adj_p;
    /// Adjoint memory variables of the same step.
    const Vector& adj_mem;
};

/**
 * @brief Base class for sensitivity kernels, 2D and 3D
 *
 * Subclasses implement material-specific kernel accumulation; the
 * interface does not depend on the dimension.
 */
class SensitivityKernelBase : public KernelUnits {
public:
    virtual ~SensitivityKernelBase() = default;

    /**
     * @brief Accumulate kernel contribution for one time step
     *
     * @param fwd_p Forward wavefield (pressure/displacement) at step n+1
     * @param fwd_a Forward acceleration (p̈ for acoustic)
     * @param adj_p Adjoint wavefield
     * @param dt Time step
     * @param att The attenuation fields of the step, nullptr without
     *            attenuation (see AttenuationFields)
     */
    virtual void Accumulate(const Vector& fwd_p, const Vector& fwd_a,
                            const Vector& adj_p, real_t dt,
                            const AttenuationFields* att = nullptr) = 0;

    /**
     * @brief Save kernels to files
     * @param dir Output directory
     * @param mesh Mesh for ParGridFunction output
     * @param source_id Source identifier
     */
    virtual void Save(const std::string& dir, ParMesh& mesh,
                      int source_id) = 0;

    /**
     * @brief Reset kernels to zero (for next source)
     */
    virtual void Reset() = 0;

    /**
     * @brief Save pseudo-Hessian diagonal to files
     * @param dir Output directory
     * @param mesh Mesh for output
     * @param source_id Source identifier
     */
    virtual void SaveHessian(const std::string& dir, ParMesh& mesh,
                             int source_id) = 0;

    /**
     * @brief Reset pseudo-Hessian to zero (for next source)
     */
    virtual void ResetHessian() = 0;
    /// `inversion.pseudo_hessian: none`: free the pseudo-Hessian and stop
    /// accumulating it; SaveHessian then writes nothing. The kernels are
    /// unchanged -- the Hessian terms only ever add to their own arrays.
    virtual void DropHessian() = 0;

    /**
     * @brief Get number of GLL points per direction
     */
    virtual int Ngll() const = 0;

    /// Handed every field Save and SaveHessian write: its path, as written,
    /// and its data, element by element in this kernel's mesh order. The
    /// coupled inversion assembles its parent-mesh fields from what the two
    /// sides hand it, instead of reading back the files they wrote.
    using FieldSink = std::function<void(const std::string& path,
                                         const mfem::Vector& data)>;
    void SetFieldSink(FieldSink sink) { field_sink_ = std::move(sink); }

protected:
    /// SaveFieldBP, and the field to the sink when one is set.
    template <class Field>
    void WriteField(const std::string& path, const std::string& var,
                    const Field& field, MPI_Comm comm) const {
        SaveFieldBP(path, var, field, comm);
        if (field_sink_) { field_sink_(path, field.Data()); }
    }

    /// One field per parameter of the medium, `<prefix><name><suffix>.bp`:
    /// what the material's ChainToParameters gave, in ParameterNames order.
    template <int Dim>
    void WriteParameters(const std::string& prefix, const std::vector<std::string>& names,
                         const std::vector<Vector>& values, int source_id, int ne,
                         MPI_Comm comm) const {
        const int n = Ngll();
        for (size_t j = 0; j < names.size(); j++) {
            const std::string path = prefix + names[j] + SourceSuffix(source_id) + ".bp";
            if constexpr (Dim == 2) {
                MaterialField f(ne, n, n);
                f.Data() = values[j];
                WriteField(path, "data", f, comm);
            } else {
                MaterialField3D f(ne, n, n, n);
                f.Data() = values[j];
                WriteField(path, "data", f, comm);
            }
        }
    }

private:
    FieldSink field_sink_;
};

}  // namespace SEM

#endif  // SEM_SENSITIVITY_KERNEL_HPP
