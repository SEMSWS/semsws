// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file FieldDft.hpp
 * @brief `dft:` -- the running field DFTs an explicit (reciprocity) Jacobian reads
 *
 * The transforms themselves are fwi/'s (StrainDFT2D, PotentialDFT2D). What is
 * here is a run's use of them: which transform a side gets, the options and
 * units it is given, what it reads from the operator and the sources at each
 * step, and where it is written. That needs the operator, the sources and the
 * run's units, which sit above fwi/, so it is a part of the simulation
 * layer; semsws only asks for it and accumulates it from the step callback,
 * so the time loop is untouched.
 */

#ifndef SEM_FIELD_DFT_HPP
#define SEM_FIELD_DFT_HPP

#include "config/YamlConfig.hpp"
#include "material/MaterialBase.hpp"
#include "operator/Operator.hpp"
#include "simulation/Scales.hpp"
#include "srcrecv/Source.hpp"

#include <memory>
#include <string>
#include <vector>

namespace SEM {

/// One side of a run, as the field DFTs read it.
struct DftSide {
    std::string name;             ///< "" for the only side, "fluid" or "solid"
    mfem::ParFiniteElementSpace& fes;
    const MaterialBase& material;
    WaveOperator& op;
    PointSourceCollection* sources;  ///< null for none
    const mfem::ParGridFunction& u;
    const mfem::ParGridFunction& v;
    const mfem::ParGridFunction& a;
};

/// The DFTs of every side of one run: the potential of an isotropic acoustic
/// side (lossless only), the strain of an isotropic elastic one. 2D only.
class FieldDft {
public:
    /// The config's `dft:` over `sides`, or null when it has none. A coupled
    /// run's fluid takes no options: displacement and q_memory are the
    /// solid's.
    static std::unique_ptr<FieldDft> FromConfig(const YamlConfig& cfg, real_t dt,
                                                const Scales& scales,
                                                const std::vector<DftSide>& sides);
    ~FieldDft();

    /// Add the step the callback reports (0-based) at time `t`, from the
    /// sides' fields in the units of the time loop.
    void Accumulate(int step, double t);

    /// `dft.file` under `out_dir` unless absolute, a coupled side's name
    /// before the extension. Collective.
    void Write(const std::string& out_dir) const;

private:
    struct Side;
    FieldDft(StrainDftConfig cfg, double dt);
    StrainDftConfig cfg_;
    double dt_;
    std::vector<std::unique_ptr<Side>> sides_;
};

}  // namespace SEM

#endif  // SEM_FIELD_DFT_HPP
