// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file FieldDft.cpp
 * @brief `dft:` -- the running field DFTs an explicit (reciprocity) Jacobian reads
 */

#include "simulation/FieldDft.hpp"

#include "fwi/PotentialDFT2D.hpp"
#include "fwi/StrainDFT2D.hpp"
#include "material/AcousticMaterialBase.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"

#include <cmath>

namespace SEM {

namespace {

/// The strain DFT of a 2D isotropic elastic side, with the options `dft:`
/// asks for.
std::unique_ptr<StrainDFT2D> MakeStrainDFT(ParFiniteElementSpace& fes,
                                           const StrainDftConfig& c,
                                           const IsotropicElasticMaterial& m,
                                           const Scales& scales) {
    auto dft = std::make_unique<StrainDFT2D>(fes, c.frequencies, c.stride);
    if (c.displacement) dft->EnableDisplacement();
    if (c.q_memory) {
        // The memory a 1/Q perturbation moves, r_l = (dnorm_l/dq) / norm_l,
        // and the unrelaxed factor's dc/dq, from the fit the medium was
        // built with (band 0.1 f0 to 10 f0), as BornSource.
        MFEM_VERIFY(m.HasAttenuation(), "dft.q_memory: needs an attenuating medium");
        const int nu = m.AttenuationNumUnits();
        const real_t f0 = m.AttenuationF0();
        const real_t* Qk = m.Qkappa().Data().HostRead();
        const real_t* Qm = m.Qmu().Data().HostRead();
        const int n = m.Qkappa().Data().Size();
        QFitMemo fk(nu, QFitBandMin(f0), QFitBandMax(f0)), fm(nu, QFitBandMin(f0), QFitBandMax(f0));
        std::vector<double> rk(static_cast<size_t>(n) * nu), rm(rk.size()), dck(n),
            dcm(n);
        for (int i = 0; i < n; ++i) {
            const QFitMemo& a = fk.At(Qk[i]);
            const QFitMemo& b = fm.At(Qm[i]);
            dck[i] = a.p.d_unrelaxed_correction_d_qinv;
            dcm[i] = b.p.d_unrelaxed_correction_d_qinv;
            for (int l = 0; l < nu; ++l) {
                rk[static_cast<size_t>(i) * nu + l] = a.dnorm[l] / a.norm[l];
                rm[static_cast<size_t>(i) * nu + l] = b.dnorm[l] / b.norm[l];
            }
        }
        dft->EnableQMemory(std::move(rk), std::move(rm), std::move(dck), std::move(dcm));
    }
    if (scales.enabled) dft->SetFieldUnit(scales.FieldUnit(true));
    return dft;
}

/// The potential DFT of a 2D isotropic acoustic side. Lossless only.
std::unique_ptr<PotentialDFT2D> MakePotentialDFT(ParFiniteElementSpace& fes,
                                                 const StrainDftConfig& c,
                                                 const AcousticMaterialBase2D& m,
                                                 const Scales& scales) {
    MFEM_VERIFY(!m.HasAttenuation(),
        "dft: an attenuating acoustic medium is not reciprocal in the form the "
        "Jacobian uses (the memory multiplies the stiffness output node by "
        "node); lossless acoustic only");
    MFEM_VERIFY(!c.displacement && !c.q_memory,
        "dft.displacement and dft.q_memory are elastic; the acoustic transform "
        "has no options");
    auto dft = std::make_unique<PotentialDFT2D>(fes, c.frequencies, c.stride);
    if (scales.enabled) dft->SetUnits(scales.FieldUnit(false), scales.time);
    return dft;
}

/// `dft.file` under the run's output directory unless absolute; a coupled
/// run's `side` ("fluid" or "solid") goes before the extension.
std::string DftPath(const StrainDftConfig& c, const std::string& out_dir,
                    const std::string& side) {
    std::string path = c.file;
    if (!side.empty()) {
        const size_t dot = path.rfind('.');
        const size_t slash = path.rfind('/');
        const bool ext = dot != std::string::npos
                         && (slash == std::string::npos || dot > slash);
        path = ext ? path.substr(0, dot) + "_" + side + path.substr(dot)
                   : path + "_" + side;
    }
    if (path.empty() || path[0] != '/') path = out_dir + "/" + path;
    return path;
}

}  // namespace

/// One side's transform and what it reads at each step.
struct FieldDft::Side {
    std::string name;
    const mfem::ParGridFunction* u;
    const mfem::ParGridFunction* v;
    const mfem::ParGridFunction* a;

    // Strain: the operator's memory state, then the strains.
    std::unique_ptr<StrainDFT2D> strain;
    const IsotropicElasticMaterial* solid = nullptr;
    WaveOperator* op = nullptr;
    Vector att;

    // Potential: a less M^-1 F at the STF index of the state just stepped
    // (the operator's round(t/dt) on absolute time, as
    // AdjointSide::TakeForward), then the transforms.
    std::unique_ptr<PotentialDFT2D> potential;
    const AcousticMaterialBase2D* fluid = nullptr;
    PointSourceCollection* src = nullptr;
    const ParGridFunction* m_inv = nullptr;
    Vector a_int;
};

FieldDft::FieldDft(StrainDftConfig cfg, double dt) : cfg_(std::move(cfg)), dt_(dt) {}

FieldDft::~FieldDft() = default;

std::unique_ptr<FieldDft> FieldDft::FromConfig(const YamlConfig& cfg, real_t dt,
                                               const Scales& scales,
                                               const std::vector<DftSide>& sides) {
    const StrainDftConfig c = cfg.GetStrainDftConfig();
    if (!c.enabled) { return nullptr; }
    if (cfg.GetDimension() != 2) { MFEM_ABORT("dft: only 2D is implemented"); }
    const bool coupled = sides.size() > 1;
    std::unique_ptr<FieldDft> dft(new FieldDft(c, dt));
    for (const DftSide& s : sides) {
        auto side = std::make_unique<Side>();
        side->name = s.name;
        side->u = &s.u;
        side->v = &s.v;
        side->a = &s.a;
        const MaterialType type = s.material.GetType();
        if (type == MaterialType::IsotropicAcoustic) {
            // displacement and q_memory are the solid's options
            StrainDftConfig fluid_cfg = c;
            if (coupled) {
                fluid_cfg.displacement = false;
                fluid_cfg.q_memory = false;
            }
            side->fluid = static_cast<const AcousticMaterialBase2D*>(&s.material);
            side->potential = MakePotentialDFT(s.fes, fluid_cfg, *side->fluid, scales);
            side->src = s.sources;
            side->m_inv = s.op.InverseMassDiagonalPtr();
            MFEM_VERIFY(side->m_inv, "dft: the operator exposes no inverse mass");
        } else {
            MFEM_VERIFY(type == MaterialType::IsotropicElastic,
                        (coupled ? "dft: a coupled run's solid must be isotropic_elastic"
                                 : "dft: needs material.type isotropic_elastic or "
                                   "isotropic_acoustic"));
            side->solid = static_cast<const IsotropicElasticMaterial*>(&s.material);
            side->strain = MakeStrainDFT(s.fes, c, *side->solid, scales);
            side->op = &s.op;
            side->att.SetSize(s.op.AttenuationStateSize());
        }
        dft->sides_.push_back(std::move(side));
    }
    return dft;
}

void FieldDft::Accumulate(int step, double t) {
    for (const auto& s : sides_) {
        if (s->strain) {
            if (s->att.Size() > 0) s->op->GetAttenuationState(s->att);
            s->strain->Accumulate(step, t, dt_, *s->u, s->att);
        } else {
            const Vector& ai =
                s->src ? s->src->InternalAcceleration(
                             static_cast<int>(std::lround(t / dt_)), s->m_inv, *s->a,
                             s->a_int)
                       : *s->a;
            s->potential->Accumulate(step, t, dt_, *s->u, *s->v, ai);
        }
    }
}

void FieldDft::Write(const std::string& out_dir) const {
    for (const auto& s : sides_) {
        const std::string path = DftPath(cfg_, out_dir, s->name);
        if (s->strain) {
            s->strain->Write(path, dt_, s->solid);
        } else {
            s->potential->Write(path, dt_, s->fluid);
        }
    }
}

}  // namespace SEM
