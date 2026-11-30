// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file TimeIntegrator.cpp
 * @brief Implementation of time integrators
 */

#include "timeinteg/TimeIntegrator.hpp"
#include <mfem.hpp>
#include "util/Profiler.hpp"
#include "config/ConfigTypes.hpp"

namespace SEM {

// =============================================================================
// NewmarkCentralDifference
// =============================================================================

std::unique_ptr<ExplicitTimeIntegrator> CreateTimeScheme(const std::string& name,
                                                         real_t time_unit)
{
    std::unique_ptr<ExplicitTimeIntegrator> scheme;
    if (name == "newmark") {
        scheme = std::make_unique<NewmarkCentralDifference>();
    }
    MFEM_VERIFY(scheme, "unknown simulation.time_scheme '" << name << "'");
    if (time_unit != real_t(1)) { scheme->SetTimeUnit(time_unit); }
    return scheme;
}

void NewmarkCentralDifference::Advance(std::initializer_list<SchemeField> fields,
                                       real_t dt_loop,
                                       const std::function<void()>& solve) const
{
    constexpr real_t half = 0.5_r;
    const real_t half_dt = half * dt_loop;
    const real_t half_dt2 = half * dt_loop * dt_loop;
    {
        PROFILE_REGION_GPU("UpdateAndPredict");
        for (const SchemeField& f : fields) {
            const int N = f.u.Size();
            auto u = f.u.ReadWrite();
            auto v = f.v.ReadWrite();
            const auto a = f.a.Read();
            mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
                u[i] += dt_loop * v[i] + half_dt2 * a[i];
                v[i] += half_dt * a[i];
            });
        }
    }
    // v += dt/2 a and the taper go with the mass inversion, in one loop, where
    // the operator can take them there.
    for (const SchemeField& f : fields) { f.op.CarryStepEnd(f.u, f.v, half_dt); }
    solve();

    for (const SchemeField& f : fields) {
        if (!f.op.TakeBackStepEnd()) { continue; }
        {
            PROFILE_REGION_GPU("CorrectorStep");
            const int N = f.v.Size();
            auto v = f.v.ReadWrite();
            const auto a = f.a.Read();
            mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) { v[i] += half_dt * a[i]; });
        }
        f.op.ApplyCerjanTaper(f.u, f.v, f.a);
    }
}

void NewmarkCentralDifference::Init(WaveOperator& op, real_t t0, real_t /*dt*/) {
    op_ = &op;
    first_step_ = true;
    step_ = 0;
    op_->SetTime(t0);
}

void NewmarkCentralDifference::Step(
    ParGridFunction& u,
    ParGridFunction& dudt,
    ParGridFunction& dudt2,
    real_t t_next, real_t dt)
{
    if (first_step_) {
        // First step: zero initial conditions on GPU (not host!)
        // Host zeroing invalidates GPU data, causing GPU kernels to read stale zeros
        {
            PROFILE_REGION_GPU("InitializeFields");
            const int N = u.Size();
            auto u_data = u.Write();
            auto v_data = dudt.Write();
            auto a_data = dudt2.Write();
            mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
                u_data[i] = 0.0;
                v_data[i] = 0.0;
                a_data[i] = 0.0;
            });
        }

        first_step_ = false;
    } else {
        op_->SetTime(t_next);
        Advance({{*op_, u, dudt, dudt2}}, dt * inv_time_unit_,
                [&] { op_->ExplicitSolve(u, dudt, dudt2, dt); });
    }

    step_++;
}


}  // namespace SEM
