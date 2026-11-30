// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Scales.cpp
 * @brief The units a scaled run is solved in. See simulation/Scales.hpp.
 */

#include "simulation/Scales.hpp"

#include "material/AcousticMaterialBase.hpp"
#include "material/ElasticMaterialBase.hpp"

#include <mfem.hpp>

#include <cmath>
#include <algorithm>
#include <iomanip>
#include <limits>

namespace SEM {

double RoundToPowerOfTwo(double x) {
    MFEM_VERIFY(x > 0.0 && std::isfinite(x),
                "a unit has to be a positive finite number, got " << x);
    return std::ldexp(1.0, static_cast<int>(std::lround(std::log2(x))));
}

void Scales::Print(std::ostream& os) const {
    if (!enabled) {
        os << "Scaling: off (solved in SI)\n";
        return;
    }
    os << "Scaling: auto (units are powers of two)\n"
       << std::scientific << std::setprecision(6)
       << "  length    L    = " << length << " m\n"
       << "  time      T    = " << time << " s\n"
       << "  velocity  L/T  = " << Velocity() << " m/s\n"
       << "  density   rho0 = " << density << " kg/m^3\n"
       << "  amplitude U    = " << amplitude << " m\n"
       << std::defaultfloat;
}

void ScaleSurvey::AddElementSize(double h) {
    MFEM_VERIFY(h > 0.0 && std::isfinite(h),
                "an element of size " << h << " has no scale");
    log_size_sum_ += std::log(h);
    elements_++;
}

Scales ScaleSurvey::Finish(MPI_Comm comm) const {
    double log_sum = 0.0;
    long long n = 0;
    double v = 0.0, rho = 0.0;
    MPI_Allreduce(&log_size_sum_, &log_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(&elements_, &n, 1, MPI_LONG_LONG, MPI_SUM, comm);
    MPI_Allreduce(&max_velocity_, &v, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&max_density_, &rho, 1, MPI_DOUBLE, MPI_MAX, comm);
    MFEM_VERIFY(n > 0, "scaling: the mesh has no elements");
    MFEM_VERIFY(v > 0.0, "scaling: no material has a positive velocity");
    MFEM_VERIFY(rho > 0.0, "scaling: no material has a positive density");

    Scales s;
    s.enabled = true;
    s.length  = RoundToPowerOfTwo(std::exp(log_sum / static_cast<double>(n)));
    s.time    = RoundToPowerOfTwo(s.length / v);
    s.density = RoundToPowerOfTwo(rho);
    return s;
}

void SurveyMesh(ScaleSurvey& survey, mfem::ParMesh& mesh) {
    const double inv_dim = 1.0 / mesh.Dimension();
    for (int e = 0; e < mesh.GetNE(); e++) {
        survey.AddElementSize(std::pow(mesh.GetElementVolume(e), inv_dim));
    }
}

namespace {

double MaxOf(const mfem::Vector& v) {
    const mfem::real_t* d = v.HostRead();
    double m = 0.0;
    for (int i = 0; i < v.Size(); i++) { m = std::max(m, double(d[i])); }
    return m;
}

double MinPositiveOf(const mfem::Vector& v) {
    const mfem::real_t* d = v.HostRead();
    double m = std::numeric_limits<double>::infinity();
    for (int i = 0; i < v.Size(); i++) {
        if (d[i] > 0) { m = std::min(m, double(d[i])); }
    }
    return m;
}

}  // namespace

void SurveyMaterial(ScaleSurvey& survey, const MaterialBase& material) {
    for (int e = 0; e < material.NumElements(); e++) {
        survey.AddVelocity(material.GetElementMaxVelocity(e));
    }
    // The acoustic materials keep 1/rho, which is what their stiffness takes.
    if (auto* m = dynamic_cast<const ElasticMaterialBase2D*>(&material)) {
        survey.AddDensity(MaxOf(m->Rho().Data()));
    } else if (auto* m = dynamic_cast<const ElasticMaterialBase3D*>(&material)) {
        survey.AddDensity(MaxOf(m->Rho().Data()));
    } else if (auto* m = dynamic_cast<const AcousticMaterialBase2D*>(&material)) {
        survey.AddDensity(1.0 / MinPositiveOf(m->InvRho().Data()));
    } else if (auto* m = dynamic_cast<const AcousticMaterialBase3D*>(&material)) {
        survey.AddDensity(1.0 / MinPositiveOf(m->InvRho().Data()));
    } else {
        MFEM_ABORT("scaling: a material that is neither elastic nor acoustic");
    }
}

double AmplitudeScale(double peak_over_stiffness, MPI_Comm comm) {
    double peak = 0.0;
    MPI_Allreduce(&peak_over_stiffness, &peak, 1, MPI_DOUBLE, MPI_MAX, comm);
    return (peak > 0.0) ? RoundToPowerOfTwo(peak) : 1.0;
}

}  // namespace SEM
