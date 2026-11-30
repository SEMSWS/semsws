// SPDX-License-Identifier: GPL-3.0-or-later
// kernel_save_reset_test -- a sensitivity kernel can be written, reset and
// used again, on the device the run is on.
//
// Every kernel, 2D and 3D, with and without attenuation:
// accumulate three steps, Save and SaveHessian, Reset and ResetHessian, accumulate
// the same steps again, and the second Save must hand over the first one's
// fields bit for bit. The second ctest entry runs it on MFEM's debug device
// (SEMSWS_TEST_DEVICE=debug), which faults on an access its owner was not told
// of: the 2D anisotropic kernel's SaveHessian read an accumulator through an
// alias, and ResetHessian's device write then hit pages left protected.

#include "config/ConfigTypes.hpp"
#include "fwi/SensitivityKernel.hpp"
#include "fwi/SensitivityKernelFactory.hpp"
#include "material/MaterialFactory.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <unistd.h>

#include "Require.hpp"

using namespace SEM;
using namespace mfem;

namespace {

constexpr int kOrder = 3;

/// Smooth values, written where they are used.
void Fill(Vector& v, real_t phase) {
    real_t* h = v.HostWrite();
    for (int i = 0; i < v.Size(); i++) { h[i] = std::sin(real_t(0.17) * i + phase); }
    v.Read();
}

MaterialConfig Config(const std::string& type, int dim, bool attenuates) {
    MaterialConfig mc;
    mc.material_type = type;
    mc.format = "constant";
    mc.params = {{"vp", 3000.0}, {"rho", 2500.0}};
    if (type == "isotropic_elastic") { mc.params["vs"] = 1700.0; }
    if (type == "anisotropic_elastic") {
        mc.aniso_parameterization = "thomsen";
        mc.params = {{"vp0", 3000.0}, {"vs0", 1700.0}, {"epsilon", 0.1}, {"delta", 0.05},
                     {"tilt", 20.0}, {"rho", 2500.0}};
        if (dim == 3) { mc.params["gamma"] = 0.1; mc.params["azimuth"] = 10.0; }
    }
    if (attenuates) {
        mc.attenuation.enabled = true;
        mc.attenuation.f0 = 10.0;
        mc.attenuation.n_units = 3;
        mc.attenuation.qkappa = 60.0;
        mc.attenuation.qmu = 30.0;
    }
    return mc;
}

template <int Dim>
void Check(const std::string& type, bool attenuates) {
    // Several memory pages a field: the debug device protects whole pages, and
    // an alias the whole pages inside it.
    Mesh serial = Dim == 2
        ? Mesh::MakeCartesian2D(16, 12, Element::QUADRILATERAL, false, 300.0, 200.0)
        : Mesh::MakeCartesian3D(4, 4, 3, Element::HEXAHEDRON, 200.0, 200.0, 100.0);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(kOrder, Dim, BasisType::GaussLobatto);
    ParFiniteElementSpace scalar(&mesh, &fec);
    ParFiniteElementSpace vector(&mesh, &fec, Dim, Ordering::byNODES);
    ParFiniteElementSpace& fes = type == "isotropic_acoustic" ? scalar : vector;
    IntegrationRules rules(0, Quadrature1D::GaussLobatto);
    IntegrationRule line = rules.Get(Geometry::SEGMENT, 2 * kOrder - 1);
    const IntegrationRule ir = Dim == 2 ? IntegrationRule(line, line)
                                        : IntegrationRule(line, line, line);
    const auto material = material::CreateMaterial(Config(type, Dim, attenuates), scalar,
                                                   ir, Dim);
    const auto kernel = CreateSensitivityKernel<Dim>(*material, fes, true);

    Vector u(fes.GetVSize()), a(fes.GetVSize()), adj(fes.GetVSize());
    for (Vector* v : {&u, &a, &adj}) { v->UseDevice(true); }
    const std::string dir = (std::filesystem::temp_directory_path()
        / ("kernel_save_reset_" + std::to_string(::getpid()))).string();
    std::filesystem::create_directories(dir);
    std::map<std::string, Vector> first, second;
    auto pass = [&](std::map<std::string, Vector>& out) {
        for (int step = 0; step < 3; step++) {
            Fill(u, 0.1 + step);
            Fill(a, 1.3 + step);
            Fill(adj, 2.2 - step);
            kernel->Accumulate(u, a, adj, real_t(1e-3));
        }
        kernel->SetFieldSink([&](const std::string& path, const Vector& data) {
            out[path] = data;
        });
        kernel->Save(dir, mesh, 0);
        kernel->SaveHessian(dir, mesh, 0);
        kernel->SetFieldSink(nullptr);
        kernel->Reset();
        kernel->ResetHessian();
    };
    pass(first);
    pass(second);
    std::filesystem::remove_all(dir);

    REQUIRE(first.size() >= 4 && first.size() == second.size());
    for (auto& kv : first) {
        const Vector& x = kv.second;
        const Vector& y = second.at(kv.first);
        REQUIRE(x.Size() == y.Size() && x.Size() > 0);
        const real_t* p = x.HostRead();
        const real_t* q = y.HostRead();
        for (int i = 0; i < x.Size(); i++) { REQUIRE(p[i] == q[i]); }
    }
}

template <int Dim>
void CheckAll() {
    for (const std::string type : {"isotropic_acoustic", "isotropic_elastic",
                                   "anisotropic_elastic"}) {
        for (const bool attenuates : {false, true}) {
            if (mfem::Mpi::Root()) {
                std::printf("%s %dD%s\n", type.c_str(), Dim, attenuates ? " with Q" : "");
                std::fflush(stdout);
            }
            Check<Dim>(type, attenuates);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    Mpi::Init(argc, argv);
    Hypre::Init();
    const char* dev = std::getenv("SEMSWS_TEST_DEVICE");
    Device device(dev ? dev : "cpu");
    CheckAll<2>();
    CheckAll<3>();
    std::printf("kernel_save_reset_test: OK\n");
    return 0;
}
