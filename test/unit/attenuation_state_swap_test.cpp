// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file attenuation_state_swap_test.cpp
 * @brief SwapState trades the attenuation memory's state buffer with another
 *        vector without changing a value, on whatever device the run uses.
 *
 * The four memory classes keep their evolving state -- [M ; strain_old] for
 * the elastic ones, [mem ; strain_old] for the acoustic -- in one buffer, and
 * the kernels reach its two parts at offsets of that buffer's pointer. The
 * adjoint sweep keeps forward and adjoint memory on one operator by swapping
 * the buffer with a vector of its own, so the swap must carry the values and
 * where they are valid (host or device) both ways, and the swapped-in buffer
 * must be read where the kernels run even if it was made on the host. The
 * first version cut the parts as MFEM aliases of the buffer; a swap left the
 * aliases' validity flags behind and a GPU run read stale or faulted (this
 * test segfaulted under cuda and under MFEM's debug device). Run it with
 * SEMSWS_TEST_DEVICE=cuda or =debug to cover that.
 *
 * The elastic ones also step from another buffer (StepFrom), which is how the
 * adjoint sweep keeps the state one step behind: the new state must be the
 * in-place step's, and the old one must be left as it was.
 */

#include "integ/attenuation/AttenuationModel.hpp"
#include "integ/kernels/ElasticRelaxationKernel.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace mfem;
using namespace SEM;

namespace {

int g_failures = 0;

void Fail(const std::string& what) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
}

/// Fill `v` where it is used (the device on a device run) with base + i.
void Fill(Vector& v, real_t base) {
    const int n = v.Size();
    auto d = v.Write();
    mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) { d[i] = base + i; });
}

/// Whether `v` holds base + i, read back on the host.
bool Holds(const Vector& v, real_t base) {
    const real_t* h = v.HostRead();
    for (int i = 0; i < v.Size(); i++) {
        if (h[i] != base + i) { return false; }
    }
    return true;
}

template <typename Mem>
void Check(const std::string& name, Mem& mem) {
    const int n = mem.State().Size();
    if (mem.MSize() <= 0 || mem.OldSize() <= 0 || mem.MSize() + mem.OldSize() != n) {
        Fail(name + ": state parts");
        return;
    }

    Fill(mem.State(), 1000.0);
    Vector other(n);
    other.UseDevice(true);
    Fill(other, 9000.0);

    mem.SwapState(other);
    if (!Holds(mem.State(), 9000.0)) { Fail(name + ": state after swap"); }
    if (!Holds(other, 1000.0)) { Fail(name + ": the other vector after swap"); }

    Fill(mem.State(), 7000.0);  // the kernels step the swapped-in state
    mem.SwapState(other);
    if (!Holds(mem.State(), 1000.0)) { Fail(name + ": state after swap back"); }
    if (!Holds(other, 7000.0)) { Fail(name + ": the stepped state after swap back"); }

    // A vector made on the host is read where the kernels run once swapped in.
    Vector host(n);
    real_t* h = host.HostWrite();
    for (int i = 0; i < n; i++) { h[i] = 3000.0 + i; }
    mem.SwapState(host);
    if (!mem.State().UseDevice()) { Fail(name + ": swapped-in host vector not on the device"); }
    Fill(mem.State(), 4000.0);
    if (!Holds(mem.State(), 4000.0)) { Fail(name + ": a host-made state stepped"); }
    mem.SwapState(host);
    if (!Holds(mem.State(), 1000.0) || !Holds(host, 4000.0)) { Fail(name + ": host swap back"); }
}

/// Smooth, non-integer values, so a misplaced read shows.
void FillWaves(Vector& v, real_t phase) {
    const int n = v.Size();
    auto d = v.Write();
    mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) { d[i] = std::sin(real_t(0.37) * i + phase); });
}

bool Same(const Vector& a, const Vector& b) {
    const real_t* x = a.HostRead();
    const real_t* y = b.HostRead();
    for (int i = 0; i < a.Size(); i++) {
        if (x[i] != y[i]) { return false; }
    }
    return true;
}

template <bool InPlace>
void Relax(ViscoelasticMemory2D& mem, int n, int ne) {
    const auto law = ElasticRelaxation2D<InPlace>::Of(&mem);
    mfem::forall(n * n * ne, [=] MFEM_HOST_DEVICE (int k) {
        Stress2D s{};
        law.Apply(k % n, (k / n) % n, k / (n * n), real_t(2), real_t(3),
                  real_t(0.1) * k, real_t(0.2), real_t(-0.3) * k, s);
    });
}

template <bool InPlace>
void Relax(ViscoelasticMemory3D& mem, int n, int ne) {
    const auto law = ElasticRelaxation3D<InPlace>::Of(&mem);
    mfem::forall(n * n * n * ne, [=] MFEM_HOST_DEVICE (int k) {
        Stress3D s{};
        law.Apply(k % n, (k / n) % n, (k / (n * n)) % n, k / (n * n * n), real_t(2),
                  real_t(3), real_t(0.1) * k, real_t(0.2), real_t(-0.3) * k, real_t(0.4),
                  real_t(0.5) * k, real_t(-0.6), s);
    });
}

template <typename Mem>
void CheckStepFrom(const std::string& name, Mem& mem, int n, int ne) {
    FillWaves(mem.coeffs_packed, 0.3);
    FillWaves(mem.alpha, 0.8);
    Vector old(mem.State().Size()), kept;
    old.UseDevice(true);
    kept.UseDevice(true);
    FillWaves(old, 1.1);
    kept = old;

    mem.State() = old;
    Relax<true>(mem, n, ne);
    Vector in_place;
    in_place.UseDevice(true);
    in_place = mem.State();

    mem.State() = old;
    Relax<false>(mem, n, ne);      // the kernel a device has for both
    if (!Same(mem.State(), in_place)) { Fail(name + ": the two in-place kernels"); }

    FillWaves(mem.State(), 2.9);   // what the step overwrites
    mem.StepFrom(&old);
    Relax<false>(mem, n, ne);
    mem.StepFrom(nullptr);
    if (!Same(mem.State(), in_place)) { Fail(name + ": the state stepped from another buffer"); }
    if (!Same(old, kept)) { Fail(name + ": the buffer stepped from was changed"); }
    if (Same(in_place, kept)) { Fail(name + ": the step changed nothing"); }
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    const char* dev = std::getenv("SEMSWS_TEST_DEVICE");
    Device device(dev ? dev : "cpu");

    { ViscoelasticMemory2D m(3, 4, 3);     Check("ViscoelasticMemory2D", m); }
    { ViscoelasticMemory3D m(2, 3, 3);  Check("ViscoelasticMemory3D", m); }
    { ViscoacousticMemory2D m(3, 4, 3, 17); Check("ViscoacousticMemory2D", m); }
    { ViscoacousticMemory3D m(2, 3, 3, 31); Check("ViscoacousticMemory3D", m); }

    { ViscoelasticMemory2D m(3, 4, 3);     CheckStepFrom("ViscoelasticMemory2D", m, 4, 3); }
    { ViscoelasticMemory3D m(2, 3, 3);  CheckStepFrom("ViscoelasticMemory3D", m, 3, 2); }

    if (g_failures == 0) { std::printf("attenuation_state_swap_test: OK\n"); }
    return g_failures == 0 ? 0 : 1;
}
