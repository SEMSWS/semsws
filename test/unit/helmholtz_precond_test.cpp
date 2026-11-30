// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file helmholtz_precond_test.cpp
 * @brief The Helmholtz smoother's preconditioner must not change its answer,
 *        and its tolerance must stop where the arithmetic stops.
 *
 * The conditioning this operator suffers from is the spread of the GLL mass
 * weights (about 20x per axis at order 4, so ~8000x in 3D), a diagonal effect
 * a coarse-grid hierarchy does not address, so Jacobi is a fair alternative
 * to AMG. And 1e-12 on `(B r, r)` is below single precision: it stops meaning
 * anything below (B r, r)_0 eps^2.
 *
 * So this test pins the two claims that let the cheap path be chosen:
 * the smoothed field is the same whichever preconditioner ran, and it is the
 * same when the tolerance stops at the precision rather than below it.
 */

#include "fwi/HelmholtzSmoothing.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace mfem;
using namespace SEM;

namespace {

/// A field with structure on several scales, so a difference in the solve
/// shows up rather than being smoothed away by construction.
real_t Rough(const Vector& x) {
    return std::sin(3.0 * x[0]) * std::cos(2.0 * x[1])
         + 0.5 * std::sin(11.0 * x[0]) * std::sin(7.0 * x[2])
         + 0.25 * std::cos(23.0 * x[2]);
}

real_t RelDiff(const ParGridFunction& a, const ParGridFunction& b) {
    // Accumulated in double, as every reduction here is: the buffers were
    // real_t under MPI_DOUBLE, which on a single-precision build wrote 16
    // bytes into 8 and smashed the stack.
    // And read through HostRead: the smoother runs on the device, and `a(i)`
    // reads the host copy as it stood before -- on a GPU every comparison
    // below was between unsmoothed fields, so "amg vs jacobi" passed and
    // "smoothing moved the field" read exactly 0.
    const real_t* ah = a.HostRead();
    const real_t* bh = b.HostRead();
    double num = 0.0, den = 0.0;
    for (int i = 0; i < a.Size(); i++) {
        const double d = static_cast<double>(ah[i]) - bh[i];
        num += d * d;
        den += static_cast<double>(ah[i]) * ah[i];
    }
    double g[2] = {num, den}, s[2] = {0.0, 0.0};
    MPI_Allreduce(g, s, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return static_cast<real_t>((s[1] > 0.0) ? std::sqrt(s[0] / s[1]) : 0.0);
}

int Fail(const std::string& what, real_t got, real_t tol) {
    if (Mpi::Root()) {
        std::printf("helmholtz_precond_test: FAIL %s: %.3e > %.3e\n",
                    what.c_str(), got, tol);
    }
    return 1;
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Hypre::Init();
    const char* dev = std::getenv("SEMSWS_TEST_DEVICE");
    Device device(dev ? dev : "cpu");

    // Small but genuinely 3D and genuinely high order: the mass-weight spread
    // that drives the conditioning only exists above order 1.
    Mesh serial = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON,
                                        1.0, 1.0, 1.0);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(4, 3);
    ParFiniteElementSpace fes(&mesh, &fec);

    FunctionCoefficient rough(Rough);

    // Element size 0.25, so these are the ratios the production setting has:
    // one width below the element size and one of the order of it.
    const real_t sx = 0.15, sy = 0.15, sz = 0.04;

    ParGridFunction amg(&fes), jac(&fes);
    amg.ProjectCoefficient(rough);
    jac.ProjectCoefficient(rough);

    SmoothWidths widths;
    widths.per_axis = true;
    widths.width[0] = sx;
    widths.width[1] = sy;
    widths.width[2] = sz;
    HelmholtzSmoother smooth_amg(fes, widths, {}, SmoothPrecond::kAmg);
    HelmholtzSmoother smooth_jac(fes, widths, {}, SmoothPrecond::kJacobi);
    smooth_amg.Smooth(amg);
    smooth_jac.Smooth(jac);

    // Both solve the same system to the same tolerance, so they agree to the
    // tolerance -- not to round-off. 1e-4 is loose enough for single
    // precision and far tighter than any difference a wrong operator makes
    // (a missing axis in the diffusion tensor moves this by O(1)).
    const real_t d = RelDiff(amg, jac);
    if (!(d < 1e-4)) { return Fail("amg vs jacobi", d, 1e-4); }

    // The isotropic entry point takes the same choice.
    ParGridFunction iso_a(&fes), iso_j(&fes);
    iso_a.ProjectCoefficient(rough);
    iso_j.ProjectCoefficient(rough);
    SmoothWidths one;
    one.width[0] = 0.1;
    HelmholtzSmoother(fes, one, {}, SmoothPrecond::kAmg).Smooth(iso_a);
    HelmholtzSmoother(fes, one, {}, SmoothPrecond::kJacobi).Smooth(iso_j);
    const real_t di = RelDiff(iso_a, iso_j);
    if (!(di < 1e-4)) { return Fail("isotropic amg vs jacobi", di, 1e-4); }

    // Smoothing has to do something: a field left alone would pass the two
    // checks above trivially.
    ParGridFunction raw(&fes);
    raw.ProjectCoefficient(rough);
    const real_t moved = RelDiff(raw, jac);
    if (!(moved > 1e-2)) {
        if (Mpi::Root()) {
            std::printf("helmholtz_precond_test: FAIL smoothing moved the "
                        "field by only %.3e\n", moved);
        }
        return 1;
    }

    // The restricted path is where the two strategies differ most: the
    // assembled one eliminates rows and columns of the matrix, the
    // matrix-free one subtracts the held columns' action and puts the held
    // values on the right-hand side (ConstrainedOperator::EliminateRHS). They
    // must still agree, and both must leave the held region alone.
    Mesh serial2 = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON,
                                         1.0, 1.0, 1.0);
    for (int e = 0; e < serial2.GetNE(); e++) {
        serial2.SetAttribute(e, (e % 2 == 0) ? 1 : 2);
    }
    serial2.SetAttributes();
    ParMesh mesh2(MPI_COMM_WORLD, serial2);
    H1_FECollection fec2(4, 3);
    ParFiniteElementSpace fes2(&mesh2, &fec2);

    ParGridFunction r_in(&fes2), r_amg(&fes2), r_jac(&fes2);
    r_in.ProjectCoefficient(rough);
    r_amg = r_in;
    r_jac = r_in;
    const std::vector<int> only_one = {1};
    HelmholtzSmoother held_amg(fes2, widths, only_one, SmoothPrecond::kAmg);
    HelmholtzSmoother held_jac(fes2, widths, only_one, SmoothPrecond::kJacobi);
    held_amg.Smooth(r_amg);
    held_jac.Smooth(r_jac);

    // A smoother keeps nothing of the fields it smoothed: the next field, and
    // the same one again, come out as from a smoother of its own.
    //
    // Exactly, on a host. On a device two new smoothers need not agree to the
    // last bit: BoomerAMG's PMIS coarsening draws its tie-breaks from hypre's
    // one device generator, which is not reseeded between setups
    // (hypre_BoomerAMGIndepSetInitDevice), so each hierarchy is its own, where
    // on a host the generator is seeded at every setup. So there a used
    // smoother has to lie within a small multiple of what new ones differ by
    // among themselves -- and exactly on them when they agree exactly. The
    // same smoother on the same field twice is held to the same: it draws
    // nothing, so a difference there is state carried over.
    FunctionCoefficient other([](const Vector& x) {
        return 3.0 * Rough(x) + std::cos(5.0 * x[1]) - x[2];
    });
    const real_t multiple = device.Allows(Backend::DEVICE_MASK) ? 10.0 : 0.0;
    auto keeps_nothing = [&](const char* name, ParFiniteElementSpace& space,
                             HelmholtzSmoother& used, const std::vector<int>& attrs,
                             SmoothPrecond precond) {
        ParGridFunction input(&space);
        input.ProjectCoefficient(other);

        constexpr int kFresh = 4;
        std::vector<ParGridFunction> fresh(kFresh, input);
        for (ParGridFunction& f : fresh) {
            HelmholtzSmoother(space, widths, attrs, precond).Smooth(f);
        }
        ParGridFunction first(input), second(input);
        used.Smooth(first);
        used.Smooth(second);

        real_t among_fresh = 0.0, from_fresh = 0.0;
        // The largest, or NaN once there has been one.
        auto keep = [](real_t& largest, real_t v) {
            if (v > largest || v != v) { largest = v; }
        };
        for (int i = 0; i < kFresh; i++) {
            keep(from_fresh, RelDiff(first, fresh[i]));
            for (int j = 0; j < i; j++) {
                keep(among_fresh, RelDiff(fresh[i], fresh[j]));
            }
        }
        const real_t repeated = RelDiff(first, second);
        if (Mpi::Root()) {
            std::printf("helmholtz_precond_test: %s: new smoothers differ by "
                        "%.3e, a used one from them by %.3e, from itself by "
                        "%.3e\n", name, among_fresh, from_fresh, repeated);
        }
        const real_t tol = multiple * among_fresh;
        if (!(from_fresh <= tol)) {
            return Fail(std::string(name) + ": used against new", from_fresh, tol);
        }
        if (!(repeated <= tol)) {
            return Fail(std::string(name) + ": the same field twice", repeated, tol);
        }
        return 0;
    };
    const int kept = keeps_nothing("amg", fes, smooth_amg, {}, SmoothPrecond::kAmg)
        + keeps_nothing("jacobi", fes, smooth_jac, {}, SmoothPrecond::kJacobi)
        + keeps_nothing("restricted amg", fes2, held_amg, only_one, SmoothPrecond::kAmg)
        + keeps_nothing("restricted jacobi", fes2, held_jac, only_one,
                        SmoothPrecond::kJacobi);
    if (kept > 0) { return 1; }

    const real_t dr = RelDiff(r_amg, r_jac);
    if (!(dr < 1e-4)) { return Fail("restricted amg vs jacobi", dr, 1e-4); }

    // The restriction has to bite: the field must change somewhere and stay
    // put somewhere. Without both, the comparison above is vacuous.
    const real_t r_moved = RelDiff(r_in, r_jac);
    if (!(r_moved > 1e-3)) {
        return Fail("restricted smoothing moved nothing", 1.0 / r_moved, 1e3);
    }
    real_t held = 0.0;
    {
        const real_t* a_h = r_in.HostRead();
        const real_t* b_h = r_jac.HostRead();
        for (int i = 0; i < r_in.Size(); i++) {
            held = std::max(held, std::abs(a_h[i] - b_h[i]));
        }
    }
    if (!(held > 0.0)) { return Fail("restricted: nothing moved at all",
                                     held, 1.0); }

    // The element-local entry, on a continuous field: each element's own
    // values give the right-hand side the grid function gives, so the two
    // agree to rounding -- unrestricted, and restricted on the elements the
    // smoothing covers (the held region is zero there, as the tools write it,
    // and the input's value elsewhere).
    real_t el_diff[2] = {0.0, 0.0};
    {
        const auto element_values = [](ParFiniteElementSpace& space,
                                       const ParGridFunction& g) {
            const Operator* R =
                space.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC);
            Vector e(R->Height());
            R->Mult(g, e);
            return e;
        };
        // max|a - b| / max|a| over the values of the elements of `attr`
        // (every element when 0).
        const auto element_diff = [&](ParFiniteElementSpace& space,
                                      const ParGridFunction& a,
                                      const ParGridFunction& b, int attr) {
            const Vector ea = element_values(space, a);
            const Vector eb = element_values(space, b);
            // The restriction runs on the device: read its result through
            // HostRead, not operator(), which hands back the host copy as it
            // was before.
            const real_t* ha = ea.HostRead();
            const real_t* hb = eb.HostRead();
            const int per = ea.Size() / std::max(space.GetNE(), 1);
            double local[2] = {0.0, 0.0};
            for (int e = 0; e < space.GetNE(); e++) {
                if (attr && space.GetParMesh()->GetAttribute(e) != attr) { continue; }
                for (int q = e * per; q < (e + 1) * per; q++) {
                    local[0] = std::max(local[0], std::abs(double(ha[q]) - hb[q]));
                    local[1] = std::max(local[1], std::abs(double(ha[q])));
                }
            }
            double g[2] = {0.0, 0.0};
            MPI_Allreduce(local, g, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            return static_cast<real_t>(g[1] > 0.0 ? g[0] / g[1] : 0.0);
        };
        ParGridFunction by_gf(&fes), by_el(&fes);
        by_gf.ProjectCoefficient(rough);
        const Vector el = element_values(fes, by_gf);
        smooth_jac.Smooth(by_gf);
        smooth_jac.Smooth(el, by_el);
        el_diff[0] = element_diff(fes, by_gf, by_el, 0);

        ParGridFunction r_gf(&fes2), r_el(&fes2);
        r_gf.ProjectCoefficient(rough);
        const Vector r_e = element_values(fes2, r_gf);
        held_jac.Smooth(r_gf);
        held_jac.Smooth(r_e, r_el);
        el_diff[1] = element_diff(fes2, r_gf, r_el, 1);
    }
    // The right-hand sides differ by the order the element sums are taken
    // in, and restricted also on the held rows (input values there, zero
    // here), which moves where CG's relative tolerance stops: 1e-10 measured
    // in double. A wrong right-hand side differs by O(1).
    const real_t el_tol = std::max(real_t(1e-8),
                                   real_t(1e3) * std::numeric_limits<real_t>::epsilon());
    if (!(el_diff[0] < el_tol)) {
        return Fail("element-local vs grid function", el_diff[0], el_tol);
    }
    if (!(el_diff[1] < el_tol)) {
        return Fail("restricted element-local vs grid function", el_diff[1], el_tol);
    }
    if (Mpi::Root()) {
        std::printf("helmholtz_precond_test: element-local vs grid function "
                    "%.2e, restricted %.2e\n", el_diff[0], el_diff[1]);
    }

    if (Mpi::Root()) {
        std::printf("helmholtz_precond_test: OK  aniso %.2e, iso %.2e, "
                    "restricted %.2e, moved %.2e / %.2e\n",
                    d, di, dr, moved, r_moved);
    }
    return 0;
}
