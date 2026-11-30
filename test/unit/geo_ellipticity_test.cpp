// SPDX-License-Identifier: GPL-3.0-or-later
// geo_ellipticity_test — the Radau/Clairaut flattening profile: its surface
// value against the constant the coordinate conversions use, its shape, and
// the invertibility of the radial stretch.

#include "geo/EllipticityModel.hpp"
#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "Require.hpp"
using namespace SEM::Geo;

namespace {

void TestSurfaceValue(const EllipticityModel& ell) {
    // The whole point of integrating PREM's density is that the answer has to
    // come out at the hydrostatic flattening 1/299.8 that GeoConstants.hpp
    // uses for the geographic/geocentric latitude conversion. If these two
    // ever drift apart, sources and receivers land on a different ellipsoid
    // from the one the mesh was stretched onto.
    const double expected = kEarthFlattening;
    const double got = ell.SurfaceEpsilon();
    std::printf("eps(R) = %.8f (1/%.3f), reference 1/299.8\n", got, 1.0 / got);
    // Integrating PREM lands on 1/299.91 against the accepted 1/299.8, so the
    // band is set at half a percent: tight enough that using the solar day
    // for the rotation period (which gives 1/301.6) fails it.
    REQUIRE_NEAR(got, expected, 0.005 * expected);
}

void TestProfileShape(const EllipticityModel& ell) {
    // eps decreases inward — the deeper equipotential surfaces of a rotating
    // planet are rounder than the outer ones — and stays positive everywhere.
    double previous = -1.0;
    for (double r = 0.0; r <= kEarthRadius; r += kEarthRadius / 200.0) {
        const double e = ell.EpsilonAt(r);
        REQUIRE(e > 0.0);
        REQUIRE(e < 0.01);
        if (previous >= 0.0) { REQUIRE(e >= previous - 1.0e-15); }
        previous = e;
    }

    // The centre-to-surface contrast is real but modest: PREM's eps at the
    // centre is around 2/3 of its surface value.
    const double centre = ell.EpsilonAt(0.0);
    const double surface = ell.EpsilonAt(kEarthRadius);
    REQUIRE(centre < surface);
    REQUIRE(centre > 0.5 * surface);

    // Clamped, not extrapolated, outside the sampled range.
    REQUIRE_NEAR(ell.EpsilonAt(-1.0), centre, 0.0);
    REQUIRE_NEAR(ell.EpsilonAt(2.0 * kEarthRadius), surface, 0.0);
}

void TestStretchGeometry(const EllipticityModel& ell) {
    const double eps = ell.SurfaceEpsilon();

    // At the pole the stretch factor is 1 - (2/3) eps P2(1) = 1 - (2/3) eps,
    // and at the equator 1 + (1/3) eps. The difference between the two is the
    // flattening: (a - c)/a = eps.
    const double polar = ell.StretchFactor(kEarthRadius, 0.0);
    const double equatorial = ell.StretchFactor(kEarthRadius, kPiOverTwo);
    REQUIRE_NEAR(polar, 1.0 - (2.0 / 3.0) * eps, 1.0e-15);
    REQUIRE_NEAR(equatorial, 1.0 + (1.0 / 3.0) * eps, 1.0e-15);

    const double a = kEarthRadius * equatorial;
    const double c = kEarthRadius * polar;
    REQUIRE_NEAR((a - c) / a, eps, 1.0e-5);

    // The equatorial radius of the resulting spheroid should be within a few
    // km of the observed 6378 km.
    REQUIRE_NEAR(a, 6378000.0, 5000.0);
}

void TestApplyRemove(const EllipticityModel& ell) {
    // Apply then Remove must be the identity to round-off, in both directions:
    // Remove is what turns a station's physical position back into the
    // spherical radius that a 1D model has to be evaluated at.
    const double radii[] = {1.0e5, 1.2215e6, 3.48e6, 5.0e6, kEarthRadius};
    for (double r : radii) {
        for (double theta = 0.0; theta <= kPi + 1.0e-12; theta += kPi / 12) {
            for (double phi = -kPi; phi < kPi; phi += kPi / 5) {
                Spherical s;
                s.r = r;
                s.theta = theta;
                s.phi = phi;
                const Point3 sphere = SphericalToCartesian(s);

                const Point3 stretched = ell.Apply(sphere);
                const Point3 back = ell.Remove(stretched);

                REQUIRE_NEAR(back.x, sphere.x, 1.0e-6);
                REQUIRE_NEAR(back.y, sphere.y, 1.0e-6);
                REQUIRE_NEAR(back.z, sphere.z, 1.0e-6);

                // The stretch is purely radial, so it must not move the point
                // in colatitude or longitude at all.
                const Spherical after = CartesianToSpherical(stretched);
                REQUIRE_NEAR(after.theta, theta, 1.0e-12);
                if (r > 0.0 && theta > 1.0e-6 && theta < kPi - 1.0e-6) {
                    REQUIRE_NEAR(after.phi, phi, 1.0e-12);
                }

                // The displacement is a few parts in a thousand, never more.
                REQUIRE(std::fabs(Norm(stretched) - r) < 0.005 * r);
            }
        }
    }

    // The origin is a fixed point.
    const Point3 o = ell.Apply(Point3{0.0, 0.0, 0.0});
    REQUIRE(o.x == 0.0 && o.y == 0.0 && o.z == 0.0);
}

void TestSurfaceIsAnEllipsoid(const EllipticityModel& ell) {
    // Sweep the surface and check that every point satisfies the equation of
    // the spheroid with the semi-axes the model itself predicts.
    const double eps = ell.SurfaceEpsilon();
    const double a = kEarthRadius * (1.0 + eps / 3.0);
    const double c = kEarthRadius * (1.0 - 2.0 * eps / 3.0);

    for (int i = 0; i <= 64; i++) {
        const double theta = kPi * i / 64.0;
        Spherical s;
        s.r = kEarthRadius;
        s.theta = theta;
        s.phi = 0.3;
        const Point3 p = ell.Apply(SphericalToCartesian(s));

        const double f = (p.x * p.x + p.y * p.y) / (a * a) + p.z * p.z / (c * c);
        // First order in eps, so the residual scales as eps^2 ~ 1e-5.
        REQUIRE_NEAR(f, 1.0, 5.0e-5);
    }
}

}  // namespace

int main() {
    const PremModel prem;
    const EllipticityModel ell(prem);

    TestSurfaceValue(ell);
    TestProfileShape(ell);
    TestStretchGeometry(ell);
    TestApplyRemove(ell);
    TestSurfaceIsAnEllipsoid(ell);
    return 0;
}
