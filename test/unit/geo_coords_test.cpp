// SPDX-License-Identifier: GPL-3.0-or-later
// geo_coords_test — spherical/Cartesian round-trips, the geographic-to-geocentric
// latitude conversion, the local Z/N/E frame, and moment-tensor rotation.

#include "geo/GeoCoords.hpp"
#include "geo/GeoTransform.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "Require.hpp"
using namespace SEM::Geo;

namespace {

// Sample directions that between them hit both poles, the equator, all four
// quadrants and a few arbitrary points.
const double kTestLat[] = {0.0, 12.5, -37.25, 60.0, -60.0, 89.9, -89.9, 45.0};
const double kTestLon[] = {0.0, 90.0, -90.0, 179.5, -179.5, 25.0, -140.75, 33.0};
constexpr int kNumTest = sizeof(kTestLat) / sizeof(kTestLat[0]);

void TestSphericalRoundTrip() {
    for (int i = 0; i < kNumTest; i++) {
        Spherical s;
        s.r = 6371000.0 - 1000.0 * i;
        s.theta = (90.0 - kTestLat[i]) * kDegToRad;
        s.phi = kTestLon[i] * kDegToRad;

        const Point3 p = SphericalToCartesian(s);
        const Spherical back = CartesianToSpherical(p);

        REQUIRE_NEAR(back.r, s.r, 1.0e-8);
        REQUIRE_NEAR(back.theta, s.theta, 1.0e-12);
        REQUIRE_NEAR(back.phi, s.phi, 1.0e-12);
    }

    // Axis directions, exactly.
    Spherical np;
    np.r = 1.0;
    np.theta = 0.0;
    np.phi = 0.0;
    const Point3 pole = SphericalToCartesian(np);
    REQUIRE_NEAR(pole.x, 0.0, 1.0e-15);
    REQUIRE_NEAR(pole.y, 0.0, 1.0e-15);
    REQUIRE_NEAR(pole.z, 1.0, 1.0e-15);
}

void TestLatitudeConversion() {
    // Round-trip over the full range.
    for (double lat = -89.0; lat <= 89.0; lat += 1.0) {
        const double geocentric = GeographicToGeocentricLatitude(lat);
        const double back = GeocentricToGeographicLatitude(geocentric);
        REQUIRE_NEAR(back, lat, 1.0e-11);
    }

    // The equator and the poles are fixed points of the conversion.
    REQUIRE_NEAR(GeographicToGeocentricLatitude(0.0), 0.0, 1.0e-14);
    REQUIRE_NEAR(GeographicToGeocentricLatitude(90.0), 90.0, 1.0e-9);
    REQUIRE_NEAR(GeographicToGeocentricLatitude(-90.0), -90.0, 1.0e-9);

    // The conversion always moves a latitude toward the equator, and the
    // largest shift is at 45 degrees where it is about 0.19 deg — roughly
    // 21 km on the ground, which is why it cannot be skipped.
    for (double lat = 1.0; lat < 90.0; lat += 1.0) {
        const double geocentric = GeographicToGeocentricLatitude(lat);
        REQUIRE(geocentric < lat);
        REQUIRE(geocentric > 0.0);
    }
    const double shift45 = 45.0 - GeographicToGeocentricLatitude(45.0);
    REQUIRE_NEAR(shift45, 0.1909, 1.0e-3);

    // Passing 1.0 for (1-f)^2 disables the conversion.
    REQUIRE_NEAR(GeographicToGeocentricLatitude(37.5, 1.0), 37.5, 1.0e-12);
}

void TestLongitudeNormalization() {
    REQUIRE_NEAR(NormalizeLongitude(0.0), 0.0, 1.0e-12);
    REQUIRE_NEAR(NormalizeLongitude(180.0), 180.0, 1.0e-12);
    REQUIRE_NEAR(NormalizeLongitude(-180.0), 180.0, 1.0e-12);
    REQUIRE_NEAR(NormalizeLongitude(190.0), -170.0, 1.0e-12);
    REQUIRE_NEAR(NormalizeLongitude(-190.0), 170.0, 1.0e-12);
    REQUIRE_NEAR(NormalizeLongitude(360.0 + 25.0), 25.0, 1.0e-12);
}

void TestLocalFrame() {
    for (int i = 0; i < kNumTest; i++) {
        const double theta = (90.0 - kTestLat[i]) * kDegToRad;
        const double phi = kTestLon[i] * kDegToRad;
        const LocalFrame f = FrameAt(theta, phi);

        // Orthonormal...
        REQUIRE_NEAR(Norm(f.up), 1.0, 1.0e-14);
        REQUIRE_NEAR(Norm(f.north), 1.0, 1.0e-14);
        REQUIRE_NEAR(Norm(f.east), 1.0, 1.0e-14);
        REQUIRE_NEAR(Dot(f.up, f.north), 0.0, 1.0e-14);
        REQUIRE_NEAR(Dot(f.up, f.east), 0.0, 1.0e-14);
        REQUIRE_NEAR(Dot(f.north, f.east), 0.0, 1.0e-14);

        // ...and right-handed in the order (east, north, up), which is what
        // makes Z/N/E a proper rotation of x/y/z rather than a reflection.
        const Point3 c = Cross(f.east, f.north);
        REQUIRE_NEAR(c.x, f.up.x, 1.0e-14);
        REQUIRE_NEAR(c.y, f.up.y, 1.0e-14);
        REQUIRE_NEAR(c.z, f.up.z, 1.0e-14);

        // Round-trip a vector through the frame.
        const Point3 v{1.0, -2.0, 3.5};
        double z = 0.0, n = 0.0, e = 0.0;
        CartesianToZNE(v, f, z, n, e);
        const Point3 back = ZNEToCartesian(z, n, e, f);
        REQUIRE_NEAR(back.x, v.x, 1.0e-13);
        REQUIRE_NEAR(back.y, v.y, 1.0e-13);
        REQUIRE_NEAR(back.z, v.z, 1.0e-13);
    }

    // On the equator at longitude zero, up is +x, north is +z, east is +y.
    const LocalFrame f = FrameAt(kPiOverTwo, 0.0);
    REQUIRE_NEAR(f.up.x, 1.0, 1.0e-15);
    REQUIRE_NEAR(f.north.z, 1.0, 1.0e-15);
    REQUIRE_NEAR(f.east.y, 1.0, 1.0e-15);
}

void TestMomentTensor() {
    MomentTensorRTP m;
    m.rr = 1.5;
    m.tt = -0.75;
    m.pp = -0.75;
    m.rt = 0.3;
    m.rp = -0.2;
    m.tp = 0.45;

    for (int i = 0; i < kNumTest; i++) {
        const double theta = (90.0 - kTestLat[i]) * kDegToRad;
        const double phi = kTestLon[i] * kDegToRad;

        const SymTensor3 c = MomentTensorToCartesian(m, theta, phi);
        const MomentTensorRTP back = MomentTensorToSpherical(c, theta, phi);

        REQUIRE_NEAR(back.rr, m.rr, 1.0e-13);
        REQUIRE_NEAR(back.tt, m.tt, 1.0e-13);
        REQUIRE_NEAR(back.pp, m.pp, 1.0e-13);
        REQUIRE_NEAR(back.rt, m.rt, 1.0e-13);
        REQUIRE_NEAR(back.rp, m.rp, 1.0e-13);
        REQUIRE_NEAR(back.tp, m.tp, 1.0e-13);

        // A rotation preserves the trace, and an explosion has to stay an
        // explosion no matter where on the sphere it sits.
        REQUIRE_NEAR(c.xx + c.yy + c.zz, m.rr + m.tt + m.pp, 1.0e-13);
    }

    // Isotropic source: same tensor in every frame.
    MomentTensorRTP iso;
    iso.rr = iso.tt = iso.pp = 2.0;
    const SymTensor3 ic = MomentTensorToCartesian(iso, 1.1, -0.4);
    REQUIRE_NEAR(ic.xx, 2.0, 1.0e-14);
    REQUIRE_NEAR(ic.yy, 2.0, 1.0e-14);
    REQUIRE_NEAR(ic.zz, 2.0, 1.0e-14);
    REQUIRE_NEAR(ic.xy, 0.0, 1.0e-14);
    REQUIRE_NEAR(ic.xz, 0.0, 1.0e-14);
    REQUIRE_NEAR(ic.yz, 0.0, 1.0e-14);

    // At the north pole (theta = 0, phi = 0) the spherical basis lines up with
    // the Cartesian one as (r, theta, phi) -> (z, x, y).
    MomentTensorRTP np;
    np.rr = 1.0;
    np.tt = 2.0;
    np.pp = 3.0;
    const SymTensor3 nc = MomentTensorToCartesian(np, 0.0, 0.0);
    REQUIRE_NEAR(nc.zz, 1.0, 1.0e-14);
    REQUIRE_NEAR(nc.xx, 2.0, 1.0e-14);
    REQUIRE_NEAR(nc.yy, 3.0, 1.0e-14);
}

void TestGeoTransform() {
    // Round-trip, with and without the stretch onto the spheroid.
    for (bool ellipticity : {false, true}) {
        const GeoTransform t("prem", ellipticity);
        REQUIRE(t.HasEllipticity() == ellipticity);

        for (int i = 0; i < kNumTest; i++) {
            const double depth = 1000.0 * (i + 1) * 7.0;
            const Point3 p =
                t.ToCartesian(kTestLat[i], kTestLon[i], depth);

            double lat = 0.0, lon = 0.0, back = 0.0;
            t.ToGeographic(p, lat, lon, back);
            REQUIRE_NEAR(lat, kTestLat[i], 1.0e-8);
            REQUIRE_NEAR(NormalizeLongitude(lon),
                         NormalizeLongitude(kTestLon[i]), 1.0e-8);
            REQUIRE_NEAR(back, depth, 1.0e-3);
        }
    }

    // The stretch is what the mesher applied, so a point placed with it on
    // sits at a different radius from one placed without -- by up to
    // (2/3) eps R at the poles, which is 14 km. That is more than a crustal
    // element is thick, so getting it wrong puts a station in the wrong layer.
    const GeoTransform spherical("prem", false);
    const GeoTransform spheroidal("prem", true);
    const double polar = Norm(spherical.ToCartesian(90.0, 0.0, 0.0)) -
                         Norm(spheroidal.ToCartesian(90.0, 0.0, 0.0));
    const double equator = Norm(spheroidal.ToCartesian(0.0, 0.0, 0.0)) -
                           Norm(spherical.ToCartesian(0.0, 0.0, 0.0));
    REQUIRE_NEAR(polar, (2.0 / 3.0) * 0.0033344 * kEarthRadius, 100.0);
    REQUIRE_NEAR(equator, (1.0 / 3.0) * 0.0033344 * kEarthRadius, 100.0);

    // An explosion is an explosion wherever it is: a catalogue tensor with
    // equal diagonal and no shear must come out isotropic in Cartesian too.
    MomentTensorRTP iso;
    iso.rr = iso.tt = iso.pp = 3.0;
    const SymTensor3 c = spheroidal.MomentTensorToCartesian(iso, 35.0, 139.0);
    REQUIRE_NEAR(c.xx, 3.0, 1.0e-13);
    REQUIRE_NEAR(c.yy, 3.0, 1.0e-13);
    REQUIRE_NEAR(c.zz, 3.0, 1.0e-13);
    REQUIRE_NEAR(c.xy, 0.0, 1.0e-13);

    // A vertical dip-slip tensor is not isotropic, and its trace survives.
    MomentTensorRTP dc;
    dc.rt = 1.0;
    const SymTensor3 d = spheroidal.MomentTensorToCartesian(dc, 35.0, 139.0);
    REQUIRE_NEAR(d.xx + d.yy + d.zz, 0.0, 1.0e-13);

    // The latitude convention is not cosmetic: geographic and geocentric
    // placement of the same numbers differ by kilometres on the ground.
    const Point3 geographic = spherical.ToCartesian(45.0, 0.0, 0.0, false);
    const Point3 geocentric = spherical.ToCartesian(45.0, 0.0, 0.0, true);
    const double gap = std::sqrt(
        (geographic.x - geocentric.x) * (geographic.x - geocentric.x) +
        (geographic.z - geocentric.z) * (geographic.z - geocentric.z));
    REQUIRE(gap > 15000.0);
    REQUIRE(gap < 30000.0);
}

}  // namespace

int main() {
    TestSphericalRoundTrip();
    TestLatitudeConversion();
    TestLongitudeNormalization();
    TestLocalFrame();
    TestMomentTensor();
    TestGeoTransform();
    return 0;
}
