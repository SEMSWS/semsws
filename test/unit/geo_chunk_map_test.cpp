// SPDX-License-Identifier: GPL-3.0-or-later
// geo_chunk_map_test — the gnomonic cubed-sphere map, its inverse, and the
// Euler rotation that places a regional chunk.

#include "geo/ChunkMap.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "Require.hpp"
using namespace SEM::Geo;

namespace {

const Chunk kAllChunks[kNumChunks] = {
    Chunk::AB, Chunk::AC, Chunk::BC,
    Chunk::AB_ANTIPODE, Chunk::AC_ANTIPODE, Chunk::BC_ANTIPODE
};

constexpr double kR = 6371000.0;

void TestChunkCentres() {
    // The six centres are the six axis directions, each used exactly once.
    const Point3 expect[kNumChunks] = {
        {0.0, 0.0, 1.0}, {0.0, -1.0, 0.0}, {-1.0, 0.0, 0.0},
        {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}
    };
    for (int i = 0; i < kNumChunks; i++) {
        const Point3 c = ChunkCentre(kAllChunks[i]);
        REQUIRE_NEAR(c.x, expect[i].x, 1.0e-15);
        REQUIRE_NEAR(c.y, expect[i].y, 1.0e-15);
        REQUIRE_NEAR(c.z, expect[i].z, 1.0e-15);

        // xi = eta = 0 must land on the centre, scaled by the radius.
        const Point3 p = ChunkToCartesian(kAllChunks[i], 0.0, 0.0, kR);
        REQUIRE_NEAR(p.x, kR * expect[i].x, 1.0e-8);
        REQUIRE_NEAR(p.y, kR * expect[i].y, 1.0e-8);
        REQUIRE_NEAR(p.z, kR * expect[i].z, 1.0e-8);
    }
}

void TestOnTheSphere() {
    // Every chunk point sits exactly on the shell of radius r — that is the
    // whole reason the map is written as (direction) * r * gamma.
    for (int i = 0; i < kNumChunks; i++) {
        for (double xi = -kPi / 4; xi <= kPi / 4 + 1.0e-12; xi += kPi / 16) {
            for (double eta = -kPi / 4; eta <= kPi / 4 + 1.0e-12;
                 eta += kPi / 16) {
                const Point3 p = ChunkToCartesian(kAllChunks[i], xi, eta, kR);
                REQUIRE_NEAR(Norm(p), kR, 1.0e-7);
            }
        }
    }
}

void TestCubeCorners() {
    // At xi = eta = pi/4 the AB chunk reaches the corner of the inscribed
    // cube, so the direction is (-1, 1, 1)/sqrt(3) exactly.
    const Point3 p = ChunkToCartesian(Chunk::AB, kPi / 4, kPi / 4, 1.0);
    const double s = 1.0 / std::sqrt(3.0);
    REQUIRE_NEAR(p.x, -s, 1.0e-15);
    REQUIRE_NEAR(p.y, s, 1.0e-15);
    REQUIRE_NEAR(p.z, s, 1.0e-15);

    // And at the edge midpoint xi = pi/4, eta = 0 it reaches the cube edge,
    // 45 degrees from the centre.
    const Point3 e = ChunkToCartesian(Chunk::AB, kPi / 4, 0.0, 1.0);
    REQUIRE_NEAR(Dot(e, ChunkCentre(Chunk::AB)), std::cos(kPi / 4), 1.0e-15);
}

void TestInverse() {
    for (int i = 0; i < kNumChunks; i++) {
        // Stay strictly inside the face: on the seams the chunk a point
        // belongs to is genuinely ambiguous.
        for (double xi = -0.7; xi <= 0.7; xi += 0.35) {
            for (double eta = -0.7; eta <= 0.7; eta += 0.35) {
                const double r = kR - 123456.0;
                const Point3 p = ChunkToCartesian(kAllChunks[i], xi, eta, r);

                Chunk c = Chunk::AB;
                double xi_back = 0.0, eta_back = 0.0, r_back = 0.0;
                REQUIRE(CartesianToChunk(p, c, xi_back, eta_back, r_back));

                REQUIRE(c == kAllChunks[i]);
                REQUIRE_NEAR(xi_back, xi, 1.0e-13);
                REQUIRE_NEAR(eta_back, eta, 1.0e-13);
                REQUIRE_NEAR(r_back, r, 1.0e-7);
            }
        }
    }

    // The origin has no direction, so the inverse has to refuse it.
    Chunk c = Chunk::AB;
    double a = 0.0, b = 0.0, d = 0.0;
    REQUIRE(!CartesianToChunk(Point3{0.0, 0.0, 0.0}, c, a, b, d));
}

void TestChunksTileTheSphere() {
    // Sweep the whole sphere: every direction must be claimed by exactly one
    // chunk, and land inside a half-face once it is. Together with the
    // inverse test above, that is the tiling property the global mesh needs.
    for (int i = 0; i < 200; i++) {
        const double theta = kPi * (i + 0.5) / 200.0;
        for (int j = 0; j < 400; j++) {
            const double phi = kTwoPi * (j + 0.5) / 400.0 - kPi;
            const Point3 p{std::sin(theta) * std::cos(phi),
                           std::sin(theta) * std::sin(phi),
                           std::cos(theta)};

            Chunk c = Chunk::AB;
            double xi = 0.0, eta = 0.0, r = 0.0;
            REQUIRE(CartesianToChunk(p, c, xi, eta, r));
            REQUIRE(std::fabs(xi) <= kPi / 4 + 1.0e-12);
            REQUIRE(std::fabs(eta) <= kPi / 4 + 1.0e-12);

            // Shrinking every face slightly can leave a seam point unclaimed
            // and growing them can hand it to two chunks, so the tiling
            // property is stated as a sandwich rather than an equality.
            int owners_open = 0;
            int owners_closed = 0;
            for (int k = 0; k < kNumChunks; k++) {
                if (IsInsideChunk(p, kAllChunks[k], kPi / 4, kPi / 4,
                                  -1.0e-9)) {
                    owners_open++;
                }
                if (IsInsideChunk(p, kAllChunks[k], kPi / 4, kPi / 4,
                                  1.0e-9)) {
                    owners_closed++;
                }
            }
            REQUIRE(owners_open <= 1);
            REQUIRE(owners_closed >= 1);
        }
    }
}

void TestOrientation() {
    // A signed permutation with determinant -1 would mirror the chunk and
    // hand the mesher inverted hexahedra, so check the sign directly: the
    // triple product of the xi tangent, the eta tangent and the outward
    // radial direction must be positive on every chunk.
    const double h = 1.0e-5;
    for (int i = 0; i < kNumChunks; i++) {
        const Point3 p0 = ChunkToCartesian(kAllChunks[i], 0.0, 0.0, 1.0);
        const Point3 px = ChunkToCartesian(kAllChunks[i], h, 0.0, 1.0);
        const Point3 py = ChunkToCartesian(kAllChunks[i], 0.0, h, 1.0);

        const Point3 tx{(px.x - p0.x) / h, (px.y - p0.y) / h,
                        (px.z - p0.z) / h};
        const Point3 ty{(py.x - p0.x) / h, (py.y - p0.y) / h,
                        (py.z - p0.z) / h};
        REQUIRE(Dot(Cross(tx, ty), p0) > 0.5);
    }
}

void TestEulerRotation() {
    const double lat[] = {0.0, 40.0, -25.0, 89.0, -89.0};
    const double lon[] = {0.0, 25.0, -140.0, 179.0, -179.0};
    const double az[] = {0.0, 30.0, -75.0, 180.0, 45.0};

    for (int i = 0; i < 5; i++) {
        const Rotation3 rot = Rotation3::Euler(lat[i], lon[i], az[i]);

        // The chunk centre must land exactly on the requested point,
        // whatever the azimuth: azimuth spins the chunk about its own centre.
        const Point3 centre =
            rot.Apply(ChunkToCartesian(Chunk::AB, 0.0, 0.0, 1.0));
        const Spherical s = CartesianToSpherical(centre);
        REQUIRE_NEAR(90.0 - s.theta * kRadToDeg, lat[i], 1.0e-11);
        REQUIRE_NEAR(NormalizeLongitude(s.phi * kRadToDeg),
                     NormalizeLongitude(lon[i]), 1.0e-11);

        // It is a rotation: orthogonal, and its own inverse when transposed.
        const Point3 v{0.3, -0.9, 0.5};
        const Point3 back = rot.ApplyTranspose(rot.Apply(v));
        REQUIRE_NEAR(back.x, v.x, 1.0e-14);
        REQUIRE_NEAR(back.y, v.y, 1.0e-14);
        REQUIRE_NEAR(back.z, v.z, 1.0e-14);
        REQUIRE_NEAR(Norm(rot.Apply(v)), Norm(v), 1.0e-14);
    }

    // Identity by default — what a global six-chunk mesh uses.
    const Rotation3 id;
    const Point3 v{1.0, 2.0, 3.0};
    const Point3 same = id.Apply(v);
    REQUIRE_NEAR(same.x, v.x, 0.0);
    REQUIRE_NEAR(same.y, v.y, 0.0);
    REQUIRE_NEAR(same.z, v.z, 0.0);
}

void TestRegionalChunkExtent() {
    // A 20 x 20 degree chunk centred on the Aegean, the geometry of the
    // standard regional benchmark. Its corners must sit symmetrically about
    // the centre and its half-diagonal must exceed its half-width — both
    // properties of the gnomonic map that a linear-in-angle map would break.
    const double half = 10.0 * kDegToRad;
    const Rotation3 rot = Rotation3::Euler(40.0, 25.0, 0.0);
    const Point3 centre = rot.Apply(ChunkToCartesian(Chunk::AB, 0.0, 0.0, 1.0));

    double edge_angle = 0.0;
    double corner_angle = 0.0;
    for (int sx = -1; sx <= 1; sx += 2) {
        const Point3 edge =
            rot.Apply(ChunkToCartesian(Chunk::AB, sx * half, 0.0, 1.0));
        const double a = std::acos(Dot(edge, centre));
        if (edge_angle == 0.0) { edge_angle = a; }
        REQUIRE_NEAR(a, edge_angle, 1.0e-13);

        for (int sy = -1; sy <= 1; sy += 2) {
            const Point3 corner =
                rot.Apply(ChunkToCartesian(Chunk::AB, sx * half, sy * half,
                                           1.0));
            const double d = std::acos(Dot(corner, centre));
            if (corner_angle == 0.0) { corner_angle = d; }
            REQUIRE_NEAR(d, corner_angle, 1.0e-13);
        }
    }

    // The edge midpoint sits exactly at the half-width from the centre.
    REQUIRE_NEAR(edge_angle, half, 1.0e-13);
    // The corner is further out than the edge, but by less than sqrt(2).
    REQUIRE(corner_angle > edge_angle);
    REQUIRE(corner_angle < std::sqrt(2.0) * edge_angle);
}

/// Every sample of the box must land inside the chunk that claims to cover it.
void CheckCovers(const GeoBox& box, const ChunkCover& cover) {
    const double lat_c = GeographicToGeocentricLatitude(cover.center_lat_deg);
    const Rotation3 rot = Rotation3::Euler(lat_c, cover.center_lon_deg,
                                           cover.azimuth_deg);
    const double hx = 0.5 * cover.angular_width_xi_deg * kDegToRad;
    const double he = 0.5 * cover.angular_width_eta_deg * kDegToRad;

    double lon_hi = box.lon_max_deg;
    while (lon_hi < box.lon_min_deg) { lon_hi += 360.0; }

    for (int i = 0; i <= 40; i++) {
        const double lat = box.lat_min_deg +
            (box.lat_max_deg - box.lat_min_deg) * i / 40.0;
        for (int j = 0; j <= 40; j++) {
            const double lon = box.lon_min_deg +
                (lon_hi - box.lon_min_deg) * j / 40.0;
            Spherical s;
            s.r = 1.0;
            s.theta = (90.0 - GeographicToGeocentricLatitude(lat)) * kDegToRad;
            s.phi = lon * kDegToRad;
            const Point3 p = rot.ApplyTranspose(SphericalToCartesian(s));
            // A hair of tolerance: the cover is sized from its own sampling.
            if (!IsInsideChunk(p, Chunk::AB, hx, he, 1.0e-9)) {
                std::fprintf(stderr,
                             "FAIL: %.3f N %.3f E is outside the covering "
                             "chunk\n", lat, lon);
                std::exit(1);
            }
        }
    }
}

void TestCoverJapan() {
    // The Japanese islands and their subduction zones.
    GeoBox japan;
    japan.lat_min_deg = 30.0;
    japan.lat_max_deg = 46.0;
    japan.lon_min_deg = 129.0;
    japan.lon_max_deg = 146.0;

    const ChunkCover cover = CoverGeoBox(japan);
    std::printf("Japan  %.2f..%.2f N  %.2f..%.2f E\n"
                "  -> centre %.3f N %.3f E, widths %.3f x %.3f deg, "
                "overhang %.1f%%\n",
                japan.lat_min_deg, japan.lat_max_deg,
                japan.lon_min_deg, japan.lon_max_deg,
                cover.center_lat_deg, cover.center_lon_deg,
                cover.angular_width_xi_deg, cover.angular_width_eta_deg,
                cover.overhang * 100.0);

    CheckCovers(japan, cover);

    // The centre must sit inside the box it covers.
    REQUIRE(cover.center_lat_deg > japan.lat_min_deg);
    REQUIRE(cover.center_lat_deg < japan.lat_max_deg);
    REQUIRE(cover.center_lon_deg > japan.lon_min_deg);
    REQUIRE(cover.center_lon_deg < japan.lon_max_deg);

    // Wide enough to reach, but not wastefully wide: the box spans 16 deg of
    // latitude and 17 of longitude, and at 38 N those 17 deg of longitude
    // subtend only about 13.4 deg of arc.
    REQUIRE(cover.angular_width_eta_deg > 15.0);
    REQUIRE(cover.angular_width_eta_deg < 20.0);
    REQUIRE(cover.angular_width_xi_deg > 12.0);
    REQUIRE(cover.angular_width_xi_deg < 18.0);

    // Overhang is unavoidable but must be modest for a box this size.
    REQUIRE(cover.overhang > 0.0);
    REQUIRE(cover.overhang < 0.25);
}

void TestCoverEdgeCases() {
    // A box on the equator, where a parallel *is* a great circle: the tightest
    // case there is, so the overhang should be at its smallest.
    GeoBox equator;
    equator.lat_min_deg = -8.0;
    equator.lat_max_deg = 8.0;
    equator.lon_min_deg = -8.0;
    equator.lon_max_deg = 8.0;
    const ChunkCover on_equator = CoverGeoBox(equator);
    CheckCovers(equator, on_equator);
    REQUIRE_NEAR(on_equator.center_lat_deg, 0.0, 1.0e-6);

    // Across the dateline, which is where a naive longitude midpoint puts the
    // chunk on the opposite side of the planet.
    GeoBox dateline;
    dateline.lat_min_deg = 40.0;
    dateline.lat_max_deg = 55.0;
    dateline.lon_min_deg = 170.0;
    dateline.lon_max_deg = -170.0;
    const ChunkCover across = CoverGeoBox(dateline);
    std::printf("dateline -> centre %.3f N %.3f E\n",
                across.center_lat_deg, across.center_lon_deg);
    CheckCovers(dateline, across);
    REQUIRE(std::fabs(across.center_lon_deg) > 170.0);

    // A margin widens the chunk without moving it.
    const ChunkCover with_margin = CoverGeoBox(equator, 4.0);
    REQUIRE_NEAR(with_margin.angular_width_xi_deg,
                 on_equator.angular_width_xi_deg + 4.0, 1.0e-9);
    REQUIRE_NEAR(with_margin.center_lat_deg, on_equator.center_lat_deg, 1.0e-9);
}

}  // namespace

int main() {
    TestChunkCentres();
    TestOnTheSphere();
    TestCubeCorners();
    TestInverse();
    TestChunksTileTheSphere();
    TestOrientation();
    TestEulerRotation();
    TestRegionalChunkExtent();
    TestCoverJapan();
    TestCoverEdgeCases();
    return 0;
}
