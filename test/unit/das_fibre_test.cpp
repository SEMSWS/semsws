// SPDX-License-Identifier: GPL-3.0-or-later
// das_fibre_test — the geometry of DAS channels and the operator of a gauge
// (srcrecv/DasFibre.hpp), without a mesh: the operator is applied to an
// analytic displacement directly, sum_m w_m . u(x_m).
//
//   - Channels along a line: where they are, which gauges are cut short at the
//     fibre's ends (centred and start-anchored), and that a uniform strain
//     comes back exactly from every one of them, the shortened ones too.
//   - A gauge around a corner averages each leg's axial strain by its length.
//   - A fibre on a slope: arc length and tangents are the slope's.
//   - A circular arc drawn as chords converges to the integral of e^T eps e
//     along the arc at second order in the chord length.
//   - A straight gauge's channel is exactly its end difference e . (u(b) -
//     u(a)) / l, and the N-point average of e^T eps e along it (Noe et al.
//     2026) converges to it.
//   - An interrogator's response (DasResponse): a moving average over n
//     channels is the mean of the n shifted gauges, at a fibre's end over
//     the ones left on it; with the pulse's box on top, a plane wave comes
//     back filtered by the product of the three responses,
//     sinc(k l/2) sinc(k Lp/2) sin(n k d/2) / (n sin(k d/2)).

#include "srcrecv/DasFibre.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>

static int g_rank = 0;
#include "Require.hpp"

using namespace SEM;

namespace {

using Field = std::function<void(const double* x, double* u)>;
using Gradient = std::function<void(const double* x, double* g)>;  // g[i*dim+j] = du_i/dx_j

double Apply(const DasChannel& ch, int dim, const Field& u) {
    double sum = 0.0;
    std::vector<double> x(dim), v(dim);
    for (int m = 0; m < ch.NumPoints(dim); m++) {
        for (int d = 0; d < dim; d++) { x[d] = ch.points[m * dim + d]; }
        u(x.data(), v.data());
        for (int d = 0; d < dim; d++) { sum += ch.weights[m * dim + d] * v[d]; }
    }
    return sum;
}

double Axial(const double* g, const double* e, int dim) {
    double s = 0.0;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) { s += e[i] * g[i * dim + j] * e[j]; }
    }
    return s;
}

/// The points and weights are real_t: a tolerance asked for in double is
/// widened to what the build's precision can hold.
const double kEps = std::numeric_limits<mfem::real_t>::epsilon();

bool Near(double a, double b, double tol) {
    tol = std::max(tol, 64.0 * kEps);
    return std::abs(a - b) <= tol * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

void TestChannelsAlongALine() {
    const int dim = 3;
    const double e[3] = {1.0 / 3, 2.0 / 3, 2.0 / 3};
    const double start[3] = {10, -5, 7};
    std::vector<double> x;
    for (double s : {0.0, 100.0}) {
        for (int d = 0; d < dim; d++) { x.push_back(start[d] + s * e[d]); }
    }
    const Polyline line = MakePolyline(x, dim);
    REQUIRE(Near(line.Length(), 100.0, 1e-14));

    // A uniform displacement gradient: e^T A e is the strain of every gauge.
    const double A[9] = {1e-3, 2e-4, -3e-4, 5e-4, -7e-4, 1e-4, 2e-4, 3e-4, 4e-4};
    const Field u = [&](const double* p, double* v) {
        for (int i = 0; i < 3; i++) {
            v[i] = 0.1 * i;
            for (int j = 0; j < 3; j++) { v[i] += A[i * 3 + j] * p[j]; }
        }
    };
    const double want = Axial(A, e, dim);

    const auto centred = LayoutChannels(line, "F", 10.0, 20.0, GaugeAnchor::Center);
    REQUIRE(centred.size() == 11);
    for (size_t c = 0; c < centred.size(); c++) {
        const DasChannel& ch = centred[c];
        REQUIRE(ch.name == DasChannelName("F", static_cast<int>(c)));
        REQUIRE(Near(ch.arc_length, 10.0 * c, 1e-14));
        for (int d = 0; d < dim; d++) {
            REQUIRE(Near(ch.position[d], start[d] + 10.0 * c * e[d], 1e-12));
            REQUIRE(Near(ch.direction[d], e[d], 1e-14));
        }
        // A straight gauge is its two ends.
        REQUIRE(ch.NumPoints(dim) == 2);
        const bool end = c == 0 || c == 10;
        REQUIRE(ch.Shortened() == end);
        REQUIRE(Near(ch.gauge_length, end ? 10.0 : 20.0, 1e-12));
        REQUIRE(Near(ch.gauge_offset, c == 0 ? 0.0 : -10.0, 1e-12));
        REQUIRE(Near(Apply(ch, dim, u), want, 1e-12));
    }

    // Start-anchored: the last position has no gauge left and is not made.
    const auto started = LayoutChannels(line, "F", 10.0, 20.0, GaugeAnchor::Start);
    REQUIRE(started.size() == 10);
    REQUIRE(Near(started[0].gauge_length, 20.0, 1e-12));
    REQUIRE(Near(started[0].gauge_offset, 0.0, 1e-12));
    REQUIRE(started[9].Shortened() && Near(started[9].gauge_length, 10.0, 1e-12));
    for (const auto& ch : started) { REQUIRE(Near(Apply(ch, dim, u), want, 1e-12)); }
}

void TestAGaugeAroundACorner() {
    const int dim = 2;
    const std::vector<double> x = {0, 0, 30, 0, 30, 40};
    const Polyline line = MakePolyline(x, dim);
    DasChannel ch;
    GaugeOperator(line, 20.0, 50.0, ch);   // 10 m along x, then 20 m along y
    REQUIRE(ch.NumPoints(dim) == 3);
    REQUIRE(Near(ch.gauge_length, 30.0, 1e-14));
    const double A[4] = {2e-3, 5e-4, -1e-3, 7e-4};
    const Field u = [&](const double* p, double* v) {
        v[0] = A[0] * p[0] + A[1] * p[1];
        v[1] = A[2] * p[0] + A[3] * p[1];
    };
    REQUIRE(Near(Apply(ch, dim, u), (10.0 * A[0] + 20.0 * A[3]) / 30.0, 1e-13));
}

void TestDirectionsAlongAnLShapedFibre() {
    // (200,300) -> (400,300) -> (400,400), channels 50 m apart, 20 m gauges.
    // Each channel's direction is its gauge's: along x or y on the straight
    // pieces however far the corner is, and halfway at the corner, where the
    // gauge is 10 m of each. Interpolating between neighbouring chords gave
    // (0.89, 0.45) at x = 350, 50 m short of the corner.
    const int dim = 2;
    const std::vector<double> x = {200, 300, 400, 300, 400, 400};
    const auto chans = LayoutChannels(MakePolyline(x, dim), "L", 50.0, 20.0,
                                      GaugeAnchor::Center);
    REQUIRE(chans.size() == 7);
    const double h = std::sqrt(0.5);
    const double want[7][2] = {{1, 0}, {1, 0}, {1, 0}, {1, 0}, {h, h}, {0, 1}, {0, 1}};
    for (size_t c = 0; c < chans.size(); c++) {
        REQUIRE(Near(chans[c].direction[0], want[c][0], 1e-14));
        REQUIRE(Near(chans[c].direction[1], want[c][1], 1e-14));
    }
}

void TestAFibreOnASlope() {
    // A fibre laid on z = 0.3 x: its channels are spaced along the slope and
    // point along it.
    const int dim = 2;
    const double slope = 0.3, norm = std::sqrt(1.0 + slope * slope);
    std::vector<double> x;
    for (int i = 0; i <= 40; i++) { x.push_back(5.0 * i); x.push_back(slope * 5.0 * i); }
    const auto chans = LayoutChannels(MakePolyline(x, dim), "S", 25.0, 10.0,
                                      GaugeAnchor::Center);
    REQUIRE(chans.size() == static_cast<size_t>(std::floor(200.0 * norm / 25.0)) + 1);
    for (size_t c = 0; c < chans.size(); c++) {
        REQUIRE(Near(chans[c].position[0], 25.0 * c / norm, 1e-12));
        REQUIRE(Near(chans[c].direction[0], 1.0 / norm, 1e-12));
        REQUIRE(Near(chans[c].direction[1], slope / norm, 1e-12));
    }
}

// u = a (sin(kx) cos(ky), cos(kx) sin(ky)) and its gradient.
const double kK = 2.0 * M_PI / 300.0, kAmp = 1e-3;
void U(const double* p, double* v) {
    v[0] = kAmp * std::sin(kK * p[0]) * std::cos(kK * p[1]);
    v[1] = kAmp * std::cos(kK * p[0]) * std::sin(kK * p[1]);
}
void GradU(const double* p, double* g) {
    const double sx = std::sin(kK * p[0]), cx = std::cos(kK * p[0]);
    const double sy = std::sin(kK * p[1]), cy = std::cos(kK * p[1]);
    g[0] = kAmp * kK * cx * cy;  g[1] = -kAmp * kK * sx * sy;
    g[2] = -kAmp * kK * sx * sy; g[3] = kAmp * kK * cx * cy;
}

void TestAnArcConvergesAtSecondOrder() {
    const double R = 400.0, th0 = 0.2, th1 = 0.9, cx = 50.0, cy = -20.0;
    // The gauge integral along the true arc, (1/l) int e^T eps e ds, by
    // composite Gauss-Legendre: smooth, so this is exact to rounding.
    mfem::IntegrationRules rules(0, mfem::Quadrature1D::GaussLegendre);
    const mfem::IntegrationRule& ir = rules.Get(mfem::Geometry::SEGMENT, 41);
    double exact = 0.0;
    const int pieces = 64;
    for (int p = 0; p < pieces; p++) {
        for (int q = 0; q < ir.GetNPoints(); q++) {
            const double t = (p + ir.IntPoint(q).x) / pieces;
            const double th = th0 + t * (th1 - th0);
            const double x[2] = {cx + R * std::cos(th), cy + R * std::sin(th)};
            const double e[2] = {-std::sin(th), std::cos(th)};
            double g[4];
            GradU(x, g);
            exact += ir.IntPoint(q).weight / pieces * Axial(g, e, 2);
        }
    }
    std::vector<double> err;
    for (int n : {8, 16, 32, 64, 128}) {
        std::vector<double> x;
        for (int i = 0; i <= n; i++) {
            const double th = th0 + (th1 - th0) * i / n;
            x.push_back(cx + R * std::cos(th));
            x.push_back(cy + R * std::sin(th));
        }
        const Polyline line = MakePolyline(x, 2);
        DasChannel ch;
        GaugeOperator(line, 0.0, line.Length(), ch);
        REQUIRE(ch.NumPoints(2) == n + 1);
        err.push_back(std::abs(Apply(ch, 2, U) - exact) / std::abs(exact));
    }
    for (size_t i = 1; i < err.size(); i++) {
        // Below a thousand ulps the rounding of the points is what is left.
        if (err[i] < 1e3 * kEps) { break; }
        const double order = std::log2(err[i - 1] / err[i]);
        if (g_rank == 0) {
            std::printf("arc: chords %d, relative error %.3e, order %.2f\n",
                        8 << i, err[i], order);
        }
        REQUIRE(order > 1.8 && order < 2.2);
    }
}

void TestNoePointsConvergeToTheEndDifference() {
    // Noe et al. average N points of e^T eps e along a straight gauge; the
    // channel here is the end difference, which that average tends to.
    const double c[2] = {123.0, -45.0}, e[2] = {0.6, 0.8}, l = 80.0;
    const DasChannel ch = StraightChannel("N", 0, {c[0], c[1]}, {e[0], e[1]}, l,
                                          GaugeAnchor::Center);
    const double a[2] = {c[0] - 0.5 * l * e[0], c[1] - 0.5 * l * e[1]};
    const double b[2] = {c[0] + 0.5 * l * e[0], c[1] + 0.5 * l * e[1]};
    double ua[2], ub[2];
    U(a, ua);
    U(b, ub);
    const double end_difference = (e[0] * (ub[0] - ua[0]) + e[1] * (ub[1] - ua[1])) / l;
    REQUIRE(Near(Apply(ch, 2, U), end_difference, 1e-13));
    double previous = 1e300;
    for (int n : {4, 8, 16, 32, 64}) {
        double avg = 0.0;
        for (int g = 0; g < n; g++) {
            const double s = -0.5 * l + (g + 0.5) * l / n;   // midpoints
            const double x[2] = {c[0] + s * e[0], c[1] + s * e[1]};
            double grad[4];
            GradU(x, grad);
            avg += Axial(grad, e, 2) / n;
        }
        const double diff = std::abs(avg - end_difference);
        if (diff < 1e3 * kEps * std::abs(end_difference)) { break; }
        REQUIRE(diff < previous / 3.5);   // second order: a quarter per halving
        previous = diff;
    }
}

}  // namespace

/// Channels' positions on one oblique line, as real_t holds them, are a
/// straight fibre: the middle one's gauge is its two ends, not three points
/// with a weight of the coordinates' rounding (seen in single precision).
void TestRoundedCollinearPointsAreStraight() {
    const int dim = 3;
    const double e[3] = {1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0};
    const double c[3] = {5900.0, 5900.0, 4700.0}, l = 250.0;
    std::vector<double> x;
    for (int k = -1; k <= 1; ++k) {
        for (int d = 0; d < dim; ++d) {
            x.push_back(static_cast<double>(static_cast<real_t>(c[d] + k * l * e[d])));
        }
    }
    const Polyline line = MakePolyline(x, dim);
    const auto chans = ChannelsAt(line, "S", {line.s[1]}, l, GaugeAnchor::Center);
    REQUIRE(chans.size() == 1);
    REQUIRE(chans[0].NumPoints(dim) == 2);
}

void TestAMovingAverageIsTheMeanOfShiftedGauges() {
    const int dim = 2;
    const double e[2] = {0.98768834059513777, -0.15643446504023087};   // 9 degrees down
    std::vector<double> x = {0.0, 0.0, 80.0 * e[0], 80.0 * e[1]};
    const Polyline line = MakePolyline(x, dim);
    const double k = 2.0 * M_PI / 4.0;
    const Field u = [&](const double* p, double* v) {
        const double s = p[0] * e[0] + p[1] * e[1];
        v[0] = e[0] * std::sin(k * s) + 0.3 * std::cos(0.7 * k * s);
        v[1] = e[1] * std::sin(k * s) - 0.2 * std::sin(1.3 * k * s);
    };
    const double l = 2.0, d = 0.5;
    DasResponse avg;
    avg.average_points = 5;
    avg.average_spacing = d;
    // Inside the fibre, and at its start where two of the shifts fall off.
    for (const double s : {30.0, 0.6}) {
        const auto ch = ChannelsAt(line, "F", {s}, l, GaugeAnchor::Center, avg);
        REQUIRE(ch.size() == 1);
        double mean = 0.0;
        int used = 0;
        for (int j = -2; j <= 2; j++) {
            const auto one = ChannelsAt(line, "F", {s + j * d}, l, GaugeAnchor::Center);
            if (s + j * d < 0.0 || one.empty()) { continue; }
            mean += Apply(one[0], dim, u);
            used++;
        }
        REQUIRE(used == (s > 1.0 ? 5 : 4));
        REQUIRE(Near(Apply(ch[0], dim, u), mean / used, 1e-11));
        // The channel itself is where it was asked to be.
        REQUIRE(Near(ch[0].arc_length, s, 1e-14));
    }
}

void TestThePulseAndTheAverageFilterAPlaneWave() {
    const int dim = 2;
    std::vector<double> x = {0.0, 0.0, 100.0, 0.0};
    const Polyline line = MakePolyline(x, dim);
    // An interrogator with a 2 m gauge, a 2 m pulse and a 5-channel average
    // 0.5 m apart, on a 4 m wavelength.
    const double l = 2.0, lp = 2.0, d = 0.5, k = 2.0 * M_PI / 4.0;
    const int n = 5;
    const Field u = [&](const double* p, double* v) { v[0] = std::sin(k * p[0]); v[1] = 0.0; };
    const auto sinc = [](double a) { return std::abs(a) < 1e-12 ? 1.0 : std::sin(a) / a; };
    const double filter = sinc(0.5 * k * l) * sinc(0.5 * k * lp)
                          * std::sin(0.5 * n * k * d) / (n * std::sin(0.5 * k * d));
    DasResponse r;
    r.pulse_length = lp;
    r.average_points = n;
    r.average_spacing = d;
    std::vector<double> at;
    for (int c = 0; c < 40; c++) { at.push_back(40.0 + 0.37 * c); }
    const auto chans = ChannelsAt(line, "F", at, l, GaugeAnchor::Center, r);
    REQUIRE(chans.size() == at.size());
    double worst = 0.0;
    for (size_t c = 0; c < at.size(); c++) {
        const double want = k * std::cos(k * at[c]) * filter;
        worst = std::max(worst, std::abs(Apply(chans[c], dim, u) - want));
    }
    // The pulse's box is integrated by the midpoint rule on 16 shifts a
    // gauge: (k h)^2 / 24 of the response with h = lp / 16, 1.6e-3 here.
    if (g_rank == 0) {
        std::printf("  plane wave: response %.4f of the strain, worst error %.2e of it\n",
                    filter, worst / (k * std::abs(filter)));
    }
    REQUIRE(worst <= 3e-3 * k * std::abs(filter));
    // Without a response the operator is the plain gauge's, point for point.
    const auto plain = ChannelsAt(line, "F", {50.0}, l, GaugeAnchor::Center);
    const auto none = ChannelsAt(line, "F", {50.0}, l, GaugeAnchor::Center, DasResponse{});
    REQUIRE(plain[0].points == none[0].points && plain[0].weights == none[0].weights);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    TestChannelsAlongALine();
    TestAGaugeAroundACorner();
    TestDirectionsAlongAnLShapedFibre();
    TestAFibreOnASlope();
    TestAnArcConvergesAtSecondOrder();
    TestNoePointsConvergeToTheEndDifference();
    TestRoundedCollinearPointsAreStraight();
    TestAMovingAverageIsTheMeanOfShiftedGauges();
    TestThePulseAndTheAverageFilterAPlaneWave();
    if (g_rank == 0) { std::printf("das_fibre_test: OK\n"); }
    MPI_Finalize();
    return 0;
}
