// SPDX-License-Identifier: GPL-3.0-or-later
// phi_integration_test — SourceTimeFunction::ApplyPhiIntegration.
//
// The acoustic phi-source is the double integral of the negated pressure
// wavelet. The ramp a non-zero area grows into is removed by taking the mean
// off the input, not by removing a line after each integration: for a Ricker
// that line is not zero, and taking it out would start the phi-source at a
// step, which is broadband.

#include "srcrecv/Source.hpp"

#include <cmath>
#include <vector>

#include "Require.hpp"

using namespace SEM;

namespace {

constexpr double kDt = 1e-4;
constexpr int kNt = 5000;

// -\int\int x dt dt by the trapezoid, started at zero: the reference.
std::vector<double> DoubleIntegral(const std::vector<double>& x) {
    std::vector<double> i1(x.size(), 0.0), i2(x.size(), 0.0);
    for (size_t k = 1; k < x.size(); ++k) {
        i1[k] = i1[k - 1] - 0.5 * kDt * (x[k] + x[k - 1]);
    }
    for (size_t k = 1; k < x.size(); ++k) {
        i2[k] = i2[k - 1] + 0.5 * kDt * (i1[k] + i1[k - 1]);
    }
    return i2;
}

std::vector<double> Values(const SourceTimeFunction& s) {
    std::vector<double> v(static_cast<size_t>(s.NumTimeSteps()));
    for (int k = 0; k < s.NumTimeSteps(); ++k) v[k] = s.GetValue(k, 0);
    return v;
}

double MaxAbs(const std::vector<double>& v) {
    double m = 0.0;
    for (double x : v) m = std::fmax(m, std::fabs(x));
    return m;
}

SourceTimeFunction WithOffset(const SourceTimeFunction& s, double c) {
    DenseMatrix m(kNt, 1);
    for (int k = 0; k < kNt; ++k) m(k, 0) = s.GetValue(k, 0) + c;
    return SourceTimeFunction(m, kDt);
}

}  // namespace

int main() {
    const real_t f0 = 30.0;
    const SourceTimeFunction ricker =
        SourceTimeFunction::Ricker(f0, 1.2 / f0, kDt, kNt);
    const std::vector<double> input = Values(ricker);

    // 1. A Ricker has no area and no first moment: its double integral is
    //    already back at zero at the end, and nothing may be taken off it.
    SourceTimeFunction phi = ricker;
    phi.ApplyPhiIntegration();
    const std::vector<double> got = Values(phi);
    const std::vector<double> want = DoubleIntegral(input);
    const double peak = MaxAbs(want);
    REQUIRE(peak > 0.0);
    // The regression: it starts where the wavelet starts, at zero.
    REQUIRE_NEAR(got[0] / peak, 0.0, SemTestTol(1e-12));
    // Only the input's mean separates the two. A Ricker cut at t = 0 with
    // t0 = 1.2/f0 has lost its left tail, so it has a little area; taking the
    // mean m off the input shifts the result by m t^2/2 exactly (the
    // trapezoid integrates a constant and a line without error) -- 1.2e-4 of
    // the peak at the end of this record.
    double mean = 0.0;
    for (double v : input) mean += v;
    mean /= static_cast<double>(kNt);
    double worst = 0.0;
    for (int k = 0; k < kNt; ++k) {
        const double t = k * kDt;
        worst = std::fmax(worst,
                          std::fabs(got[k] - (want[k] + 0.5 * mean * t * t)));
    }
    REQUIRE_NEAR(worst / peak, 0.0, SemTestTol(1e-9));

    // 2. A constant on the input -- the area a deconvolved wavelet carries --
    //    must not grow into a ramp. It is the mean, so it comes off whole and
    //    the answer is the Ricker's.
    SourceTimeFunction drifting = WithOffset(ricker, 1e-2 * MaxAbs(input));
    const double raw_end = DoubleIntegral(Values(drifting)).back();
    REQUIRE(std::fabs(raw_end) > 10.0 * peak);   // the drift being guarded
    drifting.ApplyPhiIntegration();
    const std::vector<double> fixed = Values(drifting);
    REQUIRE_NEAR(fixed[0] / peak, 0.0, SemTestTol(1e-12));
    double gap = 0.0;
    for (int k = 0; k < kNt; ++k) {
        gap = std::fmax(gap, std::fabs(fixed[k] - got[k]));
    }
    REQUIRE_NEAR(gap / peak, 0.0, SemTestTol(1e-9));
    return 0;
}
