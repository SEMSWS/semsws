// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SourceTimeFunction.cpp
 * @brief Source time function (wavelet) generation
 */

#include "srcrecv/Source.hpp"
#include "srcrecv/ObservedResampler.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <iostream>
#include <vector>

namespace SEM {

// =============================================================================
// SourceTimeFunction
// =============================================================================

SourceTimeFunction::SourceTimeFunction(const DenseMatrix& stf, real_t dt)
    : stf_(stf), dt_(dt)
{
    nt_ = stf_.Height();
    ncomp_ = stf_.Width();
}

SourceTimeFunction::SourceTimeFunction(const Vector& times, const DenseMatrix& values)
    : stf_(values)
{
    nt_ = stf_.Height();
    ncomp_ = stf_.Width();
    if (nt_ >= 2) {
        dt_ = times[1] - times[0];
    }
}

SourceTimeFunction SourceTimeFunction::Ricker(real_t f0, real_t t0, real_t dt, int nt,
                                               real_t amplitude)
{
    DenseMatrix stf(nt, 1);

    // Use double precision for intermediate calculations to avoid
    // single-precision rounding errors in exp() for large arguments
    const double pi = M_PI;
    const double pi2 = pi * pi;
    const double f0_d = static_cast<double>(f0);
    const double t0_d = static_cast<double>(t0);
    const double dt_d = static_cast<double>(dt);
    const double amp_d = static_cast<double>(amplitude);
    const double f02 = f0_d * f0_d;

    // Warn if t0 is too small for clean vel/accel output
    // const double t0_enough = 2.0 / f0_d;
    // if (t0_d < t0_enough) {
    //     mfem::out << "[WARNING] Ricker wavelet: t0=" << t0_d
    //               << " may be too small for f0=" << f0_d << " Hz.\n"
    //               << "  Consider t0 >= " << t0_enough
    //               << " to reduce high-frequency noise in vel/accel.\n"
    //               << "  Or apply low-pass filter, or use double precision.\n";
    // }

    // Threshold: values below this relative magnitude are set to zero
    // This prevents numerical noise from tiny exp() results ** This does not work
    const double threshold = 1e-6;

    for (int i = 0; i < nt; i++) {
        double t = i * dt_d - t0_d;  // time relative to peak
        double arg = pi2 * f02 * t * t;
        double ricker = (1.0 - 2.0 * arg) * std::exp(-arg);

        // Zero out values below threshold to avoid numerical noise
        if (std::abs(ricker) < threshold) {
            ricker = 0.0;
        }

        stf(i, 0) = static_cast<real_t>(amp_d * ricker);
    }



    //debug output to file
    // std::ofstream ofs("ricker_stf.txt");
    // for (int i = 0; i < nt; i++) {
    //     real_t t = i * dt;
    //     ofs << t << " " << stf(i, 0) << "\n";
    // }
    // ofs.close();

    return SourceTimeFunction(stf, dt);
}

SourceTimeFunction SourceTimeFunction::Gaussian(real_t f0, real_t t0, real_t dt, int nt,
                                                 real_t amplitude)
{
    DenseMatrix stf(nt, 1);

    // Use double precision for intermediate calculations
    const double pi = M_PI;
    const double f0_d = static_cast<double>(f0);
    const double t0_d = static_cast<double>(t0);
    const double dt_d = static_cast<double>(dt);
    const double amp_d = static_cast<double>(amplitude);
    const double sigma = 1.0 / (2.0 * pi * f0_d);
    const double sigma2 = sigma * sigma;

    const double threshold = 1e-10;

    for (int i = 0; i < nt; i++) {
        double t = i * dt_d - t0_d;
        double gauss = std::exp(-0.5 * t * t / sigma2);

        if (gauss < threshold) {
            gauss = 0.0;
        }

        stf(i, 0) = static_cast<real_t>(amp_d * gauss);
    }

    return SourceTimeFunction(stf, dt);
}

void SourceTimeFunction::GetValue(int step, Vector& value) const {
    if (step < 0 || step >= nt_) {
        value.SetSize(ncomp_);
        value = 0.0;
        return;
    }

    value.SetSize(ncomp_);
    for (int c = 0; c < ncomp_; c++) {
        value[c] = stf_(step, c);
    }
}

real_t SourceTimeFunction::GetValue(int step, int component) const {
    if (step < 0 || step >= nt_ || component < 0 || component >= ncomp_) {
        return 0.0;
    }
    return stf_(step, component);
}

namespace {
// Cumulative trapezoidal integral: out[0]=0, out[k]=out[k-1]+dt/2*(x[k]+x[k-1]).
void CumTrapz(const std::vector<double>& x, double dt, std::vector<double>& out) {
    const int n = static_cast<int>(x.size());
    out.assign(static_cast<size_t>(n), 0.0);
    for (int i = 1; i < n; ++i) {
        out[i] = out[i - 1] + 0.5 * dt * (x[i] + x[i - 1]);
    }
}

// Take the mean off. The integrals below start at zero, so this is the only
// constant the input may lose without the source starting before t = 0.
void Demean(std::vector<double>& y) {
    if (y.empty()) return;
    double s = 0.0;
    for (double v : y) s += v;
    const double m = s / static_cast<double>(y.size());
    for (double& v : y) v -= m;
}
}  // namespace

void SourceTimeFunction::ApplyPhiIntegration() {
    const double dt_d = static_cast<double>(dt_);
    for (int c = 0; c < ncomp_; ++c) {
        // Negate the input, then double-integrate: phi = \int\int (-stf) dt dt.
        //
        // The mean comes off the input first: an area left on the wavelet
        // (a deconvolved one carries some) would grow into a ramp after one
        // integration and a parabola after two. Nothing comes off the
        // integrals. Removing a least-squares line from each, as this did,
        // also bounds that ramp, but a zero-area wavelet's first integral has
        // a slope of its own -- a Ricker's is odd about its centre -- so the
        // line was never zero, and taking it out started the phi-source at
        // -10 % of its peak at t = 0. That step rang the elements around the
        // source at ~600 Hz for the whole record (phi_integration_test).
        std::vector<double> x(static_cast<size_t>(nt_));
        for (int t = 0; t < nt_; ++t) {
            x[static_cast<size_t>(t)] = -static_cast<double>(stf_(t, c));
        }
        Demean(x);
        std::vector<double> i1, i2;
        CumTrapz(x, dt_d, i1);
        CumTrapz(i1, dt_d, i2);
        for (int t = 0; t < nt_; ++t) {
            stf_(t, c) = static_cast<real_t>(i2[static_cast<size_t>(t)]);
        }
    }
}

SourceTimeFunction SourceTimeFunction::FromExternalFile(
    const std::string& filepath,
    real_t dt_sim,
    int nt_sim)
{
    std::ifstream file(filepath);
    MFEM_VERIFY(file.is_open(), "Cannot open STF file: " << filepath);

    std::vector<real_t> times;
    std::vector<real_t> amplitudes;
    std::string line;

    while (std::getline(file, line)) {
        // Skip empty lines
        size_t first_nonspace = line.find_first_not_of(" \t");
        if (first_nonspace == std::string::npos) continue;

        // Skip comments
        if (line[first_nonspace] == '#') continue;

        // Parse two columns: time amplitude
        std::istringstream iss(line);
        real_t t, amp;
        if (!(iss >> t >> amp)) {
            MFEM_ABORT("Invalid STF file format at line: " << line
                       << "\nExpected: time amplitude");
        }

        times.push_back(t);
        amplitudes.push_back(amp);
    }
    file.close();

    int nt_file = static_cast<int>(times.size());
    MFEM_VERIFY(nt_file >= 2, "STF file must have at least 2 data points: " << filepath);

    const real_t dt_file = times[1] - times[0];
    MFEM_VERIFY(dt_file > 0, "STF file time must be increasing: " << filepath);

    // One value per simulation step. A file sampled at another dt is
    // resampled onto the simulation grid, as an HDF5 bundle's STF is
    // (FromConfig); taken sample for sample it ran on a stretched time axis,
    // after a warning on stderr.
    DenseMatrix stf(nt_sim, 1);
    if (std::abs(dt_file - dt_sim) <= 1e-10 * dt_sim) {
        MFEM_VERIFY(nt_file >= nt_sim,
            "STF file has " << nt_file << " samples, but simulation requires "
            << nt_sim << " steps. File: " << filepath);
        for (int i = 0; i < nt_sim; i++) {
            stf(i, 0) = amplitudes[i];
        }
        return SourceTimeFunction(stf, dt_file);
    }
    MFEM_VERIFY((nt_file - 1) * dt_file >= (nt_sim - 1) * dt_sim * (1 - 1e-10),
        "STF file spans " << (nt_file - 1) * dt_file << " s, but the simulation "
        "runs " << (nt_sim - 1) * dt_sim << " s. File: " << filepath);
    std::vector<real_t> dst(static_cast<size_t>(nt_sim));
    ObservedResampler::Resample(amplitudes.data(), nt_file, dt_file, /*src_t0=*/real_t{0},
                                dst.data(), nt_sim, dt_sim, /*dst_t0=*/real_t{0},
                                ObservedResampler::Method::Lanczos, /*lanczos_a=*/3);
    for (int i = 0; i < nt_sim; i++) {
        stf(i, 0) = dst[static_cast<size_t>(i)];
    }
    return SourceTimeFunction(stf, dt_sim);
}

std::vector<real_t> SourceTimeFunction::OnGrid(const std::vector<real_t>& samples,
                                               real_t src_dt, real_t src_t0,
                                               int nt, real_t dt, real_t t0) {
    const int n_src = static_cast<int>(samples.size());
    std::vector<real_t> dst(static_cast<size_t>(nt), real_t{0});
    const bool same_dt = std::abs(static_cast<double>(src_dt) - static_cast<double>(dt))
                         <= 1e-12 * static_cast<double>(dt);
    const double steps = (static_cast<double>(src_t0) - static_cast<double>(t0))
                         / static_cast<double>(dt);
    const long shift = std::lround(steps);
    // The starts and dt reach here as real_t: in single precision @t0 = 40 dt
    // comes out 40.000003 steps, which is the rounding of the stored values and
    // not an offset, so the tolerance is the larger of 1e-6 and that rounding.
    const double rounding = 8.0 * std::numeric_limits<real_t>::epsilon()
                          * (std::abs(steps) + 1.0);
    const bool whole = same_dt && std::abs(steps - static_cast<double>(shift))
                                  <= std::max(1e-6, rounding);
    if (whole && shift == 0 && n_src == nt) {
        std::copy(samples.begin(), samples.end(), dst.begin());
    } else if (whole && shift != 0) {
        // Sample k is at step k + shift.
        for (int i = 0; i < nt; ++i) {
            const long k = static_cast<long>(i) - shift;
            if (k >= 0 && k < n_src) {
                dst[static_cast<size_t>(i)] = samples[static_cast<size_t>(k)];
            }
        }
    } else {
        ObservedResampler::Resample(samples.data(), n_src, src_dt, src_t0,
                                    dst.data(), nt, dt, t0,
                                    ObservedResampler::Method::Lanczos, /*lanczos_a=*/3);
    }
    return dst;
}

SourceTimeFunction SourceTimeFunction::FromConfig(
    const SourceConfig::WaveletConfig& config,
    int nt, real_t dt) {

    // Pre-loaded STF samples (HDF5 input bundle) take precedence over
    // analytic / external-file synthesis. The HDF5 reader stores the STF at
    // the bundle's own sampling (config.stf_dt) from the bundle's own start
    // (config.stf_t0); the simulation injects one value per step, at absolute
    // time (WaveOperatorBase takes the step from t / dt, as an analytic
    // wavelet is evaluated), so sample i is the value at i dt and the samples
    // are put on that grid.
    //
    // The STF is a physical waveform, so the resample must preserve physical
    // time: src_dt is the bundle's true dt, NOT a value back-derived from the
    // sample counts (dt*nt/n_src assumes the bundle and the run span the same
    // duration); that formula is used only when stf_dt is unknown (0). The
    // start is the bundle's @t0 for the same reason.
    if (!config.stf_samples.empty()) {
        const int n_src = static_cast<int>(config.stf_samples.size());
        const real_t src_dt = (config.stf_dt > real_t{0})
            ? config.stf_dt
            : dt * static_cast<real_t>(nt) / static_cast<real_t>(n_src);
        const std::vector<real_t> on = OnGrid(config.stf_samples, src_dt,
                                              config.stf_t0, nt, dt, real_t{0});
        DenseMatrix dm(nt, 1);
        for (int i = 0; i < nt; ++i) {
            dm(i, 0) = on[static_cast<size_t>(i)];
        }
        return SourceTimeFunction(dm, dt);
    }

    if (config.type == "ricker") {
        return SourceTimeFunction::Ricker(
            config.frequency, config.delay, dt, nt, config.amplitude);
    } else if (config.type == "gaussian") {
        return SourceTimeFunction::Gaussian(
            config.frequency, config.delay, dt, nt, config.amplitude);
    } else if (config.type == "external") {
        MFEM_VERIFY(!config.external_file.empty(),
            "wavelet.type='external' requires 'file' parameter");
        return SourceTimeFunction::FromExternalFile(config.external_file, dt, nt);
    }
    MFEM_ABORT("wavelet.type '" << config.type << "' is none of ricker, gaussian, external");
    return SourceTimeFunction();
}

}  // namespace SEM
