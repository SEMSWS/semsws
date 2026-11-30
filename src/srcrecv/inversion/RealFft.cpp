// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RealFft.cpp
 * @brief RealFft on pocketfft (default) or FFTW3 (SEM_USE_FFTW).
 *
 * The float/double duality is handled by FftwTraits<T>: member functions of a
 * class template are instantiated only when used, so a build referencing
 * FftwTraits<double> pulls in libfftw3 alone and never libfftw3f (and vice
 * versa). That is what lets CMake link one precision's library.
 */

#include "srcrecv/inversion/RealFft.hpp"

#include <algorithm>
#include <vector>

#ifdef SEM_USE_FFTW
#include <fftw3.h>
#else
// The transforms are run on one thread, inside one rank; pocketfft's thread
// pool would only add a dependency on <thread>.
#define POCKETFFT_NO_MULTITHREADING
#include <pocketfft_hdronly.h>
#endif

namespace SEM {

namespace {

#ifdef SEM_USE_FFTW

template <typename T>
struct FftwTraits;

template <>
struct FftwTraits<double> {
    using Complex = fftw_complex;
    using Plan    = fftw_plan;

    static double* alloc_real(size_t n) {
        return static_cast<double*>(fftw_malloc(sizeof(double) * n));
    }
    static Complex* alloc_complex(size_t n) {
        return static_cast<Complex*>(fftw_malloc(sizeof(Complex) * n));
    }
    static void free_(void* p) { fftw_free(p); }

    static Plan plan_r2c(int n, double* in, Complex* out) {
        return fftw_plan_dft_r2c_1d(n, in, out, FFTW_ESTIMATE);
    }
    static Plan plan_c2r(int n, Complex* in, double* out) {
        return fftw_plan_dft_c2r_1d(n, in, out, FFTW_ESTIMATE);
    }
    static void exec(Plan p) { fftw_execute(p); }
    static void destroy(Plan p) { fftw_destroy_plan(p); }
};

template <>
struct FftwTraits<float> {
    using Complex = fftwf_complex;
    using Plan    = fftwf_plan;

    static float* alloc_real(size_t n) {
        return static_cast<float*>(fftwf_malloc(sizeof(float) * n));
    }
    static Complex* alloc_complex(size_t n) {
        return static_cast<Complex*>(fftwf_malloc(sizeof(Complex) * n));
    }
    static void free_(void* p) { fftwf_free(p); }

    static Plan plan_r2c(int n, float* in, Complex* out) {
        return fftwf_plan_dft_r2c_1d(n, in, out, FFTW_ESTIMATE);
    }
    static Plan plan_c2r(int n, Complex* in, float* out) {
        return fftwf_plan_dft_c2r_1d(n, in, out, FFTW_ESTIMATE);
    }
    static void exec(Plan p) { fftwf_execute(p); }
    static void destroy(Plan p) { fftwf_destroy_plan(p); }
};

using Fftw = FftwTraits<real_t>;

#endif  // SEM_USE_FFTW

}  // namespace

#ifdef SEM_USE_FFTW

struct RealFft::Impl {
    real_t* real = nullptr;
    Fftw::Complex* freq = nullptr;
    Fftw::Plan fwd = nullptr;
    Fftw::Plan inv = nullptr;

    ~Impl() {
        if (inv) Fftw::destroy(inv);
        if (fwd) Fftw::destroy(fwd);
        if (freq) Fftw::free_(freq);
        if (real) Fftw::free_(real);
    }
};

RealFft::RealFft(int n) : n_(n), impl_(std::make_unique<Impl>()) {
    MFEM_VERIFY(n_ >= 1, "RealFft: length must be >= 1, got " << n_);
    impl_->real = Fftw::alloc_real(static_cast<size_t>(n_));
    impl_->freq = Fftw::alloc_complex(static_cast<size_t>(NumFreq()));
    MFEM_VERIFY(impl_->real && impl_->freq,
        "RealFft: FFTW allocation failed for n=" << n_);
    impl_->fwd = Fftw::plan_r2c(n_, impl_->real, impl_->freq);
    impl_->inv = Fftw::plan_c2r(n_, impl_->freq, impl_->real);
    MFEM_VERIFY(impl_->fwd && impl_->inv,
        "RealFft: FFTW plan creation failed for n=" << n_);
}

real_t* RealFft::Real() { return impl_->real; }

std::complex<real_t>* RealFft::Spectrum() {
    // fftw_complex is T[2], which std::complex<T> is guaranteed to alias.
    return reinterpret_cast<std::complex<real_t>*>(impl_->freq);
}

void RealFft::Forward() { Fftw::exec(impl_->fwd); }
void RealFft::Inverse() { Fftw::exec(impl_->inv); }

#else  // pocketfft

// pocketfft's real transform works in place on FFTPACK's half-complex order
// r0, r1, i1, r2, i2, ..., which Forward()/Inverse() unpack to and pack from
// the r2c layout, as pocketfft's own r2c/c2r do. The plan is held here rather
// than looked up per call: pocketfft's plan cache is off by default.
struct RealFft::Impl {
    explicit Impl(int n) : plan(static_cast<size_t>(n)),
                           real(static_cast<size_t>(n)),
                           work(static_cast<size_t>(n)),
                           freq(static_cast<size_t>(n / 2 + 1)) {}

    pocketfft::detail::pocketfft_r<real_t> plan;
    std::vector<real_t> real;
    std::vector<real_t> work;
    std::vector<std::complex<real_t>> freq;
};

RealFft::RealFft(int n) : n_(n) {
    MFEM_VERIFY(n_ >= 1, "RealFft: length must be >= 1, got " << n_);
    impl_ = std::make_unique<Impl>(n_);
}

real_t* RealFft::Real() { return impl_->real.data(); }
std::complex<real_t>* RealFft::Spectrum() { return impl_->freq.data(); }

void RealFft::Forward() {
    real_t* w = impl_->work.data();
    std::complex<real_t>* f = impl_->freq.data();
    std::copy(impl_->real.begin(), impl_->real.end(), w);
    impl_->plan.exec(w, real_t{1}, true);
    f[0] = {w[0], real_t{0}};
    int i = 1, k = 1;
    for (; i < n_ - 1; i += 2, ++k) f[k] = {w[i], w[i + 1]};
    if (i < n_) f[k] = {w[i], real_t{0}};
}

void RealFft::Inverse() {
    real_t* w = impl_->work.data();
    const std::complex<real_t>* f = impl_->freq.data();
    w[0] = f[0].real();
    int i = 1, k = 1;
    for (; i < n_ - 1; i += 2, ++k) {
        w[i] = f[k].real();
        w[i + 1] = f[k].imag();
    }
    if (i < n_) w[i] = f[k].real();
    impl_->plan.exec(w, real_t{1}, false);
    std::copy(impl_->work.begin(), impl_->work.end(), impl_->real.begin());
}

#endif

RealFft::~RealFft() = default;

}  // namespace SEM
