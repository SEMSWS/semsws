// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RealFft.hpp
 * @brief One real-to-complex transform pair of a fixed length, private to
 *        sem_srcrecv.
 *
 * The cross-correlation misfit and its noise model both need the same thing: a
 * forward r2c and an unnormalised inverse c2r of one length, run many times.
 * This class is that, once, behind one interface, so the backend is chosen in
 * one place:
 *
 *   - pocketfft (BSD, vendored under third_party/pocketfft) by default;
 *   - FFTW3 (GPL) when built with SEM_USE_FFTW.
 *
 * Both are O(n log n) for every length, so the transform length can be any
 * positive integer. The header names neither backend, so neither reaches a
 * public header.
 *
 * Usage: fill Real()[0..n), call Forward(), read Spectrum()[0..n/2]. Or fill
 * Spectrum(), call Inverse(), read Real(). Inverse() is unnormalised (a
 * forward-inverse round trip scales by n) and may overwrite Spectrum().
 *
 * Not thread-safe: FFTW's planner is global. One instance per use, built and
 * run inside one thread.
 */

#ifndef SEM_SRCRECV_REAL_FFT_HPP
#define SEM_SRCRECV_REAL_FFT_HPP

#include <mfem.hpp>

#include <complex>
#include <memory>

namespace SEM {

using mfem::real_t;

class RealFft {
public:
    explicit RealFft(int n);
    ~RealFft();

    RealFft(const RealFft&) = delete;
    RealFft& operator=(const RealFft&) = delete;

    int Length() const { return n_; }
    int NumFreq() const { return n_ / 2 + 1; }

    real_t* Real();                      ///< [Length()]
    std::complex<real_t>* Spectrum();    ///< [NumFreq()]

    /// Spectrum() <- DFT(Real()), with the e^{-2 pi i k n / N} sign.
    void Forward();
    /// Real() <- N * IDFT(Spectrum()); the imaginary parts of the DC and (even
    /// N) Nyquist bins are ignored.
    void Inverse();

private:
    int n_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace SEM

#endif  // SEM_SRCRECV_REAL_FFT_HPP
