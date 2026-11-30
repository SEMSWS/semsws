// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file EnvelopeMisfit.cpp
 * @brief misfit_type envelope (srcrecv/EnvelopeMisfit.hpp), each component in
 *        the frame its weights are written in.
 */

#include "srcrecv/EnvelopeMisfit.hpp"

#include "RealFft.hpp"
#include "TraceMisfit.hpp"

#include <algorithm>
#include <cmath>
#include <complex>

namespace SEM {

void Hilbert(const double* x, int n, double* out) {
    if (n <= 0) { return; }
    RealFft fft(2 * n);
    real_t* r = fft.Real();
    for (int t = 0; t < 2 * n; ++t) { r[t] = t < n ? static_cast<real_t>(x[t]) : real_t(0); }
    fft.Forward();
    std::complex<real_t>* X = fft.Spectrum();
    const int nf = fft.NumFreq();
    X[0] = 0;
    X[nf - 1] = 0;   // 2n is even: the last bin is Nyquist
    for (int k = 1; k < nf - 1; ++k) { X[k] *= std::complex<real_t>(0, -1); }
    fft.Inverse();
    const double scale = 1.0 / (2.0 * n);
    for (int t = 0; t < n; ++t) { out[t] = scale * r[t]; }
}

std::vector<double> Envelope(const double* x, int n, double eps) {
    std::vector<double> h(n), e(n);
    Hilbert(x, n, h.data());
    for (int t = 0; t < n; ++t) { e[t] = std::sqrt(x[t] * x[t] + h[t] * h[t] + eps * eps); }
    return e;
}

namespace {

/// What both forms need of the synthetic: per component its Hilbert
/// transform and envelope, and the eps each was taken with.
struct Background {
    std::vector<double> hs, es, ed;
};

Background Envelopes(const EnvelopeTraces& tr) {
    const int n = tr.n;
    Background b;
    b.hs.resize(static_cast<size_t>(tr.ncomp) * n);
    b.es.resize(b.hs.size());
    b.ed.resize(b.hs.size());
    for (int c = 0; c < tr.ncomp; ++c) {
        const double* d = &tr.d[static_cast<size_t>(c) * n];
        const double* s = &tr.s[static_cast<size_t>(c) * n];
        std::vector<double> ed = Envelope(d, n, 0.0), es = Envelope(s, n, 0.0);
        double peak = *std::max_element(ed.begin(), ed.end());
        if (!(peak > 0.0)) { peak = *std::max_element(es.begin(), es.end()); }
        const double eps = 1e-3 * peak;
        Hilbert(s, n, &b.hs[static_cast<size_t>(c) * n]);
        std::vector<double> hd(n);
        Hilbert(d, n, hd.data());
        for (int t = 0; t < n; ++t) {
            const size_t i = static_cast<size_t>(c) * n + t;
            b.es[i] = std::sqrt(s[t] * s[t] + b.hs[i] * b.hs[i] + eps * eps);
            b.ed[i] = std::sqrt(d[t] * d[t] + hd[t] * hd[t] + eps * eps);
        }
    }
    return b;
}

/// <a, b> = sum w a b dt over every component.
double Dot(const EnvelopeTraces& tr, const std::vector<double>& a, const std::vector<double>& b) {
    double v = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { v += tr.w[i] * a[i] * b[i]; }
    return v * tr.dt;
}

/// -dJ/ds / dt = H[q H[s] / E] - q s / E, per component.
void Chain(const EnvelopeTraces& tr, const Background& b, const std::vector<double>& q,
           std::vector<double>& density) {
    const int n = tr.n;
    density.assign(static_cast<size_t>(tr.ncomp) * n, 0.0);
    std::vector<double> a(n), ha(n);
    for (int c = 0; c < tr.ncomp; ++c) {
        const size_t o = static_cast<size_t>(c) * n;
        for (int t = 0; t < n; ++t) { a[t] = q[o + t] * b.hs[o + t] / b.es[o + t]; }
        Hilbert(a.data(), n, ha.data());
        for (int t = 0; t < n; ++t) {
            density[o + t] = ha[t] - q[o + t] * tr.s[o + t] / b.es[o + t];
        }
    }
}

}  // namespace

double EnvelopeMisfit(const EnvelopeTraces& tr, bool normalize, std::vector<double>* density) {
    const Background b = Envelopes(tr);
    const size_t m = b.es.size();
    std::vector<double> q(m);
    double J = 0.0;
    if (!normalize) {
        for (size_t i = 0; i < m; ++i) {
            const double r = b.es[i] - b.ed[i];
            J += 0.5 * tr.w[i] * r * r;
            q[i] = tr.w[i] * r;
        }
        J *= tr.dt;
    } else {
        const double ns = std::sqrt(Dot(tr, b.es, b.es));
        const double nd = std::sqrt(Dot(tr, b.ed, b.ed));
        if (!(ns > 0.0) || !(nd > 0.0)) { return 0.0; }
        std::vector<double> r(m), e(m);
        for (size_t i = 0; i < m; ++i) {
            e[i] = b.es[i] / ns;
            r[i] = e[i] - b.ed[i] / nd;
        }
        J = 0.5 * Dot(tr, r, r);
        const double er = Dot(tr, e, r);
        for (size_t i = 0; i < m; ++i) { q[i] = tr.w[i] * (r[i] - e[i] * er) / ns; }
    }
    if (density) { Chain(tr, b, q, *density); }
    return J;
}

double EnvelopeLinearized(const EnvelopeTraces& tr, const std::vector<double>& ds,
                          bool normalize, std::vector<double>* density) {
    const Background b = Envelopes(tr);
    const int n = tr.n;
    const size_t m = b.es.size();
    std::vector<double> de(m), hds(n);
    for (int c = 0; c < tr.ncomp; ++c) {
        const size_t o = static_cast<size_t>(c) * n;
        Hilbert(&ds[o], n, hds.data());
        for (int t = 0; t < n; ++t) {
            de[o + t] = (tr.s[o + t] * ds[o + t] + b.hs[o + t] * hds[t]) / b.es[o + t];
        }
    }
    std::vector<double> q(m);
    double J = 0.0;
    if (!normalize) {
        J = 0.5 * Dot(tr, de, de);
        for (size_t i = 0; i < m; ++i) { q[i] = tr.w[i] * de[i]; }
    } else {
        const double ns = std::sqrt(Dot(tr, b.es, b.es));
        if (!(ns > 0.0)) { return 0.0; }
        std::vector<double> e(m), dn(m);
        for (size_t i = 0; i < m; ++i) { e[i] = b.es[i] / ns; }
        const double ed = Dot(tr, e, de);
        for (size_t i = 0; i < m; ++i) { dn[i] = (de[i] - e[i] * ed) / ns; }
        J = 0.5 * Dot(tr, dn, dn);
        for (size_t i = 0; i < m; ++i) { q[i] = tr.w[i] * dn[i] / ns; }
    }
    if (density) { Chain(tr, b, q, *density); }
    return J;
}

namespace {

class EnvelopeTraceMisfit : public TraceMisfit {
public:
    using TraceMisfit::TraceMisfit;

protected:
    void Begin() override { floor_.Ensure(Observed(), opt_, comm_); }

    void EvaluateChannel(const Channel& ch, const DenseMatrix& syn, double& J, double& l2,
                         DenseMatrix& density) override {
        EnvelopeTraces tr = Traces(ch, syn);
        for (size_t i = 0; i < tr.w.size(); ++i) {
            const double r = tr.d[i] - tr.s[i];
            l2 += 0.5 * tr.w[i] * r * r * tr.dt;
        }
        if (floor_.SkipReceiver(ch.index)) { return; }
        std::vector<double> g;
        J += EnvelopeMisfit(tr, opt_.envelope_normalize, &g);
        ToDensity(ch, g, density);
    }

    void LinearizeChannel(const Channel& ch, const DenseMatrix& syn, const DenseMatrix& born,
                          double& J, double&, DenseMatrix& density) override {
        if (floor_.SkipReceiver(ch.index)) { return; }
        EnvelopeTraces tr = Traces(ch, syn);
        std::vector<double> ds(tr.s.size());
        for (int c = 0; c < tr.ncomp; ++c) {
            for (int t = 0; t < tr.n; ++t) {
                ds[static_cast<size_t>(c) * tr.n + t] = InWeightFrame(ch.obs, born, t, c);
            }
        }
        std::vector<double> g;
        J += EnvelopeLinearized(tr, ds, opt_.envelope_normalize, &g);
        ToDensity(ch, g, density);
    }

private:
    /// The channel in the frame its weights are written in, weight and taper.
    static EnvelopeTraces Traces(const Channel& ch, const DenseMatrix& syn) {
        const ObservedReceiver& obs = ch.obs;
        EnvelopeTraces tr;
        tr.ncomp = obs.ncomp;
        tr.n = obs.num_samples;
        tr.dt = obs.dt;
        const size_t m = static_cast<size_t>(tr.ncomp) * tr.n;
        tr.d.resize(m);
        tr.s.resize(m);
        tr.w.resize(m);
        for (int c = 0; c < tr.ncomp; ++c) {
            for (int t = 0; t < tr.n; ++t) {
                const size_t i = static_cast<size_t>(c) * tr.n + t;
                tr.d[i] = InWeightFrame(obs, obs.data, t, c);
                tr.s[i] = InWeightFrame(obs, syn, t, c);
                tr.w[i] = static_cast<double>(obs.weight(t, c)) * ch.taper[t];
            }
        }
        return tr;
    }

    static void ToDensity(const Channel& ch, const std::vector<double>& g, DenseMatrix& density) {
        const ObservedReceiver& obs = ch.obs;
        const int nt = obs.num_samples;
        density.SetSize(nt, obs.ncomp);
        density = 0.0;
        std::vector<real_t> col(nt);
        for (int c = 0; c < obs.ncomp; ++c) {
            for (int t = 0; t < nt; ++t) {
                col[t] = static_cast<real_t>(g[static_cast<size_t>(c) * nt + t]);
            }
            AddFromWeightFrame(obs, col, nt, c, density);
        }
    }

    EnergyFloor floor_;
};

}  // namespace

std::unique_ptr<Misfit> MakeEnvelopeMisfit(const MisfitOptions& opt, MPI_Comm comm) {
    return std::make_unique<EnvelopeTraceMisfit>(opt, comm);
}

}  // namespace SEM
