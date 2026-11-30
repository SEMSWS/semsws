# SPDX-License-Identifier: GPL-3.0-or-later
"""A receiver line from semsws against normal-mode summation (modeslib nms).

    semsws-viz modes-compare BUNDLE.h5 NMS_ALL NMS_FUND OUTDIR [--u-rayleigh U --u-love U]

NMS_ALL and NMS_FUND are nms runs of one deck (test/normal_modes/make_nms_inputs.py
writes it, with nms_inputs.json beside it): all overtones, and n = 0 only (the
"index min, index max of overtones" line set to 0 0). The two codes are put on
one operator as test/normal_modes/compare.py does: nms is the response to a
Dirac moment filtered by its band-pass pulse g (source.gnu, centred at t0), the
solver the response to the Ricker s, so A = nms * s and B = semsws * g, both
u * g * s, on nms's grid. Physical time after the origin is t - t0 - delay.

Writes in OUTDIR:
  modes_envelope_sections.png/.pdf  semsws | all modes | n = 0 | overtones (all - n = 0),
                                    Z and T rows, each row normalised to the semsws panel
  modes_traces.png/.pdf, modes_traces.txt
                                    semsws against all modes at --distances
  modes_lags_by_band.txt            lag of semsws behind the modes in the R1/G1 window,
                                    per period band (a lag that grows with distance and
                                    is the same in every band is not numerical dispersion)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .gather import bin_rows, envelope, load_line
from .record_section import BG, colormap

KM_PER_DEG = 6371.0 * np.pi / 180
BANDS = (('25-33 s', 1 / 33, 1 / 25), ('33-50 s', 1 / 50, 1 / 33), ('50-100 s', 1 / 100, 1 / 50))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='semsws-viz modes-compare', description=__doc__.split('\n\n')[0])
    ap.add_argument('h5')
    ap.add_argument('nms_all', type=Path)
    ap.add_argument('nms_fund', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--prefix', default='GC')
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--clip', type=float, default=99.5)
    ap.add_argument('--end-taper', type=float, default=300.0)
    ap.add_argument('--rows', type=int, default=900)
    ap.add_argument('--distances', default='30,90,150', help='trace overlays, degrees along the line')
    ap.add_argument('--lag-distances', default='30,60,90,120,150,170')
    ap.add_argument('--u-rayleigh', type=float, default=3.87, help='R1 window centre [km/s]')
    ap.add_argument('--u-love', type=float, default=4.13, help='G1 window centre [km/s]')
    ap.add_argument('--title', default='semsws against normal-mode summation (modeslib nms)')
    return ap


def conv(x, h, dt):
    n = x.shape[-1]
    m = 1 << int(math.ceil(math.log2(2 * n)))
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(h[:n], m), m)[..., :n] * dt


def ricker(n, dt, f0, delay):
    t = np.arange(n) * dt - delay
    a = (math.pi * f0 * t) ** 2
    s = (1 - 2 * a) * np.exp(-a)
    s[np.abs(s) < 1e-6] = 0.0
    return s


def station_ne(u):
    th, ph = np.arccos(u[2]), np.arctan2(u[1], u[0])
    north = np.array([-np.cos(th) * np.cos(ph), -np.cos(th) * np.sin(ph), np.sin(th)])
    east = np.array([-np.sin(ph), np.cos(ph), 0.0])
    return north, east


def best_lag(a, b, max_lag):
    best = (-2.0, 0)
    for k in range(-max_lag, max_lag + 1):
        x, y = (a[:len(a) - k], b[k:]) if k >= 0 else (a[-k:], b[:len(b) + k])
        c = float(x @ y / np.sqrt((x @ x) * (y @ y)))
        best = max(best, (c, k))
    return best[1], best[0]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.nms_all / 'nms_inputs.json').read_text())
    dt, nbt, t0n, k = meta['nms_dt'], meta['nms_nbt'], meta['nms_t0'], meta['decimation']
    w = meta['wavelet']
    if w['type'] != 'ricker':
        raise SystemExit(f"wavelet {w['type']}: only ricker is reproduced here")
    s = ricker(nbt, dt, w['frequency'], w['delay'])
    g = np.loadtxt(args.nms_all / 'source.gnu')[:, 1][:nbt]
    tphys = np.arange(nbt) * dt - t0n - w['delay']

    line = load_line(args.h5, args.prefix)
    by_name = {st['sem']: st for st in meta['stations']}
    missing = [n for n in line.names if n not in by_name]
    if missing:
        raise SystemExit(f'{len(missing)} line receivers are not in the nms deck, e.g. {missing[:3]}')
    sem = {c: conv(line.component(c)[:, ::k][:, :nbt].astype(np.float64), g, dt) for c in ('Z', 'T')}

    def load(d):
        out = {'Z': [], 'T': []}
        for i, n in enumerate(line.names):
            alias = by_name[n]['nms']
            z = np.loadtxt(d / f'UZ_{alias}')[:, 1]
            nn = np.loadtxt(d / f'UN_{alias}')[:, 1]
            e = np.loadtxt(d / f'UE_{alias}')[:, 1]
            north, east = station_ne(line.up[i])
            out['Z'].append(z)
            out['T'].append((line.normal @ north) * nn + (line.normal @ east) * e)
        return {c: conv(np.array(x), s, dt) for c, x in out.items()}

    nall = load(args.nms_all)
    nfund = load(args.nms_fund)
    nover = {c: nall[c] - nfund[c] for c in nall}

    # ---- envelope sections, one normalisation per row (the semsws panel's)
    tmax = (tphys[-1] - args.end_taper) / 60
    keep = np.flatnonzero((tphys >= 0) & (tphys <= tmax * 60))
    spread = line.spread()

    def env(x):
        e = envelope(x * spread[:, None], dt, args.end_taper)[:, keep]
        b, edges = bin_rows(e, args.rows, signed=False)
        return b, edges

    cmap, _ = colormap('envelope')
    order = np.argsort(line.along)
    cols = [('semsws', sem), ('modes: all', nall), ('modes: fundamental only (n = 0)', nfund),
            ('modes: overtones only (all - n = 0)', nover)]
    fig, axs = plt.subplots(2, 4, figsize=(20, 14), dpi=120, sharey=True, facecolor=BG)
    for r, c in enumerate(('Z', 'T')):
        envs = [env(src[c]) for _, src in cols]
        edges = envs[0][1]
        tk = tphys[keep[(edges[:-1] + edges[1:]) // 2]] / 60
        ref = np.percentile(envs[0][0], args.clip)
        for j, ((title, _), (e, _)) in enumerate(zip(cols, envs)):
            ax = axs[r, j]
            ax.set_facecolor(BG)
            ax.imshow(np.clip((e / ref) ** args.gamma, 0, 1)[order].T, aspect='auto', origin='lower',
                      cmap=cmap, vmin=0, vmax=1, interpolation='nearest',
                      extent=[line.along[order][0] - 0.5, line.along[order][-1] + 0.5, tk[0], tk[-1]])
            ax.set_ylim(tmax, 0)
            ax.set_title(f'{c}: {title}', color='w', fontsize=12)
            ax.set_xticks([0, 90, 180, 270, 360])
            ax.tick_params(colors='w')
            for sp in ax.spines.values():
                sp.set_color('0.5')
            if r == 1:
                ax.set_xlabel('distance along the line [deg]', color='w')
        axs[r, 0].set_ylabel('time after origin [min]', color='w')
    fig.suptitle(args.title + '\nenvelope, sqrt(sin delta) out, amplitude^0.5, each row normalised '
                 'to the semsws panel; both sides filtered by the same operator', color='w', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out / 'modes_envelope_sections.png', facecolor=BG)
    fig.savefig(args.out / 'modes_envelope_sections.pdf', facecolor=BG)
    plt.close(fig)

    def station(d):
        return int(np.argmin(np.abs(line.along - d)))

    # ---- trace overlays
    dists = [float(x) for x in args.distances.split(',')]
    lines = []
    win = (tphys >= 0) & (tphys <= tmax * 60)
    fig, axs = plt.subplots(len(dists), 2, figsize=(16, 3.4 * len(dists)), dpi=120, sharex=True,
                            squeeze=False)
    for r, d in enumerate(dists):
        i = station(d)
        for cidx, c in enumerate(('Z', 'T')):
            a, b, fu = nall[c][i][win], sem[c][i][win], nfund[c][i][win]
            corr = float(a @ b / math.sqrt((a @ a) * (b @ b)))
            ratio = float(np.sqrt((b @ b) / (a @ a)))
            corr_f = float(fu @ b / math.sqrt((fu @ fu) * (b @ b)))
            lines.append(f'{line.names[i]} {c}: corr(semsws, modes all) {corr:.4f}  '
                         f'rms ratio semsws/modes {ratio:.4f}  corr(semsws, n = 0) {corr_f:.4f}')
            ax = axs[r, cidx]
            tm = tphys[win] / 60
            ax.plot(tm, a, color='0.2', lw=1.0, label='modes: all')
            ax.plot(tm, b, color='C1', lw=0.7, label='semsws')
            ax.plot(tm, fu, color='C0', lw=0.5, alpha=0.6, label='modes: n = 0')
            ax.set_title(f'{c} at {line.along[i]:.0f} deg: corr {corr:.4f}, rms semsws/modes {ratio:.3f}',
                         fontsize=10)
            if r == 0 and cidx == 0:
                ax.legend(loc='upper right', fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel('time after origin [min]')
    fig.tight_layout()
    fig.savefig(args.out / 'modes_traces.png')
    fig.savefig(args.out / 'modes_traces.pdf')
    plt.close(fig)
    (args.out / 'modes_traces.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # ---- lag per band in the R1 / G1 window
    U = {'Z': args.u_rayleigh, 'T': args.u_love}
    rows = ['along comp band      lag semsws-modes [s] (+ = semsws late)  corr']
    for d in [float(x) for x in args.lag_distances.split(',')]:
        i = station(d)
        for c in ('Z', 'T'):
            tg = line.dist[i] * KM_PER_DEG / U[c]
            wl = (tphys > tg - 600) & (tphys < tg + 900)
            for lab, lo, hi in BANDS:
                sos = butter(4, [lo, hi], 'bandpass', fs=1.0 / dt, output='sos')
                a = sosfiltfilt(sos, nall[c][i])[wl]
                b = sosfiltfilt(sos, sem[c][i])[wl]
                lag, cc = best_lag(a, b, int(round(60 / dt)))
                rows.append(f'{line.along[i]:5.0f} {c}    {lab:9s} {lag * dt:+6.1f}  {cc:.4f}')
    (args.out / 'modes_lags_by_band.txt').write_text('\n'.join(rows) + '\n')
    print('\n'.join(rows))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
