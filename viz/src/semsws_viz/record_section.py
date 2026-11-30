# SPDX-License-Identifier: GPL-3.0-or-later
"""Record section of a receiver line, as a still or as frames for a movie.

    semsws-viz record-section BUNDLE.h5 still.png --t0 DELAY
    semsws-viz record-section BUNDLE.h5 frames/ --t0 DELAY --times TIMES.txt --interp 4

Panels left to right are --comps (Z, R, T), distance along the line on the
horizontal axis and time after the origin growing downward. Amplitudes have
sqrt(sin delta) taken out and one scale per panel (the --clip percentile of
|amplitude| after the origin), coloured as amplitude**--gamma so weak body waves
stay visible. --show envelope draws |analytic signal| instead of the signed
trace, which is what reads at this zoom: a two-hour record of 25 s waves has
hundreds of periods per column.

With --times the frames are timed like ``semsws-viz cutaway``'s (same snapshot
times, same --interp, same --t0), so the two can be composed side by side; the
record fills in down to the clock and a line marks it.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .gather import bin_rows, envelope, frame_times, load_line

BG = (0.02, 0.03, 0.06)
POSITIVE = (1.0, 0.55, 0.05)
NEGATIVE = (0.10, 0.75, 0.70)
LABEL = {'Z': 'Z (up)', 'R': 'R (along the line)', 'T': 'T (across the line)'}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='semsws-viz record-section', description=__doc__.split('\n\n')[0])
    ap.add_argument('h5', help='receiver bundle written with frame: cartesian')
    ap.add_argument('out', help='a .png/.pdf for a still, or a directory for frames')
    ap.add_argument('--prefix', default='GC', help='receiver name prefix of the line')
    ap.add_argument('--comps', default='Z,T', help='which of Z,R,T to show, left to right')
    ap.add_argument('--t0', type=float, required=True,
                    help='run time of the origin [s] (the wavelet delay)')
    ap.add_argument('--tmax', type=float, default=None, help='last minute shown')
    ap.add_argument('--show', default='envelope', choices=['signed', 'envelope'])
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--clip', type=float, default=99.5,
                    help='percentile of |amplitude| that saturates')
    ap.add_argument('--end-taper', type=float, default=300.0,
                    help='envelope: seconds tapered at the end and not drawn')
    ap.add_argument('--rows', type=int, default=1200, help='time bins')
    ap.add_argument('--title', default='', help='figure title')
    ap.add_argument('--size', type=int, default=1000, help='frame size [px]')
    ap.add_argument('--times', default=None, help="frames: the run's snapshot times.txt")
    ap.add_argument('--interp', type=int, default=4)
    return ap


def panels(line, comps, t, args):
    """Binned, normalised, gamma-compressed images per component, and the row times."""
    tmax = args.tmax if args.tmax is not None else t[-1] / 60
    if args.show == 'envelope':
        tmax = min(tmax, (t[-1] - args.end_taper) / 60)
    keep = np.flatnonzero((t >= 0) & (t <= tmax * 60))
    spread = line.spread()
    out = {}
    edges = None
    for c in comps:
        tr = line.component(c).astype(np.float64) * spread[:, None]
        if args.show == 'envelope':
            tr = envelope(tr, line.dt, args.end_taper)
        ref = np.percentile(np.abs(tr[:, t > 0]), args.clip)
        # a line that is silent over most of its record has a zero percentile,
        # and a component with nothing on it (T for a purely radial source) a zero peak
        ref = ref if ref > 0 else np.abs(tr[:, t > 0]).max()
        if ref > 0:
            tr /= ref
        b, edges = bin_rows(tr[:, keep], args.rows, signed=(args.show == 'signed'))
        out[c] = np.clip(np.sign(b) * np.abs(b) ** args.gamma, -1, 1)
    tk = t[keep[(edges[:-1] + edges[1:]) // 2]] / 60
    return out, tk


def colormap(show):
    if show == 'envelope':
        return LinearSegmentedColormap.from_list(
            'orange', [BG, (0.45, 0.22, 0.03), POSITIVE, (1.0, 0.95, 0.75)]), 0.0
    return LinearSegmentedColormap.from_list('teal_orange', [NEGATIVE, BG, POSITIVE]), -1.0


def figure(line, imgs, tk, comps, args):
    cmap, vmin = colormap(args.show)
    fig, axs = plt.subplots(1, len(comps), figsize=(args.size / 100, args.size / 100), dpi=100,
                            sharey=True, facecolor=BG)
    axs = np.atleast_1d(axs)
    order = np.argsort(line.along)
    images = []
    for ax, c in zip(axs, comps):
        ax.set_facecolor(BG)
        im = ax.imshow(imgs[c][order].T, aspect='auto', origin='lower', cmap=cmap, vmin=vmin, vmax=1,
                       extent=[line.along[order][0] - 0.5, line.along[order][-1] + 0.5, tk[0], tk[-1]],
                       interpolation='nearest')
        images.append(im)
        ax.set_ylim(tk[-1], tk[0])     # time grows downward, as in a shot gather
        ax.set_title(LABEL[c], color='w', fontsize=13)
        ax.set_xlabel('distance along the line [deg]', color='w')
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.tick_params(colors='w')
        for s in ax.spines.values():
            s.set_color('0.5')
        ax.axvline(180, color='0.6', lw=0.6, ls=':')
    axs[0].set_ylabel('time after origin [min]', color='w')
    if args.title:
        fig.suptitle(args.title, color='w', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig, axs, images


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    comps = args.comps.split(',')
    line = load_line(args.h5, args.prefix)
    t = np.arange(line.vel.shape[2]) * line.dt - args.t0
    imgs, tk = panels(line, comps, t, args)
    fig, axs, images = figure(line, imgs, tk, comps, args)

    if os.path.splitext(args.out)[1]:
        fig.savefig(args.out, facecolor=BG)
        return 0
    if not args.times:
        raise SystemExit('frames need --times (the snapshot times.txt of the run)')
    os.makedirs(args.out, exist_ok=True)
    full = [im.get_array().copy() for im in images]
    cursors = [ax.axhline(0, color='w', lw=1.2) for ax in axs]
    n = 0
    for tt in frame_times(args.times, args.interp, args.t0):
        tm = (tt - args.t0) / 60
        hidden = tk > tm
        for im, a in zip(images, full):
            b = np.ma.array(a, copy=True)
            b[hidden, :] = 0.0
            im.set_data(b)
        for cl in cursors:
            cl.set_ydata([tm, tm])
        fig.savefig(os.path.join(args.out, 'f%04d.png' % n), facecolor=BG)
        n += 1
    print('frames', n)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
