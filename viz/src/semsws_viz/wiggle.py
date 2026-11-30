# SPDX-License-Identifier: GPL-3.0-or-later
"""Shot gather of a receiver line as wiggle traces, still or animated.

    semsws-viz wiggle BUNDLE.h5 still.png --t0 DELAY --comp Z --at 50
    semsws-viz wiggle BUNDLE.h5 frames/ --t0 DELAY --comp Z --times TIMES.txt --interp 4

A trace every --step degrees along the line, one component, time growing
downward, positive lobes filled. Amplitudes have sqrt(sin delta) taken out and
share one scale; each trace is clipped at --clip trace spacings so the traces
near the source do not cover their neighbours.

The figure is drawn once in full and once empty; a frame is the full one above
the clock's row and the empty one below it, so a frame costs an image copy.
"""
from __future__ import annotations

import argparse
import io
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from .gather import bin_rows, frame_times, load_line

BG = (0.02, 0.03, 0.06)
POSITIVE = (1.0, 0.55, 0.05)
LINE = (0.85, 0.88, 0.92)
LABEL = {'Z': 'Z (up)', 'R': 'R (along the line)', 'T': 'T (across the line)'}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='semsws-viz wiggle', description=__doc__.split('\n\n')[0])
    ap.add_argument('h5')
    ap.add_argument('out', help='a .png for a still, or a directory for frames')
    ap.add_argument('--prefix', default='GC')
    ap.add_argument('--comp', default='Z', choices=['Z', 'R', 'T'])
    ap.add_argument('--step', type=int, default=5, help='keep every n-th receiver of the line')
    ap.add_argument('--t0', type=float, required=True, help='run time of the origin [s]')
    ap.add_argument('--tmax', type=float, default=118.0, help='last minute shown')
    ap.add_argument('--gain', type=float, default=1.0)
    ap.add_argument('--clip', type=float, default=1.5, help='clip at this many trace spacings')
    ap.add_argument('--bins', type=int, default=4000, help='points drawn per trace')
    ap.add_argument('--title', default=None)
    ap.add_argument('--at', type=float, default=None, help='still: draw up to this minute')
    ap.add_argument('--times', default=None)
    ap.add_argument('--interp', type=int, default=4)
    ap.add_argument('--size', type=int, default=1000)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    line = load_line(args.h5, args.prefix)
    sel = np.arange(0, len(line.names), args.step)
    tr = line.component(args.comp)[sel] * line.spread()[sel, None]
    along = line.along[sel]
    spacing = float(np.median(np.diff(np.sort(along)))) if len(sel) > 1 else 1.0

    t = (np.arange(tr.shape[1]) * line.dt - args.t0) / 60
    keep = (t >= 0) & (t <= args.tmax)
    tr, t = tr[:, keep], t[keep]
    binned, edges = bin_rows(tr, args.bins, signed=True)
    tb = t[(edges[:-1] + edges[1:]) // 2]
    scale = spacing * args.gain / np.percentile(np.abs(binned), 99.5)
    wig = np.clip(binned * scale, -args.clip * spacing, args.clip * spacing)
    title = args.title if args.title is not None else (
        f'Shot gather, {LABEL[args.comp]}, a trace every {spacing:.0f} deg')

    def figure(draw):
        fig, ax = plt.subplots(figsize=(args.size / 100, args.size / 100), dpi=100, facecolor=BG)
        ax.set_facecolor(BG)
        ax.set_xlim(-spacing, 360 + spacing)
        ax.set_ylim(args.tmax, 0)
        if draw:
            for x0, w in zip(along, wig):
                ax.fill_betweenx(tb, x0, x0 + w, where=w > 0, color=POSITIVE, lw=0, alpha=0.9)
                ax.plot(x0 + w, tb, color=LINE, lw=0.35)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlabel('distance along the line [deg]', color='w')
        ax.set_ylabel('time after origin [min]', color='w')
        ax.tick_params(colors='w')
        for s in ax.spines.values():
            s.set_color('0.5')
        ax.axvline(180, color='0.6', lw=0.6, ls=':')
        ax.set_title(title, color='w', fontsize=13)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', facecolor=BG)
        to_row = lambda tm: fig.bbox.height - ax.transData.transform((0, tm))[1]
        x_lo = ax.transData.transform((-spacing, 0))[0]
        x_hi = ax.transData.transform((360 + spacing, 0))[0]
        plt.close(fig)
        buf.seek(0)
        return np.array(Image.open(buf).convert('RGB')), to_row, (x_lo, x_hi)

    full, to_row, (x_lo, x_hi) = figure(True)
    empty, _, _ = figure(False)

    def frame(tm):
        row = int(round(to_row(min(max(tm, 0.0), args.tmax))))
        img = empty.copy()
        top = int(round(to_row(0.0)))
        img[top:row] = full[top:row]
        im = Image.fromarray(img)
        if tm <= args.tmax:
            ImageDraw.Draw(im).line([(x_lo, row), (x_hi, row)], fill=(255, 255, 255), width=2)
        return im

    if os.path.splitext(args.out)[1]:
        frame(args.at if args.at is not None else args.tmax).save(args.out)
        return 0
    if not args.times:
        raise SystemExit('frames need --times (the snapshot times.txt of the run)')
    os.makedirs(args.out, exist_ok=True)
    n = 0
    for tt in frame_times(args.times, args.interp, args.t0):
        frame((tt - args.t0) / 60).save(os.path.join(args.out, 'f%04d.png' % n))
        n += 1
    print('frames', n)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
