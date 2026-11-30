# SPDX-License-Identifier: GPL-3.0-or-later
"""Two frame sequences side by side, with the receiver line drawn on the left one.

    semsws-viz compose LEFT_FRAMES RIGHT_FRAMES OUT_FRAMES --epicentre LAT,LON --view whole --cam ...
    semsws-viz compose LEFT_FRAMES RIGHT_FRAMES OUT_FRAMES --epicentre LAT,LON --view cutaway

LEFT_FRAMES come from ``semsws-viz cutaway`` and RIGHT_FRAMES from
``record-section`` or ``wiggle`` with the same --times/--interp/--t0, so frame
fNNNN on both sides is the same instant. The line is the great circle from the
epicentre along --azimuth, projected with the cutaway renderer's own camera
(pass the same --epicentre, --azimuth and --cam):

  --view whole    dots one degree apart on the globe (far side not drawn)
  --view cutaway  the disc is that great circle, so its rim is the line: a tick
                  every 10 degrees, numbered every 90, matching the section's axis
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_CAM = '0.55,0.25,-0.55'     # cutaway's default --cam


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='semsws-viz compose', description=__doc__.split('\n\n')[0])
    ap.add_argument('left')
    ap.add_argument('right')
    ap.add_argument('out')
    ap.add_argument('--epicentre', required=True, help='lat,lon as given to cutaway')
    ap.add_argument('--azimuth', type=float, default=90.0)
    ap.add_argument('--cam', default=DEFAULT_CAM, help='as given to cutaway')
    ap.add_argument('--view', choices=['whole', 'cutaway', 'none'], required=True,
                    help="the left frames' view (cutaway --whole or not); none draws no line")
    ap.add_argument('--size', type=int, default=1000, help="the left frames' size (cutaway --size)")
    ap.add_argument('--only', type=int, default=None, help='compose this frame only')
    return ap


def unit(v):
    return v / np.linalg.norm(v)


def line_marks(args):
    """Dots (whole view) or rim ticks (cutaway view), in left-frame pixels."""
    d2r = np.pi / 180
    lat0, lon0 = [float(c) * d2r for c in args.epicentre.split(',')]
    e0 = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
    north = np.array([-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)])
    east = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
    t0 = unit(np.cos(args.azimuth * d2r) * north + np.sin(args.azimuth * d2r) * east)
    c = [float(x) for x in args.cam.split(',')]
    if args.view == 'cutaway':
        # cutaway without --whole: camera in (disc normal, epicentre, along-arc)
        nrm = unit(np.cross(e0, t0))
        cam = unit(c[0] * nrm + c[1] * e0 + c[2] * t0)
        up = unit(e0 - (e0 @ cam) * cam)
    else:
        cam = unit(c[0] * east + c[1] * e0 + c[2] * north)
        zax = np.array([0.0, 0.0, 1.0])
        up = unit(zax - (zax @ cam) * cam)
    rgt = np.cross(up, cam)
    N = args.size
    R = 0.45 * N
    px = lambda p, s=1.0: (N * 0.5 + R * s * (p @ rgt), N * 0.55 - R * s * (p @ up))

    dots, ticks = [], []
    if args.view == 'whole':
        for k in range(360):
            p = np.cos(k * d2r) * e0 + np.sin(k * d2r) * t0
            if p @ cam > 0.0:
                dots.append(px(p))
    elif args.view == 'cutaway':
        for k in range(0, 360, 10):
            p = np.cos(k * d2r) * e0 + np.sin(k * d2r) * t0
            major = k % 90 == 0
            # 180 sits at the bottom edge of the frame: its label goes inside the rim
            ticks.append((px(p), px(p, 1.06 if major else 1.035),
                          f'{k}°' if major else None, px(p, 0.9 if k == 180 else 1.11)))
    return dots, ticks


def compose(lpath, rpath, opath, dots, ticks):
    g = Image.open(lpath).convert('RGB')
    d = ImageDraw.Draw(g)
    for x, y in dots:
        d.ellipse([x - 1.6, y - 1.6, x + 1.6, y + 1.6], fill=(255, 255, 255))
    for a, b, lab, at in ticks:
        d.line([a, b], fill=(255, 255, 255), width=3 if lab else 2)
        if lab:
            d.text(at, lab, fill=(255, 255, 255), anchor='mm', font_size=22)
    s = Image.open(rpath).convert('RGB')
    if s.size[1] != g.size[1]:
        s = s.resize((round(s.size[0] * g.size[1] / s.size[1]), g.size[1]))
    out = Image.new('RGB', (g.size[0] + s.size[0], g.size[1]))
    out.paste(g, (0, 0))
    out.paste(s, (g.size[0], 0))
    out.save(opath)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    dots, ticks = line_marks(args)
    os.makedirs(args.out, exist_ok=True)
    names = sorted(os.listdir(args.left))
    if args.only is not None:
        names = [names[args.only]]
    for n in names:
        compose(os.path.join(args.left, n), os.path.join(args.right, n),
                os.path.join(args.out, n), dots, ticks)
    print('composed', len(names))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
