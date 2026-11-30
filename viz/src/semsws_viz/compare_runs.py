# SPDX-License-Identifier: GPL-3.0-or-later
"""Two runs' geographic snapshots and receiver bundles, field by field.

    semsws-viz compare-runs VIS_A VIS_B [--h5 A.h5 B.h5]

For every snapshot file the two vis directories share (written by the
`surface` and `great_circle` wavefield formats), the largest |B - A| over all
frames relative to the largest |A| (the field's peak), and the worst single
frame relative to its own peak. A section writes NaN where a point lies in the
other medium; the two runs must agree on where, and that is checked. With
--h5, the receivers both bundles hold are compared the same way per component.
Meant for runs that should agree to rounding: simulation.scaling off against
auto, or one build against another.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import defaultdict

import h5py
import numpy as np

PATTERN = re.compile(r'^(.*)_(\d{6})\.f32$')


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='semsws-viz compare-runs', description=__doc__.split('\n\n')[0])
    ap.add_argument('vis_a')
    ap.add_argument('vis_b')
    ap.add_argument('--h5', nargs=2, metavar=('A', 'B'), help='receiver bundles to compare too')
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    fam = defaultdict(lambda: {'peak': 0.0, 'diff': 0.0, 'worst': 0.0, 'at': '', 'n': 0, 'nan': 0})
    missing = []
    for path in sorted(glob.glob(os.path.join(args.vis_a, '*', 'wavefield', '*', '*.f32'))):
        rel = os.path.relpath(path, args.vis_a)
        m = PATTERN.match(os.path.basename(path))
        if not m:
            continue
        other = os.path.join(args.vis_b, rel)
        if not os.path.exists(other):
            missing.append(rel)
            continue
        a = np.fromfile(path, dtype=np.float32).astype(np.float64)
        b = np.fromfile(other, dtype=np.float32).astype(np.float64)
        if a.shape != b.shape:
            sys.exit(f'shape differs: {rel} {a.shape} {b.shape}')
        na, nb = np.isnan(a), np.isnan(b)
        if not np.array_equal(na, nb):
            sys.exit(f'NaN mask differs: {rel} ({na.sum()} vs {nb.sum()})')
        f = fam[os.path.join(os.path.dirname(rel), m.group(1))]
        ok = ~na
        pk = np.abs(a[ok]).max() if ok.any() else 0.0
        d = np.abs(b[ok] - a[ok]).max() if ok.any() else 0.0
        f['peak'], f['diff'], f['n'], f['nan'] = max(f['peak'], pk), max(f['diff'], d), f['n'] + 1, int(na.sum())
        if pk > 0 and d / pk > f['worst']:
            f['worst'], f['at'] = d / pk, m.group(2)

    print(f'{"field":56s} {"frames":>6s} {"peak":>10s} {"max|diff|/peak":>15s} {"worst frame":>14s}')
    overall = 0.0
    for key in sorted(fam):
        f = fam[key]
        r = f['diff'] / f['peak'] if f['peak'] > 0 else 0.0
        overall = max(overall, r)
        print(f'{key:56s} {f["n"]:6d} {f["peak"]:10.3e} {r:15.3e} {f["worst"]:10.3e} @{f["at"]}'
              f'  NaN/frame {f["nan"]}')
    print(f'overall max|diff|/peak: {overall:.3e}')
    if missing:
        print(f'{len(missing)} files only in {args.vis_a}, e.g. {missing[:3]}')

    if args.h5:
        worst = 0.0
        with h5py.File(args.h5[0], 'r') as fa, h5py.File(args.h5[1], 'r') as fb:
            ra = fa['shots'][sorted(fa['shots'])[0]]['receivers']
            rb = fb['shots'][sorted(fb['shots'])[0]]['receivers']
            for name in sorted(set(ra) & set(rb)):
                for ch in sorted(set(ra[name]) & set(rb[name])):
                    if ch.startswith('weight_'):
                        continue
                    a = np.asarray(ra[name][ch], dtype=np.float64)
                    b = np.asarray(rb[name][ch], dtype=np.float64)
                    n = min(a.shape[-1], b.shape[-1])
                    a, b = a[..., :n], b[..., :n]
                    pk = np.abs(a).max()
                    if pk > 0:
                        worst = max(worst, np.abs(b - a).max() / pk)
        print(f'receivers: worst max|diff|/peak {worst:.3e}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
