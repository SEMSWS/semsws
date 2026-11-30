# SPDX-License-Identifier: GPL-3.0-or-later
"""Envelope record section with the phases named (travel-time curves on top).

    semsws-viz phases BUNDLE.h5 out.png --t0 DELAY --depth KM --u-rayleigh U --u-love U

Same envelope as ``record-section --show envelope`` (Z and T), with:

  body waves   obspy.taup, --model (default 1-D spherical PREM), source --depth.
               The line can go all the way round, so a station at along-line
               angle a is at epicentral distance min(a, 360 - a), and a curve is
               drawn at both. TauP includes the major-arc branches.
  surface      R and G as straight lines at the group velocities given (measure
               them on the run), t = a / U going one way and (360 - a) / U the
               other; 1 is the minor arc, 2 the major one.
  ScS at the   ticks at n x ScS(0) on the T panel: the reverberations between
  source       the surface and the core under the epicentre.
  --mantle     reflections off the 400 and 670 km discontinuities (TauP's
               notation: ^ underside, the SS/PP precursors; v topside).

Needs obspy (pip install 'semsws-viz[taup]').
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .gather import load_line
from .record_section import BG, colormap, panels

KM_PER_DEG = 6371.0 * np.pi / 180

BODY = {
    'Z': ['P', 'PP', 'PPP', 'PcP', 'PKP', 'PKIKP', 'PKKP', 'S', 'SS', 'SSS', 'SSSS', 'ScS', 'SKS'],
    'T': ['S', 'SS', 'SSS', 'SSSS', 'SSSSS', 'ScS', 'ScSScS', 'ScSScSScS'],
}
MANTLE = {
    'Z': ['P^400P', 'P^670P', 'Pv400P', 'Pv670P', 'S^400S', 'S^670S'],
    'T': ['S^400S', 'S^670S', 'Sv400S', 'Sv670S'],
}
MANTLE_COLOR = {'P^400P': '#ff4040', 'P^670P': '#ff9090', 'Pv400P': '#ff4040', 'Pv670P': '#ff9090',
                'S^400S': '#40e0ff', 'S^670S': '#a0f0ff', 'Sv400S': '#40e0ff', 'Sv670S': '#a0f0ff'}
LABEL = {'ScSScS': 'ScS2', 'ScSScSScS': 'ScS3', 'SSSS': 'S4', 'SSSSS': 'S5'}
COLOR = {'P': '#7fd3ff', 'PP': '#4fa8ff', 'PPP': '#2f7fff', 'PcP': '#b28dff',
         'PKP': '#ff7fd0', 'PKIKP': '#ff4fa8', 'PKKP': '#d06fff',
         'S': '#7fffb2', 'SS': '#3fe08a', 'SSS': '#20b070', 'ScS': '#f2f27a',
         'SKS': '#c0ff40', 'ScSScS': '#e0c040', 'ScSScSScS': '#c09030',
         'SSSS': '#10906a', 'SSSSS': '#0a7a60'}
TITLE = {'Z': 'Z (up)', 'T': 'T (across the line)'}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='semsws-viz phases', description=__doc__.split('\n\n')[0])
    ap.add_argument('h5')
    ap.add_argument('out', help='.png; a .pdf is written beside it')
    ap.add_argument('--prefix', default='GC')
    ap.add_argument('--t0', type=float, required=True, help='run time of the origin [s]')
    ap.add_argument('--depth', type=float, required=True, help='source depth [km] for taup')
    ap.add_argument('--model', default='prem', help='taup model')
    ap.add_argument('--u-rayleigh', type=float, required=True, help='Rayleigh group velocity [km/s]')
    ap.add_argument('--u-love', type=float, required=True, help='Love group velocity [km/s]')
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--clip', type=float, default=99.5)
    ap.add_argument('--end-taper', type=float, default=300.0)
    ap.add_argument('--rows', type=int, default=1200)
    ap.add_argument('--clean', action='store_true', help='also the same panels without curves')
    ap.add_argument('--mantle', action='store_true',
                    help='also the reflections off the 400 and 670 km discontinuities')
    ap.add_argument('--title', default='which wave is which')
    ap.add_argument('--note', default='', help='extra sentence for the caption')
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from obspy.taup import TauPyModel     # optional dependency

    line = load_line(args.h5, args.prefix)
    t = np.arange(line.vel.shape[2]) * line.dt - args.t0
    args.show, args.tmax = 'envelope', None
    imgs, tk = panels(line, ('Z', 'T'), t, args)
    tmax = tk[-1]

    model = TauPyModel(args.model)
    deltas = np.arange(0.5, 180.01, 0.5)

    def arrivals(phase):
        pts = [(d, a.time / 60) for d in deltas
               for a in model.get_travel_times(args.depth, d, [phase])]
        return np.array(pts) if pts else np.zeros((0, 2))

    wanted = set(BODY['Z'] + BODY['T']) | (set(MANTLE['Z'] + MANTLE['T']) if args.mantle else set())
    cache = {p: arrivals(p) for p in sorted(wanted)}

    def draw_body(ax, phase):
        pts = cache[phase]
        if not len(pts):
            return
        for mirror in (False, True):
            x = 360 - pts[:, 0] if mirror else pts[:, 0]
            ax.scatter(x, pts[:, 1], s=0.6, color=COLOR[phase], alpha=0.75, lw=0)
        sel = pts[pts[:, 1] < tmax - 2]
        if len(sel):
            i = np.argmin(np.abs(sel[:, 0] - (sel[:, 0].min() + 0.35 * np.ptp(sel[:, 0]))))
            ax.text(sel[i, 0] + 1.5, sel[i, 1], LABEL.get(phase, phase), color=COLOR[phase],
                    fontsize=8, va='center', ha='left',
                    bbox=dict(boxstyle='round,pad=0.1', fc=(0, 0, 0, 0.45), lw=0))

    def draw_mantle(ax, phase):
        pts = cache[phase]
        if not len(pts):
            return
        col = MANTLE_COLOR[phase]
        for mirror in (False, True):
            x = 360 - pts[:, 0] if mirror else pts[:, 0]
            # points, not a line: branches past a caustic would be joined into zigzags
            ax.scatter(x, pts[:, 1], s=2.0, marker='s', color=col, alpha=0.9, lw=0)
        sel = pts[pts[:, 1] < tmax - 2]
        if len(sel):
            frac = {'^4': 0.75, '^6': 0.55, 'v4': 0.9, 'v6': 0.6}[phase[1] + phase[2]]
            i = np.argmin(np.abs(sel[:, 0] - (sel[:, 0].min() + frac * np.ptp(sel[:, 0]))))
            ax.text(sel[i, 0] - 1.5, sel[i, 1], phase, color=col, fontsize=7, va='center', ha='right',
                    bbox=dict(boxstyle='round,pad=0.1', fc=(0, 0, 0, 0.55), lw=0))

    def draw_surface(ax, name, u):
        a = np.linspace(0, 360, 721)
        for east in (True, False):
            tt = (a if east else 360 - a) * KM_PER_DEG / u / 60
            ok = tt <= tmax
            ax.plot(a[ok], tt[ok], color='#ffffff', lw=0.9, alpha=0.6, ls='--')
        for east in (True, False):
            for n, a_lab in ((1, 60.0), (2, 220.0)):
                aa = a_lab if east else 360 - a_lab
                tt = (aa if east else 360 - aa) * KM_PER_DEG / u / 60
                if tt <= tmax:
                    ax.text(aa + (2 if east else -2), tt, f'{name}{n}', color='#ffffff', fontsize=9,
                            fontweight='bold', ha='left' if east else 'right', va='center',
                            bbox=dict(boxstyle='round,pad=0.1', fc=(0, 0, 0, 0.45), lw=0))

    cmap, vmin = colormap('envelope')
    ncols = 4 if args.clean else 2
    fig, axs = plt.subplots(1, ncols, figsize=(9 * ncols / 2 * 1.1, 10), dpi=150,
                            sharey=True, facecolor=BG)
    order = np.argsort(line.along)
    panel_list = ([('Z', False), ('Z', True), ('T', False), ('T', True)] if args.clean
                  else [('Z', True), ('T', True)])
    for ax, (c, curves) in zip(axs, panel_list):
        ax.set_facecolor(BG)
        ax.imshow(imgs[c][order].T, aspect='auto', origin='lower', cmap=cmap, vmin=vmin, vmax=1,
                  extent=[line.along[order][0] - 0.5, line.along[order][-1] + 0.5, tk[0], tk[-1]],
                  interpolation='nearest')
        ax.set_ylim(tmax, 0)
        ax.set_xlim(0, 360)
        if curves:
            for ph in BODY[c]:
                draw_body(ax, ph)
            if args.mantle:
                for ph in MANTLE[c]:
                    draw_mantle(ax, ph)
            if c == 'Z':
                draw_surface(ax, 'R', args.u_rayleigh)
            else:
                draw_surface(ax, 'G', args.u_love)
                scs0 = model.get_travel_times(args.depth, 0.0, ['ScS'])[0].time / 60
                for n in range(1, int(tmax / scs0) + 1):
                    for x0, x1 in ((0, 6), (354, 360)):
                        ax.plot([x0, x1], [n * scs0] * 2, color=COLOR['ScS'], lw=1.6)
                    ax.text(7, n * scs0, f'ScS{n}' if n > 1 else 'ScS', color=COLOR['ScS'],
                            fontsize=7, va='center')
        ax.set_title(TITLE[c] + ('' if curves else ', no curves'), color='w', fontsize=12)
        ax.set_xticks([0, 45, 90, 135, 180, 225, 270, 315, 360])
        ax.set_xlabel('distance along the line [deg]', color='w')
        ax.tick_params(colors='w')
        for s in ax.spines.values():
            s.set_color('0.5')
    axs[0].set_ylabel('time after origin [min]', color='w')
    fig.suptitle(args.title, color='w', fontsize=12)
    fig.text(0.5, 0.012,
             f'Body-wave curves: obspy.taup, model {args.model}, source {args.depth:g} km. '
             f'R: {args.u_rayleigh} km/s, G: {args.u_love} km/s group velocity (dashed; both '
             'directions; 1 = minor arc, 2 = major arc). Ticks on T: n x ScS at the source. '
             'Body-wave curves include their major-arc branches.'
             + (' Small squares: reflections off the 400/670 km discontinuities '
                '(^ underside = SS/PP precursors, v topside).' if args.mantle else '')
             + (' ' + args.note if args.note else ''),
             color='0.8', fontsize=8, ha='center', wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(args.out, facecolor=BG)
    fig.savefig(os.path.splitext(args.out)[0] + '.pdf', facecolor=BG)
    print('wrote', args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
