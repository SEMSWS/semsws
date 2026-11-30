# SPDX-License-Identifier: GPL-3.0-or-later
"""`semsws-viz SUBCOMMAND ...`: one entry point for the drawing and checking tools.

Each subcommand is a module with its own argument parser; `semsws-viz SUB -h`
prints its help.
"""
from __future__ import annotations

import importlib
import sys

from . import __version__

SUBCOMMANDS = {
    'cutaway': ('cutaway', 'globe and great-circle cutaway frames from geographic snapshots'),
    'record-section': ('record_section', 'record section of a receiver line, still or frames'),
    'wiggle': ('wiggle', 'wiggle-trace shot gather of a receiver line, still or frames'),
    'phases': ('phases', 'envelope record section with travel-time curves (needs obspy)'),
    'compose': ('compose', 'two frame sequences side by side, the line drawn on the left'),
    'movie': ('movie', 'frames to mp4 and a light version'),
    'modes-compare': ('modes_compare', 'a receiver line against modeslib nms mode sums'),
    'compare-runs': ('compare_runs', 'two runs snapshot by snapshot (e.g. scaling off vs auto)'),
    'dispersion': ('dispersion', 'phase-velocity error of the GLL discretisation (Bloch)'),
}


def usage() -> str:
    w = max(len(k) for k in SUBCOMMANDS)
    lines = [f'semsws-viz {__version__}', '', 'usage: semsws-viz SUBCOMMAND [args]', '']
    lines += [f'  {k:{w}s}  {d}' for k, (_, d) in SUBCOMMANDS.items()]
    return '\n'.join(lines)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(usage())
        return 0
    if argv[0] == '--version':
        print(__version__)
        return 0
    sub = argv[0]
    if sub not in SUBCOMMANDS:
        print(usage(), file=sys.stderr)
        print(f'\nsemsws-viz: unknown subcommand {sub!r}', file=sys.stderr)
        return 2
    mod = importlib.import_module(f'.{SUBCOMMANDS[sub][0]}', __package__)
    return mod.main(argv[1:]) or 0


if __name__ == '__main__':
    raise SystemExit(main())
