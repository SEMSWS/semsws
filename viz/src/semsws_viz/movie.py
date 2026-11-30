# SPDX-License-Identifier: GPL-3.0-or-later
"""Frames to an mp4, and the light version beside it.

    semsws-viz movie FRAMES/ out.mp4 [--fps 24] [--small 720]

FRAMES holds fNNNN.png. Writes out.mp4 (libx264, crf 20) and, with --small H,
out_H.mp4 scaled to height H (crf 28, faststart, so a browser can start it
before it has all of it). ffmpeg is the one on PATH, or imageio-ffmpeg's.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='semsws-viz movie', description=__doc__.split('\n\n')[0])
    ap.add_argument('frames', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--crf', type=int, default=20)
    ap.add_argument('--small', type=int, default=720,
                    help='height of the light version (0: none)')
    return ap


def ffmpeg() -> str:
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError:
        raise SystemExit("no ffmpeg on PATH; install it or pip install 'semsws-viz[movie]'")
    return imageio_ffmpeg.get_ffmpeg_exe()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    ff = ffmpeg()
    pattern = str(args.frames / 'f%04d.png')
    base = [ff, '-y', '-loglevel', 'error', '-framerate', str(args.fps), '-i', pattern]
    subprocess.run(base + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', str(args.crf),
                           str(args.out)], check=True)
    print('wrote', args.out)
    if args.small > 0:
        small = args.out.with_name(f'{args.out.stem}_{args.small}{args.out.suffix}')
        # -2 keeps the width even, which yuv420p needs
        subprocess.run(base + ['-vf', f'scale=-2:{args.small}', '-c:v', 'libx264', '-pix_fmt',
                               'yuv420p', '-crf', '28', '-movflags', '+faststart', str(small)],
                       check=True)
        print('wrote', small)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
