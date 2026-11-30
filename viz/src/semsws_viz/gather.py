# SPDX-License-Identifier: GPL-3.0-or-later
"""A receiver line read from a semsws HDF5 bundle, and what is drawn from it.

The line is any set of receivers whose names share a prefix (``GC`` for
``GC000``..``GC359``) and lie on one great circle through the first of them,
which is where the source is. Components are rotated from the solver's x/y/z to

  Z  up, the station's radial direction,
  R  along the line, away from the first station,
  T  across the line, the plane's normal (fixed for the whole line).

The along-line angle of a station is measured in the line's plane from the
first one, 0..360, so a line that goes all the way round is drawn in one piece.
"""
from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np
from scipy.signal import hilbert


@dataclass
class Line:
    names: list
    position: np.ndarray        # (n, 3) [m]
    vel: np.ndarray             # (n, 3, nt) in x/y/z
    dt: float
    up: np.ndarray              # (n, 3)
    radial: np.ndarray          # (n, 3)
    normal: np.ndarray          # (3,)
    along: np.ndarray           # (n,) degrees, 0..360
    dist: np.ndarray            # (n,) epicentral distance, degrees, 0..180

    def component(self, c: str) -> np.ndarray:
        """(n, nt) traces of one of Z, R, T."""
        if c == 'T':
            return np.einsum('nkt,k->nt', self.vel, self.normal)
        axis = {'Z': self.up, 'R': self.radial}[c]
        return np.einsum('nkt,nk->nt', self.vel, axis)

    def spread(self, floor: float = 0.1) -> np.ndarray:
        """sqrt(sin delta), floored: geometric spreading on a sphere."""
        return np.sqrt(np.maximum(np.sin(np.radians(self.dist)), floor))


def line_geometry(position: np.ndarray):
    """Unit up vectors, the line's plane normal, along-line and epicentral angles."""
    up = position / np.linalg.norm(position, axis=1, keepdims=True)
    # The plane is fixed by the first station and the one most nearly
    # perpendicular to it among the near half, so a short or a whole line
    # gives a well-conditioned normal.
    c = np.cross(up[0], up)
    near = (up @ up[0]) > 0
    j = int(np.argmax(np.linalg.norm(c, axis=1) * near))
    normal = c[j] / np.linalg.norm(c[j])
    # Oriented so the line runs the way its names count: the second station
    # is at a small positive angle, not at 360 minus it.
    if np.cross(up[0], up[1]) @ normal < 0:
        normal = -normal
    radial = np.cross(normal, up)
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    along = np.degrees(np.arctan2(np.cross(up[0], up) @ normal, up @ up[0])) % 360.0
    dist = np.degrees(np.arccos(np.clip(up @ up[0], -1.0, 1.0)))
    return up, radial, normal, along, dist


def load_line(h5_path: str, prefix: str = 'GC', channel: str = 'VEL',
              shot: str | None = None) -> Line:
    """The receivers named ``prefix*`` in a bundle, sorted by name."""
    with h5py.File(h5_path, 'r') as f:
        shots = f['shots']
        key = shot if shot is not None else sorted(shots.keys())[0]
        rec = shots[key]['receivers']
        names = sorted(k for k in rec.keys() if k.startswith(prefix))
        if len(names) < 3:
            raise SystemExit(f'{h5_path}: {len(names)} receivers named {prefix}*; '
                             'a line needs at least three')
        frames = {_decode(rec[n][channel].attrs.get('frame', 'cartesian')) for n in names}
        if frames != {'cartesian'}:
            raise SystemExit(f'{h5_path}: {channel} is in frame {sorted(frames)}; '
                             'write the run with receivers.output.frame: cartesian')
        position = np.array([rec[n].attrs['position'] for n in names], dtype=np.float64)
        vel = np.stack([np.asarray(rec[n][channel], dtype=np.float32) for n in names])
        dt = float(f.attrs['dt'])
    up, radial, normal, along, dist = line_geometry(position)
    return Line(names, position, vel, dt, up, radial, normal, along, dist)


def _decode(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def envelope(tr: np.ndarray, dt: float, end_taper: float) -> np.ndarray:
    """|analytic signal| of each row, with nothing wrapped round.

    The FFT's Hilbert transform treats a record as periodic. A record that ends
    mid-wavetrain then leaks its end onto its start -- up to 1e-2 of a trace's
    peak before the first arrival, where every raw sample is exactly zero, which
    an amplitude**0.5 colour scale shows as stripes. Zero-padding to twice the
    length removes the wrap, and a cosine taper over the last ``end_taper``
    seconds removes the step at the end; what is left is below 1e-6. Callers
    should not draw the tapered stretch.
    """
    tr = np.array(tr, dtype=np.float64, copy=True)
    nt = tr.shape[-1]
    m = int(round(end_taper / dt))
    if m > 0:
        tr[..., -m:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, m)))
    nfft = 1 << int(np.ceil(np.log2(2 * nt)))
    return np.abs(hilbert(tr, nfft, axis=-1))[..., :nt]


def bin_rows(a: np.ndarray, nrows: int, signed: bool) -> np.ndarray:
    """(n, nt) -> (n, nrows): each bin keeps its largest swing (with its sign).

    A two-hour record of 25 s waves is hundreds of periods over a few hundred
    pixel rows; an interpolating image would average each period to nothing.
    """
    edges = np.linspace(0, a.shape[1], nrows + 1).astype(int)
    out = np.empty((a.shape[0], nrows), dtype=np.float64)
    rows = np.arange(a.shape[0])
    for j in range(nrows):
        seg = a[:, edges[j]:edges[j + 1]]
        k = np.argmax(np.abs(seg), axis=1)
        out[:, j] = seg[rows, k] if signed else np.abs(seg[rows, k])
    return out, edges


def frame_times(times_txt: str, interp: int, t0: float) -> list:
    """Run times of the frames ``semsws-viz cutaway`` draws from the same snapshots."""
    times = [float(l.split()[1]) for l in open(times_txt) if not l.startswith('#')]
    nk = len(times)
    steps = [(k, j / interp) for k in range(nk) for j in range(interp)
             if j == 0 or k + 1 < nk]
    out = []
    for k, w in steps:
        tt = (1 - w) * times[k] + (w * times[k + 1] if w else 0)
        if tt >= t0:
            out.append(tt)
    return out
