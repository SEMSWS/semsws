# SPDX-License-Identifier: GPL-3.0-or-later
"""A small synthetic receiver line: a pulse travelling round a great circle."""
from __future__ import annotations

import h5py
import numpy as np
import pytest

R_EARTH = 6.371e6


def write_line(path, n=36, nt=4000, dt=1.0, t0=50.0, speed_deg_per_s=0.02, prefix='GC'):
    """n stations every 360/n degrees on the equator, a Ricker on Z arriving at
    t0 + along/speed both ways round, and zeros everywhere else."""
    along = np.arange(n) * 360.0 / n
    lon = np.radians(along)
    pos = np.stack([np.cos(lon), np.sin(lon), np.zeros(n)], axis=1) * R_EARTH
    t = np.arange(nt) * dt
    vel = np.zeros((n, 3, nt), dtype=np.float32)
    for i, a in enumerate(along):
        for d in (a, 360.0 - a):
            ta = t0 + d / speed_deg_per_s
            x = (np.pi * 0.02 * (t - ta)) ** 2
            vel[i] += (pos[i] / R_EARTH)[:, None] * ((1 - 2 * x) * np.exp(-x))[None, :]
    vel[np.abs(vel) < 1e-6] = 0.0
    with h5py.File(path, 'w') as f:
        f.attrs['dt'] = dt
        f.attrs['format_version'] = '3.0'
        rec = f.create_group('shots/0000/receivers')
        for i in range(n):
            g = rec.create_group(f'{prefix}{i:03d}')
            g.attrs['position'] = pos[i]
            ds = g.create_dataset('VEL', data=vel[i])
            ds.attrs['frame'] = 'cartesian'
    return path


@pytest.fixture
def line_h5(tmp_path):
    return write_line(tmp_path / 'line.h5')
