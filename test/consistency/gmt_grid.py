# SPDX-License-Identifier: GPL-3.0-or-later
"""Write a relief grid in the form the mesher reads.

The mesher takes topography as a netCDF-classic file -- what ETOPO and GEBCO
are published as -- and reads it against the published format rather than
through a library, so a test that wants relief has to produce one. That is a
few dozen lines: a fixed header naming two dimensions, a rank-two elevation
array and the two coordinate arrays that give its extent.

Published relief is not what a test wants anyway. A grid written here states
exactly what shape it is, so the assertion can be "the stations followed *this*
much relief" rather than "they moved, and the surface presumably explains it".
"""

from __future__ import annotations

import struct
from pathlib import Path


def _name(text: str) -> bytes:
    """A netCDF name: its length, its bytes, padded to a multiple of four."""
    raw = text.encode("ascii")
    pad = (-len(raw)) % 4
    return struct.pack(">I", len(raw)) + raw + b"\x00" * pad


def write_grid(path: Path, lats: list[float], lons: list[float],
               z: list[list[float]]) -> Path:
    """One elevation array over `lats` x `lons`, in metres, positive outward.

    `z[j][i]` is the elevation at (`lats[j]`, `lons[i]`). Written as float, and
    the coordinates as double, which is the combination the published grids use
    and the only one the reader accepts.
    """
    n_lat, n_lon = len(lats), len(lons)
    assert len(z) == n_lat and all(len(row) == n_lon for row in z)

    ABSENT = struct.pack(">II", 0, 0)          # an empty attribute list
    header = b"CDF\x01" + struct.pack(">I", 0)  # magic, numrecs

    # Dimensions, in the order the variables refer to them by index.
    header += struct.pack(">II", 10, 2)
    header += _name("lat") + struct.pack(">I", n_lat)
    header += _name("lon") + struct.pack(">I", n_lon)
    header += ABSENT                            # no global attributes

    def var(name: str, dims: list[int], nc_type: int, nbytes: int) -> bytes:
        body = _name(name) + struct.pack(">I", len(dims))
        for d in dims:
            body += struct.pack(">I", d)
        # vsize is padded to four bytes; `begin` is filled in below, once the
        # header's own length is known.
        return body + ABSENT + struct.pack(">III", nc_type, nbytes, 0)

    lat_bytes = 8 * n_lat
    lon_bytes = 8 * n_lon
    z_bytes = 4 * n_lat * n_lon

    def pad4(n: int) -> int:
        return n + (-n) % 4

    header += struct.pack(">II", 11, 3)
    var_start = len(header)
    header += var("lat", [0], 6, pad4(lat_bytes))
    header += var("lon", [1], 6, pad4(lon_bytes))
    header += var("z", [0, 1], 5, pad4(z_bytes))

    # Now that the header is complete, each variable's data offset is known.
    # The three `begin` fields are the last word of each variable record.
    body = bytearray(header)
    offsets, at = [], len(header)
    for nbytes in (lat_bytes, lon_bytes, z_bytes):
        offsets.append(at)
        at += pad4(nbytes)

    pos = var_start
    for name, dims, nbytes, begin in (
            ("lat", [0], lat_bytes, offsets[0]),
            ("lon", [1], lon_bytes, offsets[1]),
            ("z", [0, 1], z_bytes, offsets[2])):
        record = len(var(name, dims, 6, 0))
        struct.pack_into(">I", body, pos + record - 4, begin)
        pos += record

    out = bytes(body)
    out += struct.pack(f">{n_lat}d", *lats)
    out += struct.pack(f">{n_lon}d", *lons)
    for row in z:
        out += struct.pack(f">{n_lon}f", *row)

    path.write_bytes(out)
    return path
