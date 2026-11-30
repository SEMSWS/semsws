#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert an ETOPO relief grid to the text grid the ocean load reads.

ETOPO is published as a raster of elevations in metres above sea level, one
16-bit integer per cell, latitude running north to south and longitude east
from the *prime meridian*, not from the date line. At four arc minutes that is
2700 by 5400 values.

The longitude origin is worth checking rather than assuming: reading it as
starting at 180 west puts Everest at 208 metres below sea level and the Sahara
under 4.7 kilometres of water. Four probes at places whose elevation is not in
doubt settle it in a second.

`boundary.ocean_load` with `source: grid` reads elevation in metres, positive
up and negative under the sea, on a grid given by its corner coordinates
rather than by a resolution -- the text format of GriddedSurface -- which is
what this writes:

    etopo_to_grid.py etopo4.bin bathy.txt --arcmin 4 --box 30 46 128 148

    boundary:
      ocean_load: {enabled: true, source: grid, grid: bathy.txt}

The mesher's own relief does not go through here: sphere_mesh -topo reads a
netCDF grid directly and filters it to the mesh.

--decimate keeps every Nth cell, for a grid far finer than the surface it is
read at.
"""
import argparse
import os
import struct
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', help='the raw 16-bit raster')
    ap.add_argument('output', help='grid file to write')
    ap.add_argument('--arcmin', type=float, default=4.0,
                    help='cell size in arc minutes (default 4)')
    ap.add_argument('--header', type=int, default=2,
                    help='bytes to skip before the data (default 2)')
    ap.add_argument('--big-endian', action='store_true',
                    help='the raster is big-endian; the default is little')
    ap.add_argument('--lon-origin', type=float, default=0.0,
                    help='longitude of the first column (default 0, the prime '
                         'meridian)')
    ap.add_argument('--box', nargs=4, type=float,
                    metavar=('LAT0', 'LAT1', 'LON0', 'LON1'),
                    help='cut out a region instead of writing the globe')
    ap.add_argument('--decimate', type=int, default=1,
                    help='keep every Nth cell, for a grid far finer than '
                         'the surface it is read at')
    args = ap.parse_args()

    n_lon = int(round(360.0 * 60.0 / args.arcmin))
    n_lat = int(round(180.0 * 60.0 / args.arcmin))
    expect = n_lat * n_lon * 2 + args.header
    actual = os.path.getsize(args.input)
    if actual != expect:
        sys.exit(f"{args.input} is {actual} bytes; {args.arcmin} arc minutes "
                 f"with a {args.header}-byte header wants {expect} "
                 f"({n_lat} x {n_lon} 16-bit values)")

    order = '>' if args.big_endian else '<'
    with open(args.input, 'rb') as f:
        f.read(args.header)
        raw = f.read(n_lat * n_lon * 2)
    values = struct.unpack(f"{order}{n_lat * n_lon}h", raw)

    # The raster runs north to south; the grid format runs south to north.
    step = args.arcmin / 60.0
    rows = []
    for j in range(n_lat):
        lat = 90.0 - (j + 0.5) * step
        rows.append((lat, values[j * n_lon:(j + 1) * n_lon]))
    rows.reverse()
    # Columns run east from the origin; rewrite them onto -180..180 so that a
    # box in ordinary coordinates selects what it says.
    lons = []
    for i in range(n_lon):
        lon = args.lon_origin + (i + 0.5) * step
        while lon > 180.0:
            lon -= 360.0
        while lon < -180.0:
            lon += 360.0
        lons.append(lon)
    order_i = sorted(range(n_lon), key=lambda i: lons[i])
    lons = [lons[i] for i in order_i]
    rows = [(lat, [row[i] for i in order_i]) for lat, row in rows]

    keep_j = list(range(len(rows)))
    keep_i = list(range(n_lon))
    if args.box:
        b_lat0, b_lat1, b_lon0, b_lon1 = args.box
        keep_j = [j for j in keep_j if b_lat0 <= rows[j][0] <= b_lat1]
        keep_i = [i for i in keep_i if b_lon0 <= lons[i] <= b_lon1]
    keep_j = keep_j[::args.decimate]
    keep_i = keep_i[::args.decimate]
    if len(keep_j) < 2 or len(keep_i) < 2:
        sys.exit("the selection leaves fewer than two cells in a direction")

    lat0, lat1 = rows[keep_j[0]][0], rows[keep_j[-1]][0]
    lon0, lon1 = lons[keep_i[0]], lons[keep_i[-1]]

    lo = hi = None
    with open(args.output, 'w') as out:
        out.write(f"# {os.path.basename(args.input)}, "
                  f"{args.arcmin} arc minutes, every {args.decimate} cell\n")
        out.write(f"{len(keep_j)} {len(keep_i)} {lat0} {lat1} {lon0} {lon1}\n")
        for j in keep_j:
            row = [rows[j][1][i] for i in keep_i]
            lo = min(row) if lo is None else min(lo, min(row))
            hi = max(row) if hi is None else max(hi, max(row))
            out.write(' '.join(str(v) for v in row) + '\n')

    print(f"wrote {args.output}: {len(keep_j)} x {len(keep_i)}, "
          f"elevation {lo} to {hi} m")


if __name__ == '__main__':
    main()
