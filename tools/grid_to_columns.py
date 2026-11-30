#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert an old Cartesian grid material file to the `columns` form.

The old spelling declares its lattice in three header lines and then carries no
coordinates at all -- the row order *is* the lattice, x fastest:

    nx ny [nz]
    dx dy [dz]
    x0 y0 [z0]
    vp vs rho [qkappa qmu]        <- one line per point, nx*ny*nz of them

The `columns` form names its columns once and then every row carries the point
it belongs to, so the lattice is recovered from the data rather than assumed
from the order:

    columns x y z vp vs rho
    0 0 0  5800 3200 2600
    ...

The conversion is total: every old file has a `columns` spelling. The reverse
is not, which is why this only goes one way -- a lattice with uneven spacing
can be written in the new form and has no header line that can say it.

Two things the old file does not know about itself, so they have to be given:

  --kind      acoustic files carry `vp rho` where elastic ones carry
              `vp vs rho`. Three numbers on a line is ambiguous between an
              elastic point without Q and nothing else, and the header does
              not say which the file is.
  --q         whether the trailing pair is `qkappa qmu`. A five-column elastic
              line is `vp vs rho qkappa qmu`; a three-column acoustic line is
              `vp rho qkappa`. Nothing in the file distinguishes those from a
              file that simply has more columns.

Usage:

    grid_to_columns.py old.txt new.txt --kind elastic
    grid_to_columns.py old.txt new.txt --kind acoustic --q
"""
import argparse
import sys

FIELDS = {
    ("elastic", False): ["vp", "vs", "rho"],
    ("elastic", True): ["vp", "vs", "rho", "qkappa", "qmu"],
    ("acoustic", False): ["vp", "rho"],
    ("acoustic", True): ["vp", "rho", "qkappa"],
}


def data_lines(path):
    """The file's lines with blanks and `#` comments dropped, as the old
    reader drops them."""
    out = []
    with open(path) as f:
        for raw in f:
            s = raw.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out


def convert(src, dst, kind, has_q, fmt):
    lines = data_lines(src)
    if len(lines) < 4:
        sys.exit(f"{src}: {len(lines)} data lines; a grid file needs at least "
                 "three headers and one point")

    counts = [int(float(v)) for v in lines[0].split()]
    steps = [float(v) for v in lines[1].split()]
    origin = [float(v) for v in lines[2].split()]
    dim = len(counts)
    if dim not in (2, 3):
        sys.exit(f"{src}: first line has {dim} numbers; expected 2 or 3")
    if len(steps) != dim or len(origin) != dim:
        sys.exit(f"{src}: the three header lines give {dim}, {len(steps)} and "
                 f"{len(origin)} numbers; all three must agree")

    fields = FIELDS[(kind, has_q)]
    rows = lines[3:]
    want = 1
    for n in counts:
        want *= n
    if len(rows) != want:
        sys.exit(f"{src}: {len(rows)} points for a "
                 f"{'x'.join(str(n) for n in counts)} lattice, which wants "
                 f"{want}. Check --kind and --q: a file read with the wrong "
                 "field list still has the right number of lines, but one "
                 "read with the wrong dimension does not.")

    axes = "xyz"[:dim]
    with open(dst, "w") as out:
        out.write(f"# converted from {src} by grid_to_columns.py\n")
        out.write("columns " + " ".join(axes) + " " + " ".join(fields) + "\n")
        # x fastest, then y, then z -- the order the old reader assumed, kept
        # so the two files can be diffed line by line while checking a
        # conversion. Row order carries nothing now, so any order would do.
        for k in range(counts[2] if dim == 3 else 1):
            for j in range(counts[1]):
                for i in range(counts[0]):
                    idx = (k * counts[1] + j) * counts[0] + i
                    values = rows[idx].split()
                    if len(values) != len(fields):
                        sys.exit(
                            f"{src}: point {idx} has {len(values)} values and "
                            f"--kind {kind}"
                            f"{' --q' if has_q else ''} expects "
                            f"{len(fields)} ({' '.join(fields)})")
                    coords = [origin[0] + i * steps[0], origin[1] + j * steps[1]]
                    if dim == 3:
                        coords.append(origin[2] + k * steps[2])
                    out.write(" ".join(fmt % c for c in coords) + " " +
                              " ".join(values) + "\n")

    print(f"{dst}: {want} points, "
          f"{'x'.join(str(n) for n in counts)} lattice, "
          f"columns {' '.join(axes)} {' '.join(fields)}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="the old grid file")
    ap.add_argument("output", help="the columns file to write")
    ap.add_argument("--kind", choices=("elastic", "acoustic"), required=True,
                    help="which physics the file is for; the file cannot say")
    ap.add_argument("--q", action="store_true",
                    help="the file carries its quality factors")
    ap.add_argument("--format", default="%.12g",
                    help="printf format for the coordinates (default %%.12g)")
    args = ap.parse_args()
    convert(args.input, args.output, args.kind, args.q, args.format)


if __name__ == "__main__":
    main()
