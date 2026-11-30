#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build an observation file from simple CSV source/receiver lists.

This is the suggested workflow when a user has source / receiver tables
exported from an external tool (geometry surveys, vibroseis logs, etc.)
and wants to feed them into `semsws-driver run`.

Usage:
    python examples/make_demo_inputs.py \\
        --sources    examples/demo_inputs/sources.csv \\
        --receivers  examples/demo_inputs/receivers.csv \\
        --output     observations.h5 \\
        --dt 5e-4 --n-samples 200 --space-dim 2

    semsws-driver run \\
        --config examples/2d_acoustic_local.yaml \\
        --inputs observations.h5 \\
        --workdir ./work

CSV formats
-----------

sources.csv columns (header row required):
    shot_id, source_id, type, x, y[, z], freq, delay
    [, dx, dy[, dz]]                    # required for type=force
    [, mxx, myy, mzz, mxy, mxz, myz]    # required for type=moment_tensor

    Allowed `type` values: pressure | force | moment_tensor.
    `freq` and `delay` parameterise a Ricker STF (Hz, seconds).
    For 2D space_dim=2, omit z / dz / Mxz / Myz / Mzz columns.

receivers.csv columns:
    shot_id, receiver_id, x, y[, z][, label]

Every position is absolute, so the file is placed as written. A station is
one position (named by its `label`, else R0001, R0002, ... in order of first
appearance), shared by the shots that list it; each shot records `--record`
(PS by default) at its own receivers, through zero records that say so.

For other inputs (custom STFs, observed records with weights, fibres,
datums), see `semsws_driver.io.observation`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

# Allow running directly from the repo without `pip install`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semsws_driver.io import observation_schema as S
from semsws_driver.io.observation import Observation, Source, Station


def ricker_samples(n: int, dt: float, freq: float, delay: float) -> np.ndarray:
    """Standard Ricker (Mexican hat) wavelet samples."""
    t = np.arange(n) * dt - delay
    x = (np.pi * freq * t) ** 2
    return ((1.0 - 2.0 * x) * np.exp(-x)).astype(np.float64)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _read_position(row: dict, space_dim: int) -> list[float]:
    pos = [float(row["x"]), float(row["y"])]
    if space_dim == 3:
        pos.append(float(row["z"]))
    return pos


def _read_force_direction(row: dict, space_dim: int) -> list[float]:
    d = [float(row["dx"]), float(row["dy"])]
    if space_dim == 3:
        d.append(float(row["dz"]))
    return d


def _read_moment_tensor(row: dict, space_dim: int) -> list[float]:
    if space_dim == 2:
        # 2D canonical order: Mxx, Myy, Mxy
        return [float(row["mxx"]), float(row["myy"]), float(row["mxy"])]
    # 3D canonical order: Mxx, Myy, Mzz, Mxy, Mxz, Myz
    return [float(row[k]) for k in ("mxx", "myy", "mzz", "mxy", "mxz", "myz")]


def build_observation(
    *,
    sources_csv: Path,
    receivers_csv: Path,
    dt: float,
    n_samples: int,
    space_dim: int,
    t0: float = 0.0,
    record: str = S.KEY_PS,
) -> Observation:
    src_rows = _read_csv(sources_csv)
    rcv_rows = _read_csv(receivers_csv)
    obs = Observation(dt=dt, n_samples=n_samples, space_dim=space_dim, t0=t0)

    sources: dict[int, list] = defaultdict(list)
    for row in sorted(src_rows, key=lambda r: (int(r["shot_id"]), int(r["source_id"]))):
        kind = row["type"].strip().lower()
        if kind not in S.SOURCE_TYPES:
            raise ValueError(
                f"sources.csv: unknown type {kind!r} (allowed: pressure | "
                f"force | moment_tensor)")
        stf = ricker_samples(n_samples, dt, freq=float(row["freq"]),
                             delay=float(row["delay"]))
        pos = _read_position(row, space_dim)
        if kind == "force":
            src = Source.force(pos, _read_force_direction(row, space_dim), stf)
        elif kind == "moment_tensor":
            src = Source.moment_tensor(pos, stf, m=_read_moment_tensor(row, space_dim))
        else:
            src = Source.pressure(pos, stf)
        sources[int(row["shot_id"])].append(src)

    name_at: dict[tuple, str] = {}
    recorded: dict[int, list[str]] = defaultdict(list)
    for row in rcv_rows:
        pos = tuple(_read_position(row, space_dim))
        if pos not in name_at:
            name_at[pos] = (row.get("label") or "") or f"R{len(name_at) + 1:04d}"
            obs.add_station(Station(name_at[pos], pos))
        recorded[int(row["shot_id"])].append(name_at[pos])

    shape = (n_samples,) if record == S.KEY_PS else (space_dim, n_samples)
    for sid in sorted(sources):
        shot = obs.add_shot(sid, sources[sid])
        for name in recorded.get(sid, []):
            shot.add_data(name, record, np.zeros(shape))
    return obs


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", required=True, type=Path)
    ap.add_argument("--receivers", required=True, type=Path)
    ap.add_argument("--output", "-o", required=True, type=Path)
    ap.add_argument("--dt", type=float, required=True,
                    help="the record's time step (seconds)")
    ap.add_argument("--n-samples", type=int, required=True,
                    help="the record's samples: the window every run computes")
    ap.add_argument("--space-dim", type=int, choices=(2, 3), default=2)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--record", default=S.KEY_PS, choices=S.STATION_KEYS,
                    help="what every shot records at its receivers")
    ap.add_argument("--no-overwrite", action="store_true")
    args = ap.parse_args(argv)

    obs = build_observation(
        sources_csv=args.sources, receivers_csv=args.receivers,
        dt=args.dt, n_samples=args.n_samples, space_dim=args.space_dim,
        t0=args.t0, record=args.record,
    )
    if not obs.shots:
        print("error: no shots produced (empty CSVs?)", file=sys.stderr)
        return 1
    if args.no_overwrite and args.output.exists():
        print(f"error: {args.output} exists", file=sys.stderr)
        return 1
    out = obs.write(args.output)
    n_src = sum(len(s.sources) for s in obs.shots.values())
    print(f"wrote {out}")
    print(f"  {len(obs.shots)} shot(s), {n_src} source(s), {len(obs.stations)} station(s), "
          f"dt={args.dt}, n_samples={args.n_samples}, space_dim={args.space_dim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
