#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare semsws seismograms with nms mode summation, with no free parameter.

    compare.py --sem RUN_OUTPUT_DIR --nms NMS_DIR [--min-corr 0.995] [--json out.json]

NMS_DIR is what run_reference.sh wrote: the U{Z,N,E}_<name> traces, nms's
source.gnu and nms_inputs.json (time step, decimation, wavelet, station
names, all from the run YAML by make_nms_inputs.py).  RUN_OUTPUT_DIR holds the
solver's ASCII receiver files, <name>_<z|n|e>_<shot>.d (or <name>_..._<shot>.v
for VEL); the directory the run was started from also works if it contains
simulation.directory.

The operator (see make_nms_inputs.py for the derivation):

    nms     = u_d * g        u_d: response to M(t) = M delta(t), g: nms's
    semsws  = u_d * s             band-pass pulse centred at t0, s: the YAML
                                  wavelet with unit amplitude
    A = nms * s,   B = semsws * g        -> both u_d * g * s

on nms's grid t_i = i*dt (dt a multiple of the solver's), from the common
origin time 0.  Both convolutions are causal with lags >= 0, so A and B agree
up to the end of the record however it is truncated; no window is trimmed.
Physical time is t_i - t0, because g carries its centre t0 into both.

Per trace: zero-lag correlation, amplitude ratio rms(B)/rms(A) (solver over
reference) and the lag of the cross-correlation peak (positive: solver late).
Exit status 1 when the mean correlation is below --min-corr, or the mean
amplitude ratio is further than --max-amp-dev from 1 (when given).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

COMPONENTS = (("z", "UZ"), ("n", "UN"), ("e", "UE"))


def wavelet_shape(meta: dict, n: int, dt: float) -> np.ndarray:
    """The solver's wavelet at amplitude 1, sampled at t = i*dt.

    Same formula and the same cut-off as SourceTimeFunction::Ricker / Gaussian.
    """
    w = meta["wavelet"]
    f0, delay = w["frequency"], w["delay"]
    t = np.arange(n) * dt - delay
    if w["type"] == "ricker":
        a = (math.pi * f0 * t) ** 2
        s = (1.0 - 2.0 * a) * np.exp(-a)
        s[np.abs(s) < 1e-6] = 0.0
    elif w["type"] == "gaussian":
        sigma = 1.0 / (2.0 * math.pi * f0)
        s = np.exp(-0.5 * t * t / sigma ** 2)
        s[s < 1e-10] = 0.0
    else:
        raise ValueError(f"wavelet type {w['type']}")
    return s


def causal_conv(x: np.ndarray, h: np.ndarray, dt: float) -> np.ndarray:
    """y[i] = dt * sum_{j<=i} x[j] h[i-j], i < len(x): nms's apply_source_filter."""
    n = len(x)
    m = 1 << int(math.ceil(math.log2(2 * n)))
    y = np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(h[:n], m), m)[:n]
    return y * dt


def load_nms_trace(path: Path, nbt: int) -> np.ndarray:
    # The time column is written f8.1 and rounds a non-integer dt; the sample
    # index is the time.
    d = np.loadtxt(path)
    if d.ndim != 2 or d.shape[0] != nbt:
        raise SystemExit(f"compare: {path} has {d.shape[0]} samples, nms.dat says {nbt}")
    return d[:, 1]


def load_source_gnu(path: Path, nbt: int) -> np.ndarray:
    # nms writes g(i) against dt*i, but g(i) is the value at lag (i-1)*dt:
    # apply_source_filter pairs data(j) with g(i-j+1).  Column 2, index 0 = lag 0.
    g = np.loadtxt(path)[:, 1]
    if len(g) != nbt:
        raise SystemExit(f"compare: {path} has {len(g)} samples, expected {nbt}")
    return g


def find_sem_dir(sem: Path, config: str | None) -> Path:
    if glob.glob(str(sem / "*_z_*.[dv]")):
        return sem
    if config:
        try:
            import yaml
            cfg = yaml.safe_load(Path(config).read_text())
            sub = sem / Path(cfg["simulation"]["directory"]).name
            if glob.glob(str(sub / "*_z_*.[dv]")):
                return sub
        except Exception:  # noqa: BLE001 -- fall through to the message below
            pass
    raise SystemExit(f"compare: no semsws ASCII traces (<name>_z_<shot>.d) in {sem}")


def load_sem_trace(sem_dir: Path, name: str, comp: str, ext: str,
                   meta: dict) -> np.ndarray:
    hits = sorted(glob.glob(str(sem_dir / f"{name}_{comp}_*.{ext}")))
    if len(hits) != 1:
        raise SystemExit(f"compare: expected one {name}_{comp}_*.{ext} in {sem_dir}, "
                         f"found {len(hits)}")
    d = np.loadtxt(hits[0])
    t, x = d[:, 0], d[:, 1]
    dt = meta["sem_dt"]
    if len(t) > 1 and abs((t[1] - t[0]) - dt) > 1e-6 * dt:
        raise SystemExit(f"compare: {hits[0]} has dt {t[1] - t[0]}, the YAML says {dt}")
    i0 = int(round(-t[0] / dt))           # the sample at origin time 0
    if i0 < 0 or abs(t[i0]) > 1e-6 * dt + 1e-9:
        raise SystemExit(f"compare: {hits[0]} has no sample at t = 0")
    k, nbt = meta["decimation"], meta["nms_nbt"]
    y = x[i0::k][:nbt]
    if len(y) < nbt:
        raise SystemExit(f"compare: {hits[0]} is shorter than the reference "
                         f"({len(y)} < {nbt} samples at {meta['nms_dt']} s); "
                         "did the run finish?")
    return y


def lag_of_peak(a: np.ndarray, b: np.ndarray, dt: float, max_lag: float) -> float:
    """Lag of b relative to a at the peak of their normalised cross-correlation.

    Each lag is normalised over the samples the two overlap at that lag, not
    over the whole record: a mode sum rings to the end of the window, and the
    unnormalised peak is pulled toward zero by the part that slides out.
    Parabolic interpolation between samples.
    """
    n = len(a)
    L = max(1, min(int(round(max_lag / dt)), n // 4))
    lags = np.arange(-L, L + 1)
    vals = np.empty(len(lags))
    for i, k in enumerate(lags):
        x, y = (a[:n - k], b[k:]) if k >= 0 else (a[-k:], b[:n + k])
        den = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
        vals[i] = float(np.dot(x, y)) / den if den > 0 else 0.0
    i = int(np.argmax(vals))
    lag = float(lags[i])
    if 0 < i < len(lags) - 1:
        ym, y0, yp = vals[i - 1], vals[i], vals[i + 1]
        den = ym - 2.0 * y0 + yp
        if den < 0.0:
            lag += 0.5 * (ym - yp) / den
    return lag * dt


def reference_stability(nms: Path, meta: dict, s: np.ndarray, g: np.ndarray,
                        win: np.ndarray) -> dict:
    """Correlation of the reference with itself truncated higher up, per trace.

    nms/conv holds a run identical but for f4 (so it sums modes further up).
    Each is filtered with the other's wavelet, A1 * g2 against A2 * g1, which
    is the same operator on both; what is left is the truncation of the mode
    sum.  Empty when there is no conv run.
    """
    conv = nms / "conv"
    if not (conv / "source.gnu").exists():
        return {}
    dt, nbt = meta["nms_dt"], meta["nms_nbt"]
    g2 = load_source_gnu(conv / "source.gnu", nbt)
    out = {}
    for st in meta["stations"]:
        for comp, pref in COMPONENTS:
            a1 = causal_conv(causal_conv(load_nms_trace(nms / f"{pref}_{st['nms']}", nbt),
                                         s, dt), g2, dt)[win]
            a2 = causal_conv(causal_conv(load_nms_trace(conv / f"{pref}_{st['nms']}", nbt),
                                         s, dt), g, dt)[win]
            den = math.sqrt(float(np.dot(a1, a1)) * float(np.dot(a2, a2)))
            out[(st["sem"], comp.upper())] = float(np.dot(a1, a2) / den) if den > 0 else 1.0
    return out


def compare(sem: Path, nms: Path, max_lag: float = 50.0, min_rel_amp: float = 1e-3,
            tmin: float | None = None, tmax: float | None = None,
            ref_stability: float = 0.999) -> dict:
    meta = json.loads((nms / "nms_inputs.json").read_text())
    dt, nbt, t0 = meta["nms_dt"], meta["nms_nbt"], meta["nms_t0"]
    ext = "d" if meta["receiver_type"] == "DISP" else "v"
    sem_dir = find_sem_dir(sem, meta.get("config"))

    g = load_source_gnu(nms / "source.gnu", nbt)
    s = wavelet_shape(meta, nbt, dt)
    tphys = np.arange(nbt) * dt - t0
    win = np.ones(nbt, bool)
    if tmin is not None:
        win &= tphys >= tmin
    if tmax is not None:
        win &= tphys <= tmax

    traces = []
    for st in meta["stations"]:
        for comp, pref in COMPONENTS:
            ref = load_nms_trace(nms / f"{pref}_{st['nms']}", nbt)
            sol = load_sem_trace(sem_dir, st["sem"], comp, ext, meta)
            a = causal_conv(ref, s, dt)[win]
            b = causal_conv(sol, g, dt)[win]
            traces.append({"station": st["sem"], "component": comp.upper(),
                           "a": a, "b": b})

    stab = reference_stability(nms, meta, s, g, win)
    rms_ref_max = max(np.sqrt(np.mean(t["a"] ** 2)) for t in traces)
    rows = []
    for t in traces:
        a, b = t["a"], t["b"]
        ra, rb = np.sqrt(np.mean(a ** 2)), np.sqrt(np.mean(b ** 2))
        row = {"station": t["station"], "component": t["component"],
               "rms_ref": float(ra), "rms_sem": float(rb)}
        key = (t["station"], t["component"])
        if key in stab:
            row["ref_stability"] = stab[key]
        if ra < min_rel_amp * rms_ref_max:
            row["skipped"] = f"reference rms below {min_rel_amp:g} of the largest"
        elif stab.get(key, 1.0) < ref_stability:
            row["skipped"] = (f"reference not converged in the mode sum "
                              f"(stability {stab[key]:.5f} < {ref_stability:g})")
        else:
            row["corr"] = float(np.dot(a, b) / (ra * rb * len(a))) if rb > 0 else 0.0
            row["amp_ratio"] = float(rb / ra)
            row["lag_s"] = lag_of_peak(a, b, dt, max_lag)
        rows.append(row)

    used = [r for r in rows if "corr" in r]
    if not used:
        raise SystemExit("compare: every trace was skipped")
    corr = np.array([r["corr"] for r in used])
    ratio = np.array([r["amp_ratio"] for r in used])
    lag = np.array([r["lag_s"] for r in used])
    return {
        "n_traces": len(used), "n_skipped": len(rows) - len(used),
        "mean_corr": float(corr.mean()), "min_corr": float(corr.min()),
        "mean_amp_ratio": float(ratio.mean()),
        "amp_ratio_rms_spread": float(ratio.std()),
        "mean_lag_s": float(lag.mean()), "max_abs_lag_s": float(np.abs(lag).max()),
        "window_s": [float(tphys[win][0]), float(tphys[win][-1])],
        "convergence_checked": bool(stab),
        "dt_s": dt, "band_hz": meta["band_hz"], "traces": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sem", type=Path, required=True,
                    help="directory with the solver's ASCII receiver traces")
    ap.add_argument("--nms", type=Path, required=True,
                    help="directory run_reference.sh wrote")
    ap.add_argument("--min-corr", type=float, default=0.995,
                    help="fail when the mean correlation is below this")
    ap.add_argument("--max-amp-dev", type=float, default=None,
                    help="fail when |mean amplitude ratio - 1| exceeds this")
    ap.add_argument("--max-lag", type=float, default=50.0,
                    help="largest lag searched [s] (default 50)")
    ap.add_argument("--min-rel-amp", type=float, default=1e-3,
                    help="skip traces whose reference rms is below this "
                         "fraction of the largest (a nodal component)")
    ap.add_argument("--ref-stability", type=float, default=0.999,
                    help="skip traces whose reference changes by more than this "
                         "correlation when the mode sum is truncated higher up "
                         "(needs NMS_DIR/conv from run_reference.sh; default 0.999)")
    ap.add_argument("--tmin", type=float, help="window start, s after origin")
    ap.add_argument("--tmax", type=float, help="window end, s after origin")
    ap.add_argument("--json", type=Path, help="write the numbers here")
    args = ap.parse_args(argv)

    r = compare(args.sem, args.nms, args.max_lag, args.min_rel_amp, args.tmin, args.tmax,
                args.ref_stability)

    print(f"{'trace':<10} {'corr':>8} {'amp ratio':>10} {'lag [s]':>8} {'ref stab':>9}")
    for row in r["traces"]:
        tag = f"{row['station']}.{row['component']}"
        rs = f"{row['ref_stability']:9.5f}" if "ref_stability" in row else f"{'-':>9}"
        if "skipped" in row:
            print(f"{tag:<10} skipped: {row['skipped']}")
        else:
            print(f"{tag:<10} {row['corr']:8.5f} {row['amp_ratio']:10.5f} "
                  f"{row['lag_s']:8.2f} {rs}")
    if not r["convergence_checked"]:
        print("\nnote: no NMS_DIR/conv run, the reference's own convergence was not checked")
    print(f"\n{r['n_traces']} traces ({r['n_skipped']} skipped), "
          f"band {'/'.join(f'{f*1e3:g}' for f in r['band_hz'])} mHz, "
          f"window {r['window_s'][0]:.0f}..{r['window_s'][1]:.0f} s after origin")
    print(f"mean correlation   {r['mean_corr']:.5f}  (min {r['min_corr']:.5f})")
    print(f"mean amp ratio     {r['mean_amp_ratio']:.5f}  "
          f"(rms spread {100 * r['amp_ratio_rms_spread']:.2f} %)")
    print(f"mean lag           {r['mean_lag_s']:+.2f} s  (max |lag| {r['max_abs_lag_s']:.2f} s)")
    if args.json:
        args.json.write_text(json.dumps(r, indent=2) + "\n")

    ok = r["mean_corr"] >= args.min_corr
    if args.max_amp_dev is not None:
        ok &= abs(r["mean_amp_ratio"] - 1.0) <= args.max_amp_dev
    if not ok:
        print("FAIL", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
