#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Displacement of a moment tensor in an unbounded elastic solid.

Aki & Richards (2002), Quantitative Seismology, eq. 4.29, the double couple of
4.32-4.33 included. With g the direction from the source to the receiver, r
the distance and M s(t) the moment,

    4 pi rho u = N  / r^4          int_{r/vp}^{r/vs} T s(t - T) dT
               + Ip / (vp^2 r^2)   s(t - r/vp)   - Is / (vs^2 r^2)   s(t - r/vs)
               + Fp / (vp^3 r)     s'(t - r/vp)  - Fs / (vs^3 r)     s'(t - r/vs)

where every pattern is a combination of three vectors, g (g.M.g), g tr M and
M.g -- PATTERNS below. Each term is a pattern times a time series, so the
traces are one matrix product.

The integral is a sum over the time samples from the one at or before r/vp to
the one at or before r/vs, and s' a difference of the samples either side:
what the references in ref/ were made with. In closed form both differ from
it by 2e-3 of a trace's peak or less.

Material, source, stations and times are those of the run's configuration.

    python3 generate_analytical.py [config.yaml] [--out ref]
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

#        g (g.M.g)  g tr M   M.g
PATTERNS = np.array([
    [15.0, -3.0, -6.0],    # N
    [6.0, -1.0, -2.0],     # Ip
    [6.0, -1.0, -3.0],     # Is
    [1.0, 0.0, 0.0],       # Fp
    [1.0, 0.0, -1.0],      # Fs
])


def ricker(t, frequency):
    a = (np.pi * frequency * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def displacement(offset, moment, vp, vs, rho, wavelet, dt, steps):
    """(3, steps) displacement at `offset` from the source, sampled from t = 0."""
    r = np.linalg.norm(offset)
    g = offset / r
    vectors = np.array([g * (g @ moment @ g), g * np.trace(moment), moment @ g])

    t = dt * np.arange(steps)
    tp, ts = r / vp, r / vs

    def rate(x):
        return (wavelet(x + dt) - wavelet(x - dt)) / (2.0 * dt)

    # dt sum_j (j dt) s(t - j dt), j = first..last, as a convolution.
    first, last = int(tp / dt), int(ts / dt)
    history = wavelet(dt * np.arange(-last, steps - first))
    ramp = dt * np.arange(first, last + 1)
    near = dt * np.convolve(history, ramp, mode="valid")

    terms = np.array([
        near / r**4,
        wavelet(t - tp) / (vp * r) ** 2,
        -wavelet(t - ts) / (vs * r) ** 2,
        rate(t - tp) / (vp**3 * r),
        -rate(t - ts) / (vs**3 * r),
    ])
    return (PATTERNS @ vectors).T @ terms / (4.0 * np.pi * rho)


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", nargs="?", type=Path, default=here / "config.yaml")
    ap.add_argument("--out", type=Path, help="default: ref/ beside the configuration")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.out or args.config.resolve().parent / "ref"
    out.mkdir(exist_ok=True)

    dt, steps = cfg["simulation"]["dt"], cfg["simulation"]["steps"]
    material = [cfg["material"][k] for k in ("vp", "vs", "rho")]
    (source,) = cfg["sources"]["list"]
    m = {k: float(v) for k, v in source["moment_tensor"].items()}
    moment = np.array([[m["Mxx"], m["Mxy"], m["Mxz"]],
                       [m["Mxy"], m["Myy"], m["Myz"]],
                       [m["Mxz"], m["Myz"], m["Mzz"]]])
    stf = source["wavelet"]
    assert stf["type"] == "ricker"

    def wavelet(t):
        return stf["amplitude"] * ricker(t - stf["delay"], stf["frequency"])

    for station in cfg["receivers"]["list"]:
        offset = np.subtract(station["location"], source["location"])
        u = displacement(offset, moment, *material, wavelet, dt, steps)
        for component, trace in zip("xyz", u):
            np.savetxt(out / f"{station['name']}_{component}.d",
                       np.c_[dt * np.arange(steps), trace], fmt="  %14.8E   %14.8E")
        print(f"{station['name']}: r = {np.linalg.norm(offset):.1f} m, "
              f"peak {np.abs(u).max():.4e} m")


if __name__ == "__main__":
    main()
