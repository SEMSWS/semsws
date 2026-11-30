#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Write modeslib `nms` inputs for the same source and stations as a semsws run.

    make_nms_inputs.py examples/global/1_prem_spherical.yaml -o OUT

writes OUT/nms.dat, OUT/sources.dat, OUT/receivers.dat and OUT/nms_inputs.json,
and the same in OUT/conv with only f4 raised to the top of the catalogue (a
second, longer mode sum compare.py uses to find where the reference has not
converged).  nms_inputs.json is not read by nms: it records what compare.py needs to process
the solver's traces with the same operator (time step, decimation, wavelet,
station names) so that nothing has to be re-derived from the YAML twice.

Only the inputs are written here; run_reference.sh runs minosy and nms.

How the two codes are made to mean the same thing
=================================================

Everything below was read from the two sources (semsws: src/geo/GeoCoords.cpp,
src/geo/GeoTransform.cpp, src/config/YamlConfig.cpp, src/srcrecv/source/
SourceTimeFunction.cpp and SourceLocation.cpp, src/srcrecv/receiver/
ReceiverIO.cpp, src/coupling/CoupledSimulationFacade.cpp; modeslib:
nms/global_main.f90, nms/module_modes.f90, nms/time_function.f90 and
doc/modeslib_doc.tex). docs/gr/NORMAL_MODES.md carries the same derivation.

Source time function.  semsws injects f = -div(M s(t) delta(x - xs)) as the
weak-form load M_dj dphi_i/dx_j s(t) (MomentTensorSource), so s(t) is the
*moment* function, M(t) = M s(t), with s = amplitude * Ricker(t - delay),
sampled at t = i*dt in absolute simulation time (SourceTimeFunction::Ricker,
the operator uses step round(t/dt)).  nms has its wavelet hard-coded to
'heavis': g(t) = amplitude * band-pass(delta(t - t0)), zero phase, flat gain 1
between f2 and f3, cosine tapers to f1 and f4, and an extra ramp over
0 <= t <= t0/5.  Output channel 2 is documented as "displacement for a Dirac
source": in module_modes.f90 the per-mode series is i/omega * exp(i omega t)
on top of an excitation that carries the sign of -M:eps*, i.e. sum A sin(wt)/w
with A = M:eps*(xs) s(xr) -- the time derivative of the step response, which is
the displacement for M(t) = M delta(t).  So, with u_d that impulse response,

    nms channel 2      = u_d * g          (g centred at t0)
    semsws DISP        = u_d * s

and the comparison is   nms * s   against   semsws * g   -- the same operator on
both sides, no shift, no scale.  compare.py does exactly that, with g read
from the `source.gnu` nms writes.  Both convolutions are causal on the same
grid starting at the origin time, so truncating either record at the end of
the run changes nothing before that end; there is no edge window to trim.
(channel 3 and semsws VEL pair the same way.)

Moment units.  nms scales minosy's eigenfunctions by 1/sqrt(rhobar a^3) and
their radial derivatives by a further 1/a with rhobar = 5515 kg/m^3 and a in
metres, and frequencies are in rad/s: a moment in N m gives metres.  semsws is
SI throughout.  The wavelet amplitude in the YAML multiplies the tensor in the
solver, so here it goes into the tensor: sources.dat gets M_ij * amplitude in
N m, nms.dat gets amplitude 1, and compare.py convolves with the
unit-amplitude wavelet shape.

Moment tensor components.  semsws reads Mrr..Mtp in the CMT convention
(r up, theta south, phi east, include/geo/GeoCoords.hpp) and nms reads
Mrr, Mtt, Mpp, Mrt, Mrp, Mtp with theta colatitude and phi east
(global_main.f90 / SkNfun): the same six numbers in the same order.  A
Cartesian tensor (Mxx..Myz) is rotated back with semsws's own formula.

Coordinates.  semsws turns a geographic latitude into a geocentric one with
(1 - 1/299.8)^2 even on a sphere (GeoTransform::Colatitude) unless the entry
says `geocentric_latitude: true`; nms's own correction uses 0.993277.  The
geocentric latitude is computed here with semsws's constant and nms's
correction is switched off, so both codes put the point at the same place.
Depth: both measure it from the surface radius, 6371 km (semsws's datum is the
mesh's free surface, which is that radius for this mesh); nms wants km.

Components.  semsws frame: zne writes up = e_r, north = -e_theta, east = e_phi
at each receiver's position (GeoCoords.cpp FrameAt, ReceiverIO.cpp).  nms with
component rotation off writes Z = r, N = -theta, E = phi (RkNfun).  Same signs,
so rotation is left off and UZ/UN/UE pair with _z/_n/_e.

Origin time.  semsws's origin is absolute time 0 (records at t0 + k*dt with
simulation.t0 = 0 here, recorded before each step, so sample k is u(k*dt)).
nms's mode sum starts at its origin 0 too, and its output sample i sits at
(i-1)*dt with the g delay t0 inside it.  After the cross-convolution both
traces carry the same t0, so they are aligned sample for sample; physical time
is (i-1)*dt - t0.  The last t0 seconds of the run are what that costs.

Time step.  nms dt is an integer multiple k of the solver's dt, so every nms
sample is a solver sample; its length is the solver's record (steps samples).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import yaml

# include/geo/GeoConstants.hpp: kEarthFlattening = 1/299.8
SEM_ONE_MINUS_F_SQ = (1.0 - 1.0 / 299.8) ** 2

HERE = Path(__file__).resolve().parent
CATALOGUE_CSV = HERE / "prem_elastic_nograv.csv"
# nms keeps modes up to coef_damp2 * f4 (module_modes.f90) and drops, without
# a word, any l the catalogue does not have (util_fctp.f90 get_Lmax).
NMS_FMAX_FACTOR = 1.15


def geocentric_lat(lat_deg: float, geocentric: bool) -> float:
    """semsws GeographicToGeocentricLatitude, or the value as given."""
    if geocentric:
        return lat_deg
    lat = math.radians(lat_deg)
    return math.degrees(math.atan2(SEM_ONE_MINUS_F_SQ * math.sin(lat),
                                   max(1e-30, math.cos(lat))))


def cartesian_to_rtp(m: dict, theta: float, phi: float) -> dict:
    """semsws MomentTensorToSpherical: C = A^T S A, A columns e_r e_t e_p."""
    st, ct, sp, cp = math.sin(theta), math.cos(theta), math.sin(phi), math.cos(phi)
    a = [[st * cp, ct * cp, -sp], [st * sp, ct * sp, cp], [ct, -st, 0.0]]
    s = [[m["Mxx"], m["Mxy"], m["Mxz"]],
         [m["Mxy"], m["Myy"], m["Myz"]],
         [m["Mxz"], m["Myz"], m["Mzz"]]]
    c = [[sum(a[k][i] * s[k][l] * a[l][j] for k in range(3) for l in range(3))
          for j in range(3)] for i in range(3)]
    return {"Mrr": c[0][0], "Mtt": c[1][1], "Mpp": c[2][2],
            "Mrt": c[0][1], "Mrp": c[0][2], "Mtp": c[1][2]}


def catalogue_fmax(path: Path) -> float | None:
    """Highest frequency below which the catalogue has every fundamental l.

    nms picks lmax from the fundamental branch only, so the catalogue is
    complete up to the lower of 0S_lmax and 0T_lmax.
    """
    if not path.exists():
        return None
    top = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            if int(row["n"]) != 0:
                continue
            key = row["type"]
            l = int(row["l"])
            if key not in top or l > top[key][0]:
                top[key] = (l, float(row["frequency_mHz"]) * 1e-3)
    return min(v[1] for v in top.values()) if top else None


def fail(msg: str) -> None:
    sys.exit(f"make_nms_inputs: {msg}")


def check_mesh(cfg: dict, cfg_path: Path) -> None:
    """Refuse a mesh mode summation does not describe: spheroid, relief, crust."""
    mesh = cfg.get("mesh", {}) or {}
    if mesh.get("ellipticity"):
        fail("mesh.ellipticity is true; nms is a spherical Earth")
    mfile = mesh.get("file")
    if not mfile:
        return
    plan = (cfg_path.parent / f"{mfile}.plan")
    if not plan.exists():
        print(f"make_nms_inputs: note: {plan} not found, mesh provenance not checked",
              file=sys.stderr)
        return
    rec = {}
    for line in plan.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].startswith("built_"):
            rec[parts[0]] = parts[1]
    if rec.get("built_ellipticity", "0") not in ("0", "false"):
        fail(f"{plan} says the mesh was built on the spheroid")
    if rec.get("built_topography", "-") != "-" or rec.get("built_crust1", "-") != "-":
        fail(f"{plan} says the mesh carries topography or CRUST1.0")
    if rec.get("built_model", "prem") != "prem":
        fail(f"{plan}: model {rec['built_model']}, the catalogue is PREM")


def write_decks(od: Path, args, dt_nms: float, nbt: int, band, channel: int,
                m_nm: dict, depth_s: float, lat_s: float, lon_s: float,
                stations: list) -> None:
    """nms.dat, sources.dat and receivers.dat in `od`."""
    f1, f2, f3, f4 = band
    od.mkdir(parents=True, exist_ok=True)
    (od / "nms.dat").write_text(
        "#time step\n"
        f"{dt_nms!r}\n"
        "#number of time steps\n"
        f"{nbt}\n"
        "#source t0:\n"
        f"{args.t0!r}\n"
        "#source amplitude\n"
        "1.0\n"
        "#source frequency band (f1,f2,f3,f4):\n"
        f"{f1!r}\n{f2!r}\n{f3!r}\n{f4!r}\n"
        "#index min, index max of overtones to be used (-1,-1 for all)\n"
        "-1 -1\n"
        "#geocentric correction? (done by make_nms_inputs.py with semsws's flattening)\n"
        "F\n"
        "#component rotation (F: Z, N, E like semsws frame: zne)\n"
        "F\n"
        "#S eigenfunction file prefix\n"
        f"{args.prefix_s}\n"
        "#T eigenfunction file prefix\n"
        f"{args.prefix_t}\n"
        "#  source force (T) or moment tensor (F)?\n"
        "F\n"
        "# output channel (1: displacement, 2: velocity 3: acceleration) "
        "(for a step function source in time)\n"
        f"{channel}\n"
        "#station response (yes=T, no=F).?. Yes implie to have response files ready\n"
        "F\n"
        "#tag homogenization: -1: none; 0: 0 order , 1: first order\n"
        "-1\n")

    # list-directed read: name, 6 moments, depth km, lat, lon, half duration, delay
    mline = " ".join(f"{m_nm[c]:.10e}" for c in ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"))
    (od / "sources.dat").write_text(
        "#number of events:\n1\n"
        "# stacking them (.true.) or not (.false.):\n.false.\n"
        "#n name      Mrr, Mtt, Mpp, Mrt, Mrp, Mtp [N m], dep [km], lat, lon, hdur, delay\n"
        f"01 SEMSRC01 {mline} {depth_s / 1000.0:.6f} {lat_s:.10f} {lon_s:.10f} 0.0 0.0\n")

    lines = [f"{s['nms']} {s['lat']:.10f} {s['lon']:.10f}" for s in stations]
    (od / "receivers.dat").write_text(
        "#number of receivers\n"
        f"{len(stations)}\n"
        "#name (4 characters), latitude (geocentric), longitude in degrees\n"
        + "\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path, help="semsws run YAML")
    ap.add_argument("-o", "--outdir", type=Path, required=True)
    ap.add_argument("--target-dt", type=float, default=1.0,
                    help="largest nms time step [s]; the step used is the "
                         "largest multiple of simulation.dt not above it")
    ap.add_argument("--t0", type=float, default=1000.0,
                    help="centre of nms's band-pass pulse [s] (default 1000)")
    ap.add_argument("--band", type=float, nargs=4, metavar=("F1", "F2", "F3", "F4"),
                    help="nms source band [Hz]; default 0.1 mHz, 0.5 mHz, "
                         "mesh.max_freq, 1.25 * mesh.max_freq")
    ap.add_argument("--prefix-s", default="fctS")
    ap.add_argument("--prefix-t", default="fctT")
    ap.add_argument("--no-conv", action="store_true",
                    help="do not write the convergence-check deck in conv/")
    ap.add_argument("--catalogue-csv", type=Path, default=CATALOGUE_CSV,
                    help="minosy table used to check the band is covered")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    check_mesh(cfg, args.config.resolve())

    sim = cfg["simulation"]
    dt_sem = float(sim["dt"])
    steps = int(sim["steps"])
    t0_sim = float(sim.get("t0", 0.0))
    if t0_sim > 0.0:
        fail("simulation.t0 > 0 starts the run after the source's origin")

    # ---- source -----------------------------------------------------------
    srcs = (cfg.get("sources") or {}).get("list") or []
    if len(srcs) != 1:
        fail(f"need exactly one source in sources.list, found {len(srcs)}")
    src = srcs[0]
    if src.get("type") != "moment_tensor":
        fail("the source must be a moment_tensor")
    if "latitude" not in src or "longitude" not in src:
        fail("the source must be given in latitude/longitude")
    lat_s = geocentric_lat(float(src["latitude"]), bool(src.get("geocentric_latitude")))
    lon_s = float(src["longitude"])
    depth_s = float(src.get("depth", 0.0))
    mt = src["moment_tensor"]
    if "Mrr" in mt:
        m = {k: float(mt.get(k, 0.0)) for k in ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp")}
    else:
        m = cartesian_to_rtp({k: float(mt.get(k, 0.0)) for k in
                              ("Mxx", "Myy", "Mzz", "Mxy", "Mxz", "Myz")},
                             math.radians(90.0 - lat_s), math.radians(lon_s))
    wv = src.get("wavelet") or {}
    wtype = wv.get("type", "ricker")
    if wtype not in ("ricker", "gaussian"):
        fail(f"wavelet.type {wtype}: only ricker and gaussian are reproduced")
    amp = float(wv.get("amplitude", 1.0))
    m_nm = {k: v * amp for k, v in m.items()}

    # ---- receivers --------------------------------------------------------
    rcv = cfg.get("receivers") or {}
    out = rcv.get("output") or {}
    if out.get("frame", "cartesian") != "zne":
        fail("receivers.output.frame must be zne (nms writes Z, N, E)")
    rtypes = rcv.get("type") or ["DISP"]
    if isinstance(rtypes, str):
        rtypes = [rtypes]
    kinds = [t for t in rtypes if t in ("DISP", "VEL")]
    if not kinds:
        fail(f"receivers.type {rtypes}: need DISP or VEL")
    kind = "DISP" if "DISP" in kinds else "VEL"
    channel = {"DISP": 2, "VEL": 3}[kind]   # Dirac moment: 2 = disp, 3 = vel

    stations = []
    for i, r in enumerate(rcv.get("list") or []):
        if "latitude" not in r or "longitude" not in r:
            fail(f"receiver {r.get('name')} has no latitude/longitude")
        if abs(float(r.get("depth", 0.0))) > 1.0:
            fail(f"receiver {r['name']} is buried; nms puts every station at "
                 "the surface")
        name = str(r["name"])
        alias = name if (len(name) == 4 and name.isalnum()) else f"R{i:03d}"
        stations.append({"sem": name, "nms": alias,
                         "lat": geocentric_lat(float(r["latitude"]),
                                               bool(r.get("geocentric_latitude"))),
                         "lon": float(r["longitude"])})
    if not stations:
        fail("no receivers in receivers.list")
    if len({s["nms"] for s in stations}) != len(stations):
        fail("station names collide after shortening to 4 characters")

    # ---- time axis --------------------------------------------------------
    k = max(1, int(math.floor(args.target_dt / dt_sem + 1e-9)))
    dt_nms = k * dt_sem
    first = int(round(-t0_sim / dt_sem))          # solver sample at t = 0
    n_from_zero = steps - first
    nbt = (n_from_zero - 1) // k + 1

    # ---- band -------------------------------------------------------------
    if args.band:
        f1, f2, f3, f4 = args.band
    else:
        fmax = float((cfg.get("mesh") or {}).get("max_freq", 0.0))
        if fmax <= 0.0:
            fail("no mesh.max_freq to set the band from; pass --band")
        f1, f2, f3, f4 = 1.0e-4, 5.0e-4, fmax, 1.25 * fmax
    if not (0.0 <= f1 <= f2 < f3 <= f4):
        fail(f"band must satisfy f1 <= f2 < f3 <= f4, got {f1} {f2} {f3} {f4}")
    if f4 >= 0.5 / dt_nms:
        fail(f"f4 = {f4} Hz is above the Nyquist of dt = {dt_nms} s")
    cat = catalogue_fmax(args.catalogue_csv)
    if cat is not None and NMS_FMAX_FACTOR * f4 > cat:
        fail(f"nms would sum modes to {NMS_FMAX_FACTOR * f4 * 1e3:.2f} mHz but "
             f"the catalogue is complete only to {cat * 1e3:.2f} mHz (l max); "
             "lower f4 or extend the catalogue")
    if args.t0 >= nbt * dt_nms:
        fail("t0 is longer than the record")

    # A second nms run that differs from the first only in where it truncates
    # the mode sum (f4, hence 1.15 f4), as far up as the catalogue allows.
    # compare.py cross-filters the two (each with the other's wavelet) and
    # leaves out the traces where they disagree: there the reference itself
    # is not converged.  It happens near the source, where the modes above
    # 1.15 f4 still carry a near-field (static-like) part that a truncated sum
    # leaves as a pulse at the origin time -- see docs/gr/NORMAL_MODES.md.
    f4c = None
    if cat is not None and not args.no_conv:
        f4c = min(0.995 * cat / NMS_FMAX_FACTOR, 0.45 / dt_nms)
        if f4c < f4 + 0.1 * (f4 - f3) or f4c <= f4 + 1e-4:
            print("make_nms_inputs: note: the catalogue leaves no room above f4 "
                  "for a convergence run; none written", file=sys.stderr)
            f4c = None

    od = args.outdir
    od.mkdir(parents=True, exist_ok=True)
    write_decks(od, args, dt_nms, nbt, (f1, f2, f3, f4), channel, m_nm,
                depth_s, lat_s, lon_s, stations)
    if f4c is not None:
        write_decks(od / "conv", args, dt_nms, nbt, (f1, f2, f3, f4c), channel,
                    m_nm, depth_s, lat_s, lon_s, stations)

    meta = {
        "config": str(args.config.resolve()),
        "sem_dt": dt_sem, "sem_steps": steps, "sem_t0": t0_sim,
        "decimation": k, "nms_dt": dt_nms, "nms_nbt": nbt, "nms_t0": args.t0,
        "band_hz": [f1, f2, f3, f4], "channel": channel, "receiver_type": kind,
        "conv_f4_hz": f4c,
        "wavelet": {"type": wtype, "frequency": float(wv.get("frequency", 0.0)),
                    "delay": float(wv.get("delay", 0.0)), "amplitude": amp},
        "moment_tensor_rtp": m, "moment_tensor_nms_Nm": m_nm,
        "source": {"lat_geocentric": lat_s, "lon": lon_s, "depth_m": depth_s},
        "stations": stations,
    }
    (od / "nms_inputs.json").write_text(json.dumps(meta, indent=2) + "\n")
    if f4c is not None:
        (od / "conv" / "nms_inputs.json").write_text(
            json.dumps(dict(meta, band_hz=[f1, f2, f3, f4c], conv_f4_hz=None),
                       indent=2) + "\n")
    print(f"wrote {od}/nms.dat, sources.dat, receivers.dat ({len(stations)} stations, "
          f"dt {dt_nms:g} s = {k} x {dt_sem:g} s, {nbt} samples, "
          f"band {f1*1e3:g}/{f2*1e3:g}/{f3*1e3:g}/{f4*1e3:g} mHz, channel {channel})"
          + (f"; convergence run in conv/ with f4 = {f4c*1e3:.3g} mHz" if f4c else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
