# SPDX-License-Identifier: GPL-3.0-or-later
"""The gradient of a misfit of DAS data, and Gauss-Newton along it.

A DAS channel records sum_m w_m . u(x_m) over its gauge (srcrecv/DasFibre.hpp),
and its adjoint source is the transpose: point forces w_m at the gauge points,
on every rank that holds some of the gauge (GaugeForceSource).
adjoint_transpose_mpi_test holds that identity; this is what it is for.

The observed bundle is what a forward run with `receivers.das` writes: the
channels with their gauges, and the source. An inversion reads the channels
from it (its own `receivers.das` is not read), so the misfit is measured with
the operator the data were recorded with.

1. The kernel is the derivative of the misfit: <K_p, p> against the central
   difference of J along p -> p (1 +- e), p constant, against data of another
   medium. In an isotropic solid in 2D and 3D, an anisotropic one, one with
   Q (the derivative at fixed Q) and a coupled model with the fibre on the
   seafloor; strain and strain rate; in 2D with the other trace misfits; and
   cc_pair, the correlation of channel pairs, in 2D and 3D, solid and coupled,
   and its normalised form (inversion.cc_pair_normalize) in 2D.
2. gn_hvp with the data the synthetics of m (zero residual): J v is the
   derivative of the DAS synthetics (the Taylor residual falls as h^2), and
   <v, H v> = 2 J of the Born traces.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import box_run, sim_timeout  # noqa: E402
from sem_tools import tool_path as _tool  # noqa: E402

FREQ, DELAY = 10.0, 0.1
VP, VS, RHO = 3000.0, 1732.0, 2500.0
# The data's medium, for the kernel checks: a residual that is not small.
TRUE = {"vp": 1.02, "vs": 1.03, "c33": 1.04, "c55": 1.06}
EPS = {"double": 0.005, "single": 0.03}
# Measured at 1e-5 or better in double, every case.
RTOL = {"double": 1e-4, "single": 5e-3}


@dataclass(frozen=True)
class Case:
    name: str
    dim: int
    medium: str            # elastic, aniso, q, coupled
    param: str             # the parameter perturbed
    quantity: str = "strain_rate"
    misfit: str = "l2_waveform"
    nt: int = 600
    dt: float = 4.0e-4
    extra: dict = field(default_factory=dict)
    eps: dict = field(default_factory=lambda: EPS)
    #: The interrogator's response on the fibre (pulse_length, spatial_average).
    response: dict = field(default_factory=dict)


# Before the backward sweep injected the record's last samples
# (test_adjoint_record_end.py), a rate channel read O(dt^2) off -- elastic_2d
# 8.1e-3 at dt 4e-4; the coupled box, whose residual is largest at the end of
# its short record, 13.9%, 3.8% and 0.99% at 4e-4, 2e-4 and 1e-4 -- and the
# rate cases ran at finer steps to stay inside 5e-3 and 1.5e-2.
CASES = [
    Case("elastic_2d", 2, "elastic", "vs", "strain"),
    Case("elastic_2d", 2, "elastic", "vp", "strain"),
    Case("elastic_2d", 2, "elastic", "vs"),
    Case("elastic_2d", 2, "elastic", "vs", misfit="normalized_correlation"),
    # At dt 4e-4 vanrossum reads 0.9-1.9e-4 off, and its difference itself
    # moves by that much between steps of 0.25 and 1 per cent; at 2e-4 8e-6.
    # A 3 per cent step is past where the fourth-order difference holds for
    # it (single: 6.6e-2 off, at 1 per cent 2.9e-5, the kernel the double
    # one to six digits).
    Case("elastic_2d", 2, "elastic", "vs", misfit="vanrossum",
         extra={"vanrossum_tau": 0.02}, nt=1200, dt=2.0e-4,
         eps={"double": 0.005, "single": 0.01}),
    Case("elastic_2d", 2, "elastic", "vs", "strain", misfit="cc_pair"),
    Case("elastic_2d", 2, "elastic", "vs", misfit="cc_pair"),
    # Each pair's correlations divided by their own norms, against the data's
    # own correlations (_add_pairs).
    Case("elastic_2d", 2, "elastic", "vs", "strain", misfit="cc_pair", extra={"cc_pair_normalize": True}),
    Case("elastic_2d", 2, "elastic", "vs", misfit="cc_pair", extra={"cc_pair_normalize": True}),
    # A pulse and a moving average on the gauge: still one linear operator,
    # recorded and transposed alike.
    Case("elastic_2d", 2, "elastic", "vs",
         response={"pulse_length": 50.0, "spatial_average": 3}),
    Case("elastic_2d", 2, "elastic", "vs", misfit="cc_pair",
         response={"pulse_length": 50.0, "spatial_average": 3}),
    Case("elastic_3d", 3, "elastic", "vs", nt=800, dt=2.5e-4,
         response={"pulse_length": 50.0, "spatial_average": 3}),
    Case("coupled_2d", 2, "coupled", "vs",
         response={"pulse_length": 40.0, "spatial_average": 3}),
    Case("coupled_3d", 3, "coupled", "vs",
         response={"pulse_length": 40.0, "spatial_average": 3}),
    Case("elastic_3d", 3, "elastic", "vs", "strain", nt=400, dt=5.0e-4),
    Case("elastic_3d", 3, "elastic", "vs", nt=800, dt=2.5e-4),
    Case("elastic_3d", 3, "elastic", "vs", "strain", misfit="cc_pair", nt=400, dt=5.0e-4),
    Case("elastic_3d", 3, "elastic", "vs", misfit="cc_pair", nt=800, dt=2.5e-4),
    Case("aniso_2d", 2, "aniso", "c55"),
    Case("q_2d", 2, "q", "vs"),
    Case("coupled_2d", 2, "coupled", "vs", "strain"),
    Case("coupled_2d", 2, "coupled", "vs"),
    Case("coupled_2d", 2, "coupled", "vs", "strain", misfit="cc_pair"),
    Case("coupled_2d", 2, "coupled", "vs", misfit="cc_pair"),
    Case("coupled_2d", 2, "coupled", "vs", misfit="cc_pair", extra={"cc_pair_normalize": True}),
    Case("coupled_3d", 3, "coupled", "vs", "strain"),
    Case("coupled_3d", 3, "coupled", "vs"),
]


def _normalized(c: Case) -> bool:
    return bool(c.extra.get("cc_pair_normalize"))


def _id(c: Case) -> str:
    return (f"{c.name}-{c.param}-{c.quantity}-{c.misfit}"
            + ("-normalized" if _normalized(c) else "") + ("-response" if c.response else ""))


# --- the run -----------------------------------------------------------------

def _material(case: Case, scale: dict) -> dict:
    vp, vs, rho = VP * scale.get("vp", 1.0), VS * scale.get("vs", 1.0), RHO
    if case.medium == "aniso":
        # A tilted medium: every Voigt modulus of the plane non-zero.
        c = {"c11": 2.5e10, "c13": 7.5e9, "c15": 1.0e9, "c33": 2.25e10,
             "c35": 5.0e8, "c55": 7.5e9}
        return {"type": "anisotropic_elastic", "format": "constant", "rho": rho,
                **{k: v * scale.get(k, 1.0) for k, v in c.items()}}
    solid = {"type": "isotropic_elastic", "format": "constant", "vp": vp, "vs": vs,
             "rho": rho}
    if case.medium == "q":
        solid["attenuation"] = {"enabled": True, "f0": FREQ, "n_units": 3,
                                "qkappa": 60.0, "qmu": 30.0}
    if case.medium == "coupled":
        return {"type": "coupled",
                "fluid": {"attribute": 1, "type": "isotropic_acoustic",
                          "format": "constant", "vp": 1500.0, "rho": 1000.0},
                "solid": {"attribute": 2, **solid}}
    return solid


def _fibre(case: Case) -> dict:
    if case.medium == "coupled":
        # On the seafloor, an ocean-bottom cable.
        path = ([[500.0, 0.0], [1500.0, 0.0]] if case.dim == 2 else
                [[500.0, 1000.0, 0.0], [1500.0, 1000.0, 0.0]])
        return {"relative_to": "seafloor",
                "das": [{"name": "F", "path": path,
                         "channel_spacing": 125.0, "gauge_length": 40.0,
                         "quantity": case.quantity, **case.response}]}
    path = ([[350.0, 850.0], [800.0, 720.0], [1250.0, 820.0]] if case.dim == 2 else
            [[350.0, 400.0, 750.0], [600.0, 800.0, 700.0], [850.0, 700.0, 650.0]])
    return {"das": [{"name": "F", "path": path, "channel_spacing": 110.0,
                     "gauge_length": 50.0, "quantity": case.quantity, **case.response}]}


def _mesh(case: Case, work: Path, exe) -> dict:
    if case.medium != "coupled":
        size = [1600.0, 1000.0] if case.dim == 2 else [1200.0, 1200.0, 900.0]
        elems = [16, 10] if case.dim == 2 else [8, 8, 6]
        return {"type": "internal", "origin": [0.0] * case.dim, "size": size,
                "elements": elems, "max_freq": 2.0 * FREQ, "ppw": 4.0}
    mesh_file = work / "box.mesh"
    if not mesh_file.exists():
        # Water over crust, 100 m elements, as wide in y as in x in 3D.
        box = {"box": {"dimension": case.dim, "origin": [0.0] * (case.dim - 1) + [-1400.0],
                       "size": [2000.0] * (case.dim - 1),
                       "elements": [20] * (case.dim - 1), "geometry_order": 1, "bands": [
                           {"name": "water", "thickness": 400.0, "elements": 4,
                            "attribute": 1, "fluid": True},
                           {"name": "crust", "thickness": 1000.0, "elements": 10,
                            "attribute": 2}]}}
        (work / "box.yaml").write_text(yaml.safe_dump(box_run(box, mesh_file)))
        _launch([str(_tool(exe, "box_mesh")), "--config", str(work / "box.yaml")])
    return {"type": "external", "file": str(mesh_file), "max_freq": 2.0 * FREQ,
            "ppw": 4.0}


def _source(case: Case) -> dict:
    loc = {2: [1000.0, -900.0] if case.medium == "coupled" else [800.0, 450.0],
           3: [1000.0, 1000.0, -900.0] if case.medium == "coupled" else
              [600.0, 600.0, 350.0]}[case.dim]
    return {"type": "force", "location": loc,
            "direction": [0.0, -1.0] if case.dim == 2 else [0.0, 0.0, -1.0],
            "wavelet": {"type": "ricker", "frequency": FREQ, "delay": DELAY,
                        "amplitude": 1.0e9}}


def _config(path: Path, case: Case, work: Path, exe, *, mode: str, scale: dict,
            inversion: dict | None = None,
            bundle: Path | None = None, kdir: Path | None = None, born=None,
            device: str = "cpu") -> Path:
    sides = ["left", "right", "bottom"] if case.dim == 2 else \
        ["left", "right", "front", "back", "bottom"]
    cfg = {
        "name": f"das fd {case.name}",
        "simulation": {"dimension": case.dim, "order": 4, "dt": case.dt,
                       "steps": case.nt, "directory": str(path.parent / "out"),
                       "log_interval": 100000, "mode": mode},
        "mesh": _mesh(case, work, exe),
        "material": _material(case, scale),
        "boundary": {} if case.medium == "coupled" else {
            "absorbing": {"sides": sides, "thickness": 250.0, "alpha": 9},
            "dirichlet": []},
        "device": {"type": device},
    }
    if mode == "forward":
        cfg["sources"] = {"list": [_source(case)]}
        cfg["receivers"] = {"output": {"formats": ["hdf5"], "filename": "seis"},
                            **_fibre(case)}
    else:
        # The observation file sets the window.
        cfg["simulation"].pop("steps")
        cfg["sources"] = {"file": str(bundle), "shot_id": 0}
        # The end taper, the default, for the data's sake: the kernel is exact
        # without it as well (test_adjoint_record_end.py). cc_pair's is applied
        # to its adjoint source and not to J, so it is off there.
        taper = ({"enabled": False} if case.misfit == "cc_pair" else
                 {"enabled": True, "fraction": 0.05})
        cfg["inversion"] = {"misfit_type": case.misfit, "kernel_directory": str(kdir),
                            "checkpoints": {"n_checkpoints": 40},
                            "adjoint_taper": taper, **case.extra, **(inversion or {})}
    if born:
        cfg["born"] = born
        # The Born traces, J v, written beside the product.
        cfg["inversion"]["gn_hvp_diagnostics"] = True
    (path.parent / "out").mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(argv, cwd=None) -> str:
    p = subprocess.run(argv, capture_output=True, text=True, timeout=sim_timeout(1800),
                       cwd=cwd)
    assert p.returncode == 0, f"{argv[0]} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    return p.stdout


@pytest.fixture
def runner(executable, mpi_cmd, np_procs):
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args):
        exe = executable if tool == "semsws" else _tool(executable, tool)
        return _launch([*launch, str(np_procs), str(exe), *map(str, args)])
    return run


def _forward(run, case: Case, work: Path, exe, scale: dict, tag: str, device: str) -> Path:
    """What a forward run of `scale` writes: an observation file of its DAS
    channels, gauges and source."""
    from semsws_driver.io.observation import read_records
    cfg = _config(work / tag / "run.yaml", case, work, exe, mode="forward", scale=scale,
                  device=device)
    run("semsws", "--config", cfg)
    files = sorted((work / tag / "out").rglob("seis*solid*.h5")) or \
        sorted((work / tag / "out").rglob("seis*.h5"))
    assert files, f"no seismograms in {work / tag / 'out'}"
    rec = read_records(files[0])
    assert rec.kinds and set(rec.kinds) == {"das"}, rec.kinds
    return files[0]


def _add_pairs(bundle: Path, case: Case) -> Path:
    """The file with a cc group: three of its channels, correlated in pairs,
    against an observed correlation of zero -- the residual is then the whole
    modelled one. A normalised misfit is refused a correlation with no shape,
    so it reads the channels' own correlations instead, the data's, times an
    amplitude it does not see."""
    path = bundle.with_name("cc_" + bundle.name)
    path.write_bytes(bundle.read_bytes())
    key = {"strain": "DAS_STRAIN", "strain_rate": "DAS_RATE"}[case.quantity]
    pairs = [(0, 1), (1, 2), (0, 2)]          # rows of the receivers table
    text = h5py.string_dtype(encoding="utf-8")
    obs = np.zeros((len(pairs), 2 * case.nt - 1))
    if _normalized(case):
        from semsws_driver.io.observation import read_records
        # By (fibre, channel): every channel of a fibre has its name.
        trace = {(n, int(c)): np.asarray(v, dtype=np.float64).ravel()
                 for (n, c, k), v in read_records(bundle).data.items() if k == key}
    with h5py.File(path, "r+") as f:
        names = [n.decode() for n in f["receivers/name"][...]]
        chan = f["receivers/channel"][...]
        if _normalized(case):
            # C_AB[k] = dt sum_n u_A[n] u_B[n + k], k = -(nt-1) .. nt-1.
            u = [trace[(names[r], int(chan[r]))] for r in range(len(names))]
            obs = np.stack([7.0 * case.dt * np.correlate(u[b], u[a], "full")
                             for a, b in pairs])
        cc = f["shots/0"].create_group("cc")
        for side, col in (("a", 0), ("b", 1)):
            rows = np.array([p[col] for p in pairs], np.int64)
            cc.create_dataset(f"{side}_name", data=np.array([names[r] for r in rows], dtype=object),
                              dtype=text)
            cc.create_dataset(f"{side}_key", data=np.array([key] * 3, dtype=object), dtype=text)
            cc.create_dataset(f"{side}_sub", data=np.array([str(chan[r]) for r in rows],
                                                           dtype=object), dtype=text)
            cc.create_dataset(f"{side}_row", data=rows)
            cc.create_dataset(f"{side}_comp", data=np.zeros(3, np.int64))
        cc.attrs["first_lag"] = -(case.nt - 1) * case.dt
        cc.create_dataset("CC", data=obs.astype(np.float32))
    return path


def _misfit(kdir: Path) -> float:
    return float((kdir / "misfit_shot0000.txt").read_text().split()[0])


def _dot(run, cfg: Path, a: Path, b: Path) -> float:
    o = run("field_dot", "--config", cfg, "--a", a, "--b", b, "--output",
            cfg.parent / "dot.txt")
    return float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))


def _das_traces(path: Path) -> np.ndarray:
    from semsws_driver.io.observation import read_records
    rec = read_records(path)
    return np.stack([np.asarray(v, dtype=np.float64) for (n, c, k), v in
                     sorted(rec.data.items(), key=lambda e: (e[0][0], e[0][1]))
                     if k in ("DAS_STRAIN", "DAS_RATE")])


# --- 1. the kernel is the derivative of the misfit ----------------------------

@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_das_kernel_matches_the_difference(tmp_path, executable, runner, device_type,
                                           solver_precision, fd_rtol_floor, case):
    run = runner
    bundle = _forward(run, case, tmp_path, executable, TRUE, "data", device_type)
    if case.misfit == "cc_pair":
        bundle = _add_pairs(bundle, case)
    e = case.eps[solver_precision]
    inversion = None
    if case.misfit == "cc_pair":
        # A correlation of strains is the square of 1e-6 or less, and in single
        # precision its adjoint and kernel went subnormal: the coupled strain
        # kernel read 0 and the elastic one 20 times the difference. J scaled
        # to the order of 1 (inversion.misfit_scale) keeps them in range.
        kdir = tmp_path / "scale" / "k"
        kdir.mkdir(parents=True)
        run("semsws", "--config", _config(kdir.parent / "run.yaml", case, tmp_path,
                                          executable, mode="misfit_only", scale={},
                                          bundle=bundle, kdir=kdir, device=device_type))
        inversion = {"misfit_scale": 10.0 ** -round(np.log10(_misfit(kdir)))}
    J, cfgs = {}, {}
    for s in (0.0, 1.0, -1.0, 0.5, -0.5):
        kdir = tmp_path / f"s{s:g}" / "k"
        kdir.mkdir(parents=True)
        cfgs[s] = _config(kdir.parent / "run.yaml", case, tmp_path, executable,
                          mode="inversion" if s == 0.0 else "misfit_only",
                          scale={case.param: 1.0 + s * e}, bundle=bundle, kdir=kdir,
                          device=device_type, inversion=inversion)
        run("semsws", "--config", cfgs[s])
        J[s] = _misfit(kdir)
    # Fourth order: a uniform change of a velocity shifts every arrival, and at
    # the half per cent the second-order difference keeps about 1e-2 of
    # truncation, which this takes out.
    d1, d2 = (J[1.0] - J[-1.0]) / (2.0 * e), (J[0.5] - J[-0.5]) / e
    fd = (4.0 * d2 - d1) / 3.0
    run("semsws_export_model", "--config", cfgs[0.0], "--output-dir", tmp_path / "m")
    dot = _dot(run, cfgs[0.0], tmp_path / "s0" / "k" / f"kernel_{case.param}_src000.bp",
               tmp_path / "m" / f"{case.param}.bp")
    print(f"\n{_id(case)}: J {J[0.0]:.6e}  FD2 {d2:+.6e}  FD4 {fd:+.6e}  <K,p> {dot:+.6e}"
          f"  off by {dot / fd - 1:+.2e}")
    assert J[0.0] > 0.0 and fd != 0.0
    assert abs(dot / fd - 1.0) < RTOL[solver_precision] + fd_rtol_floor


# --- 2. Gauss-Newton along DAS data ----------------------------------------

GN_CASES = [Case("elastic_2d", 2, "elastic", "vs", "strain"),
            Case("elastic_2d", 2, "elastic", "vs"),
            Case("coupled_2d", 2, "coupled", "vs", "strain"),
            Case("elastic_2d", 2, "elastic", "vs",
                 response={"pulse_length": 50.0, "spatial_average": 3})]
PERT = {"double": 0.02, "single": 0.1}


@pytest.mark.parametrize("case", GN_CASES, ids=[_id(c) for c in GN_CASES])
def test_das_gn_hvp(tmp_path, executable, runner, device_type, solver_precision, case):
    run = runner
    pert = PERT[solver_precision]
    # Zero residual: the data are the synthetics of m.
    bundle = _forward(run, case, tmp_path, executable, {}, "data", device_type)
    syn = {}
    for h in (0.0, 0.5, 0.25):
        kdir = tmp_path / f"h{h}" / "k"
        kdir.mkdir(parents=True)
        cfg = _config(tmp_path / f"h{h}" / "run.yaml", case, tmp_path, executable,
                      mode="misfit_only", scale={case.param: 1.0 + h * pert},
                      bundle=bundle, kdir=kdir, device=device_type)
        run("semsws", "--config", cfg)
        syn[h] = _das_traces(next(kdir.glob("synthetic*.h5")))
    # v = pert * p, on the GLL points the kernels are on: the born field.
    run("semsws_export_model", "--config", tmp_path / "h0.0" / "run.yaml", "--output-dir",
        tmp_path / "m")
    v = tmp_path / "v.bp"
    run("scale_field", "--input", tmp_path / "m" / f"{case.param}.bp", "--output", v,
        "--scale", pert)
    kdir = tmp_path / "hvp" / "k"
    kdir.mkdir(parents=True)
    cfg = _config(tmp_path / "hvp" / "run.yaml", case, tmp_path, executable, mode="gn_hvp",
                  scale={}, bundle=bundle, kdir=kdir, born={f"d{case.param}": str(v)},
                  device=device_type)
    run("semsws", "--config", cfg)
    jv = _das_traces(next(kdir.glob("born*.h5")))
    err = {h: np.linalg.norm(syn[h] - syn[0.0] - h * jv) for h in (0.5, 0.25)}
    print(f"\n{_id(case)} Jv: |Jv| {np.linalg.norm(jv):.3e}  h=0.5 {err[0.5]:.3e}  "
          f"h=0.25 {err[0.25]:.3e}  ratio {err[0.5] / err[0.25]:.2f}")
    assert np.linalg.norm(jv) > 0.0
    # Second order reads 4, a wrong J v 2 (test_gn_hvp_media.py).
    assert err[0.5] / err[0.25] > (3.0 if solver_precision == "single" else 3.3), err

    vhv = _dot(run, cfg, kdir / f"kernel_{case.param}_src000.bp", v)
    two_j = 2.0 * _misfit(kdir)
    print(f"{_id(case)}: <v,Hv> {vhv:.6e}  2J {two_j:.6e}")
    assert two_j > 0.0
    assert vhv == pytest.approx(two_j, rel=RTOL[solver_precision]), (vhv, two_j)
