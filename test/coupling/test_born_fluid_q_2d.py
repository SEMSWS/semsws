# SPDX-License-Identifier: GPL-3.0-or-later
"""The coupled Born run in an attenuating fluid, 1/Q perturbation included.

`simulation.mode: born` gives each side of a coupled medium its own share of
the perturbation fields, which sit on the parent mesh. The fluid's share of
`dqinv_kappa` was dropped: the fluid took dvp and drho alone, so J v of a 1/Q
perturbation in the water was identically zero there, with no word, and with a
lossless solid beside it the run refused the field outright, the solid having
no attenuation to perturb.

The Taylor test of test_born_linearisation_2d: with s(m + h v) from forward
runs, e(h) = || s(m + h v) - s(m) - h J v || falls as h^2. A perturbation that
is not carried leaves e(h) = || h J v || itself, and the ratio two. Both sides
are recorded, PS in the water and VEL in the rock.

* `fluid_q`: the water attenuates and the rock does not. dqinv_kappa is the
  water's alone.
* `both_q`: both attenuate. dqinv_kappa is in both.
* `solid_q`: the water is lossless. dqinv_kappa is the rock's alone, and what
  the field holds under water is not read.
* moduli and dqinv_mu in the attenuating media, which were carried before.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "consistency"))
from sem_tools import station_traces  # noqa: E402
import yaml

from mesher_probe import fluid_over_solid
from test_gn_hvp_2d import (DELAY, DT, FREQ, LX, LZ, RHO_FLUID, RHO_SOLID, VP_FLUID,
                            VP_SOLID, VS_SOLID, _Runner)

NT = 1200
QF, QK, QM = 40.0, 60.0, 30.0
# The steps are relative to the medium's own value, parameter by parameter: a
# 1/Q moves the synthetics some hundred times less than a velocity does.
PERT = {"vp": 0.02, "vs": 0.02, "rho": 0.02, "qinv_kappa": 0.4, "qinv_mu": 0.4}
STEPS = (1.0, 0.5, 0.25)
# In single the residual at the last step is the traces' own rounding where a 1/Q
# alone is perturbed (it moves them by 0.2 to 5 per cent): ratios 1.6 to 5.9, with
# J v 1e-5 from double's. So single fits s(m + h v) - s(m) = h a + h^2 b + h^3 c over
# four steps and compares a with J v. The widest are for the 1/Q; with the moduli
# the fourth order costs 5 per cent there. Worst on a local single build, one to
# eight ranks: 2.6e-3. A perturbation that is dropped leaves a itself.
SINGLE_STEPS = (1.0, 0.75, 0.5, 0.25)
SINGLE_Q_STEPS = (4.0, 3.0, 2.0, 1.0)
SINGLE_RTOL = 2e-2
SOURCES = {
    "solid": ("force", (600.0, 600.0)),
    "fluid": ("pressure", (560.0, 250.0)),
}
STATIONS = [("R1", (300.0, 700.0)), ("R2", (900.0, 520.0)),   # in the rock
            ("R3", (250.0, 200.0)), ("R4", (850.0, 310.0))]   # in the water


def _config(*, mode: str, fluid_q: bool, solid_q: bool, source: str,
            scale: dict | None = None, born: dict | None = None,
            fluid: dict | None = None, solid: dict | None = None) -> dict:
    """The medium, with each parameter in `scale` multiplied (1/Q, not Q);
    `fluid` and `solid` replace a side's own entries."""
    s = {p: 1.0 for p in PERT} | (scale or {})
    att = {"enabled": True, "f0": FREQ, "n_units": 3}
    kind, where = SOURCES[source]
    src = {"type": kind, "location": list(where),
           "wavelet": {"type": "ricker", "frequency": FREQ, "delay": DELAY,
                       "amplitude": 1.0e9}}
    if kind == "force":
        src["direction"] = [0.0, -1.0]
    f = {"attribute": 1, "type": "isotropic_acoustic", "format": "constant",
         "vp": VP_FLUID * s["vp"], "rho": RHO_FLUID * s["rho"]}
    r = {"attribute": 2, "type": "isotropic_elastic", "format": "constant",
         "vp": VP_SOLID * s["vp"], "vs": VS_SOLID * s["vs"], "rho": RHO_SOLID * s["rho"]}
    if fluid_q:
        f["attenuation"] = dict(att, qkappa=QF / s["qinv_kappa"])
    if solid_q:
        r["attenuation"] = dict(att, qkappa=QK / s["qinv_kappa"], qmu=QM / s["qinv_mu"])
    cfg = {
        "name": "born fluid q 2D",
        "simulation": {"dimension": 2, "order": 4, "dt": DT, "steps": NT,
                       "cfl_factor": 0.3, "directory": "./out",
                       "log_interval": 100000, "mode": mode},
        "mesh": {"type": "external", "file": "probe.msh", "max_freq": FREQ * 2.0,
                 "ppw": 5.0},
        "material": {"type": "coupled", "fluid": f | (fluid or {}),
                     "solid": r | (solid or {})},
        "boundary": {"absorbing": {"sides": [], "thickness": 0.0, "alpha": 0.0},
                     "dirichlet": ["outer"]},
        "sources": {"list": [src]},
        "receivers": {"output": {"formats": ["hdf5"], "filename": "rcv"},
                      "type": ["VEL", "PS"],
                      "list": [{"name": n, "location": list(xy)} for n, xy in STATIONS]},
        "device": {"type": "cpu"},
    }
    if born:
        cfg["born"] = {f"d{p}": str(path) for p, path in born.items()}
    return cfg


def _traces(outdir: Path, stem: str) -> np.ndarray:
    """Every channel recorded, the two sides one after the other, each scaled
    to its own size by the caller."""
    (path,) = sorted(outdir.glob(f"{stem}*.h5"))
    traces = station_traces(path, ["VEL", "PS"])
    return np.concatenate([traces[(n, c)].ravel() for n in sorted({n for n, _ in traces})
                           for c in ("VEL", "PS") if (n, c) in traces])


class _Work:
    def __init__(self, build_dir, find_binary, mpi_cmd, np_procs, work: Path):
        self.run = _Runner(build_dir, find_binary, mpi_cmd, np_procs, work)
        self.work = work
        self.mesh = fluid_over_solid(build_dir, work, "born_fluid_q", lx=LX, ly=None,
                                     lz=LZ, nx=12, ny=None, nz_half=4)
        self.fields = self._perturbations()

    def case(self, name: str, **kw) -> Path:
        d = self.work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(self.mesh)
        (d / "run.yaml").write_text(yaml.safe_dump(_config(**kw), sort_keys=False))
        return d

    def solve(self, name: str, **kw) -> Path:
        d = self.case(name, **kw)
        self.run("semsws", "--config", d / "run.yaml", cwd=d)
        return d / "out"

    def _perturbations(self) -> dict[str, Path]:
        """PERT times the medium's own value of each parameter, as fields on the
        parent mesh: exported, as the velocities of a lossless medium that has
        them. A 1/Q of a side that does not attenuate is still in the field."""
        lossless = dict(mode="forward", fluid_q=False, solid_q=False, source="solid")
        out = {}
        for tag, over, which in (
            ("moduli", {}, {"vp": "vp", "vs": "vs", "rho": "rho"}),
            ("qk", dict(fluid={"vp": 1.0 / QF}, solid={"vp": 1.0 / QK, "vs": 1e-3}),
             {"qinv_kappa": "vp"}),
            ("qm", dict(solid={"vp": 1.0, "vs": 1.0 / QM}), {"qinv_mu": "vs"}),
        ):
            d = self.case(f"export_{tag}", **lossless, **over)
            self.run("semsws_export_model", "-config", d / "run.yaml", "-out", d / "m", cwd=d)
            for p, f in which.items():
                out[p] = d / f"d{p}.bp"
                self.run("scale_field", "--input", d / "m" / f"{f}.bp", "--output", out[p],
                         "--scale", PERT[p], cwd=d)
        return out


@pytest.fixture(scope="module")
def w(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    return _Work(build_dir, find_binary, mpi_cmd, int(request.config.getoption("--np")),
                 tmp_path_factory.mktemp("born_fluid_q"))


MEDIA = {"fluid_q": (True, False), "both_q": (True, True), "solid_q": (False, True)}
CASES = [
    ("fluid_q", "solid", ("qinv_kappa",)),
    ("fluid_q", "fluid", ("qinv_kappa",)),
    ("both_q", "solid", ("qinv_kappa",)),
    ("both_q", "fluid", ("vp", "vs", "rho", "qinv_kappa", "qinv_mu")),
    ("solid_q", "solid", ("qinv_kappa",)),
    # carried before: the controls
    ("fluid_q", "fluid", ("vp", "rho")),
    ("both_q", "solid", ("qinv_mu",)),
]


@pytest.mark.parametrize("medium,source,params", CASES,
                         ids=[f"{m}-{s}_source-{'+'.join(p)}" for m, s, p in CASES])
def test_born_is_the_derivative_of_the_forward_run(w, medium, source, params,
                                                   solver_precision) -> None:
    fluid_q, solid_q = MEDIA[medium]
    q_only = all(p.startswith("qinv") for p in params)
    single = solver_precision == "single"
    steps = (SINGLE_Q_STEPS if q_only else SINGLE_STEPS) if single else STEPS
    tag = f"{medium}_{source}_{'_'.join(params)}"
    kw = dict(fluid_q=fluid_q, solid_q=solid_q, source=source)
    born = w.solve(f"{tag}_born", mode="born", **kw,
                   born={p: w.fields[p] for p in params})
    runs = {h: w.solve(f"{tag}_h{h}", mode="forward", **kw,
                       scale={p: 1.0 + h * PERT[p] for p in params}) for h in steps}
    for side in ("fluid", "solid"):
        s0 = _traces(born, f"rcv_{side}")
        jv = _traces(born, f"rcv_born_{side}")
        assert np.linalg.norm(jv) > 0.0, f"{side}: J v is identically zero"
        size = np.linalg.norm(jv)
        diff = {h: _traces(out, f"rcv_{side}") - s0 for h, out in runs.items()}
        if single:
            powers = np.array([[h, h ** 2, h ** 3] for h in steps])
            slope = np.linalg.lstsq(powers, np.stack(list(diff.values())), rcond=None)[0][0]
            rel = np.linalg.norm(slope - jv) / size
            print(f"\n{tag} {side}: |Jv|/|s| {size / np.linalg.norm(s0):.2e}  "
                  f"least-squares slope vs Jv {rel:.2e}")
            assert rel < SINGLE_RTOL, (side, rel)
            continue
        err = {h: np.linalg.norm(d - h * jv) for h, d in diff.items()}
        ratios = [err[a] / err[b] for a, b in zip(steps, steps[1:])]
        print(f"\n{tag} {side}: |Jv|/|s| {size / np.linalg.norm(s0):.2e}  e(h)/|Jv| "
              f"{[f'{e / size:.2e}' for e in err.values()]}  ratios {ratios}")
        # Second order: ratios near 4. A dropped perturbation gives 2.
        assert all(3.3 < r < 4.7 for r in ratios), (side, err, ratios)
