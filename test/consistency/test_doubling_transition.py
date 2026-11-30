# SPDX-License-Identifier: GPL-3.0-or-later
"""A 2:1 mesh transition must not be a reflector.

`box_mesh`'s `double_below` halves the lateral element count going down,
through a slab of deliberately non-box elements -- two rows over three levels in
2D, four rows over five in 3D. It is how a mesh stops paying crustal resolution
for the deep mantle, and every large run uses one. Nothing measured what it does
to a wave until this.

The medium here is uniform: one velocity, one density, no interface anywhere. So
the slab is a *meshing* artefact and nothing else, and the exact solution is the
full-space Green's function, unchanged by it. Anything the slab sends back is
numerical by construction, with no physics to hide behind.

Three meshes, with the element sizes matched region by region so that the only
difference is the transition:

  fine      one lateral count throughout, the resolution of the upper half
  coarse    one lateral count throughout, the resolution of the lower half
  doubled   fine above the slab, coarse below it

and receivers on both sides of the slab:

  A*        above it. The direct wave never reaches the slab, and above it the
            doubled mesh is element-for-element the fine mesh -- so
            ||doubled - fine|| there is entirely what the slab sent back.
  B*        below it. Every direct ray crosses the slab.

Both physics, because they do not measure the same thing. Acoustic contracts the
Jacobian symmetrically, so a permuted or transposed slot can cancel in it;
elastic mixes the components through the same Jacobian and a slot error becomes
spurious P-S conversion. The slab is where that matters, since it is the one
part of the mesh that is not axis-aligned.

What it measures, at the time of writing, all relative to the fine mesh:

                        A (above the slab)      B (below it)
  3D acoustic  doubled  0.013 - 0.015           0.032 - 0.103
               coarse   0.087 - 0.089           0.069 - 0.139
  3D elastic   doubled  0.034 - 0.040           0.172 - 0.266
               coarse   0.210 - 0.283           0.249 - 0.313
  2D acoustic  doubled  0.025 - 0.026           0.019 - 0.084
               coarse   0.101 - 0.122           0.040 - 0.117
  2D elastic   doubled  0.016 - 0.027           0.109 - 0.134
               coarse   0.134 - 0.281           0.169 - 0.298

The slab returns about 1.3 per cent of the field to a scalar wave in 3D and
about 4 per cent to a vector one -- three times as much, which is the reason
both are here rather than acoustic alone.

The bound that does the work is the relative one, `doubled < 0.5 * coarse`:
0.040 against 0.283 is a ratio of 0.14, so it has room. The absolute bound is
loose on purpose -- at 0.05 it would sit a quarter above the 3D elastic
measurement, close enough that a compiler or a rank count could brush it.

That the A-receiver residual is really the slab and not something else was
settled by moving the slab rather than by argument: dropping it 3000 m moved the
residual's peak from 3.24 s to 5.33 s and halved its amplitude, 0.0129 to
0.0066. An arrival that follows the reflector and falls off with distance is a
reflection.

The record stops before any boundary reflection arrives -- the first is the top
face at 5.27 s against a 6.0 s record whose last real arrival is at 3.3 s --
because a Cerjan sponge one third of a wavelength thick returns about a quarter
of what hits it, which is far more than the effect being measured. That was
found the expensive way: an earlier 12 km domain put a 27 per cent boundary
reflection on top of a 1 per cent slab reflection.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import box_run, sim_timeout  # noqa: E402

VP, VS, RHO = 3500.0, 2000.0, 2300.0
F0, T0, AMP = 1.0, 1.5, 1.0e10
DT, NSTEPS = 0.005, 1200
SIDE, TOP = 24000.0, 24000.0
#: Free lateral count above the slab and below it. The count below must be even.
N_FINE, N_COARSE = 32, 16
#: Element rows per 12 km band, chosen so the elements are cubes at each count.
ROWS_FINE, ROWS_COARSE = 16, 8
#: Rows the slab consumes, out of the upper band's ROWS_FINE.
SLAB_ROWS = {2: 2, 3: 4}


def _slab_top(dim: int) -> float:
    """Top of the transition slab, which sits at the bottom of the upper band."""
    return 0.5 * TOP + SLAB_ROWS[dim] * (0.5 * TOP / ROWS_FINE)


def _geometry(dim: int, physics: str = "acoustic"):
    """Source and receivers, placed off the element lattice on every axis.

    A source on an element boundary is nudged by the solver, and a nudge that
    differs between two meshes would show up as the difference being measured.

    The below-slab receivers sit higher for elastic. The shear wave travels at
    2000 m/s against the pressure wave's 3500, so the deep receivers the
    acoustic case uses would only be reached by P inside a record that still
    ends before the first boundary reflection -- and P alone is the half of the
    elastic case that the acoustic case already covers.
    """
    top = _slab_top(dim)
    deep = 10050.0 if physics == "elastic" else 7050.0
    deeper = 9550.0 if physics == "elastic" else 6550.0
    if dim == 2:
        src = (12180.0, 18000.0)
        above = {"A1": (12180.0, top + 2320.0), "A2": (14050.0, top + 2050.0)}
        below = {"B1": (12180.0, deep), "B2": (14550.0, deep),
                 "B3": (16550.0, deeper)}
    else:
        src = (12180.0, 12120.0, 18000.0)
        above = {"A1": (12180.0, 12120.0, top + 1820.0),
                 "A2": (14050.0, 12120.0, top + 1550.0)}
        below = {"B1": (12180.0, 12120.0, deep),
                 "B2": (14550.0, 12120.0, deep),
                 "B3": (12180.0, 14550.0, deeper)}
    return src, above, below


def _box_spec(dim: int, kind: str) -> dict:
    """`fine`, `coarse` or `doubled`, with the element sizes matched per region."""
    lateral = N_COARSE if kind == "coarse" else N_FINE
    rows_up = ROWS_COARSE if kind == "coarse" else ROWS_FINE
    rows_down = ROWS_COARSE if kind in ("coarse", "doubled") else ROWS_FINE
    return {"box": {
        "dimension": dim,
        "origin": [0.0] * dim,
        "size": [SIDE] * (dim - 1),
        "elements": [lateral] * (dim - 1),
        "geometry_order": 1,
        "bands": [
            {"name": "upper", "thickness": 0.5 * TOP, "elements": rows_up,
             "attribute": 1, "double_below": kind == "doubled"},
            {"name": "lower", "thickness": 0.5 * TOP, "elements": rows_down,
             "attribute": 1},
        ],
    }}


def _config(path: Path, dim: int, mesh: Path, outdir: Path,
            physics: str) -> Path:
    src, above, below = _geometry(dim, physics)
    sides = (["bottom", "top", "left", "right"] if dim == 2 else
             ["bottom", "top", "left", "right", "front", "back"])
    stations = {**above, **below}
    if physics == "acoustic":
        material = {"type": "isotropic_acoustic", "format": "constant",
                    "vp": VP, "rho": RHO, "attenuation": {"enabled": False}}
        source = {"type": "pressure", "location": list(src)}
        rtype = ["PS"]
    else:
        material = {"type": "isotropic_elastic", "format": "constant",
                    "vp": VP, "vs": VS, "rho": RHO,
                    "attenuation": {"enabled": False}}
        # Aligned with no axis and lying in no symmetry plane of the mesh, so
        # every component is excited and the Jacobian has to mix them. An
        # axis-aligned force is the case a transposed or permuted Jacobian slot
        # can survive.
        direction = ([0.53, 0.85] if dim == 2 else [0.30, 0.50, 0.81])
        source = {"type": "force", "location": list(src),
                  "direction": direction}
        rtype = ["DISP"]
    source["wavelet"] = {"type": "ricker", "frequency": F0, "delay": T0,
                         "amplitude": AMP}
    cfg = {
        "name": f"doubling transition {dim}D {physics}",
        "simulation": {"dimension": dim, "order": 4, "dt": DT, "steps": NSTEPS,
                       "cfl_factor": 0.3, "directory": str(outdir),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh),
                 "max_freq": 1.5, "ppw": 5.0},
        "material": material,
        "boundary": {"absorbing": {"sides": sides, "thickness": 1200.0,
                                   "alpha": 0.3}, "dirichlet": []},
        "sources": {"list": [source]},
        "receivers": {"output": {"formats": ["ascii"], "filename": "seis"},
                      "type": rtype,
                      "list": [{"name": k, "location": list(v)}
                               for k, v in stations.items()]},
        "device": {"type": "cpu"},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _mesher(build_dir: Path) -> Path:
    for candidate in (build_dir / "mesher" / "box" / "box_mesh",
                      build_dir / "bin" / "box_mesh"):
        if candidate.exists():
            return candidate.resolve()
    pytest.skip("box_mesh not built; configure with the mesher enabled")


def _run(cmd: list[str], what: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(3600))
    if res.returncode != 0:
        pytest.fail(f"{what} failed:\n{res.stdout[-3000:]}\n{res.stderr[-2000:]}")


class _Runs:
    """The runs a test asks for, and not the other twelve.

    Building all of them up front put twelve solves on whichever worker drew
    the first test while the other seven sat idle, and the whole hour landed in
    that test's setup time -- 3721 s of a 4460 s job. Each test needs one
    (dim, physics) and its three meshes, so the group is built the first time a
    key in it is asked for. Four groups then spread over four workers, and the
    meshes, which do not depend on the physics, are built once per dimension.
    """

    def __init__(self, work, mesher, executable, mpi_cmd, np_procs):
        self._work = work
        self._mesher = mesher
        self._exe = executable
        self._mpi = mpi_cmd
        self._np = np_procs
        self._meshes: dict[int, dict[str, Path]] = {}
        self._out: dict[tuple[int, str, str], Path] = {}

    def _meshes_for(self, dim):
        if dim not in self._meshes:
            built = {}
            for kind in ("fine", "coarse", "doubled"):
                spec = self._work / f"{dim}d_{kind}.box.yaml"
                mesh = self._work / f"{dim}d_{kind}.mesh"
                spec.write_text(yaml.safe_dump(box_run(_box_spec(dim, kind), mesh),
                                               sort_keys=False))
                _run([str(self._mesher), "--config", str(spec)], f"box_mesh {dim}D {kind}")
                built[kind] = mesh
            self._meshes[dim] = built
        return self._meshes[dim]

    def _build(self, dim, physics):
        for kind, mesh in self._meshes_for(dim).items():
            outdir = self._work / f"out_{dim}d_{physics}_{kind}"
            outdir.mkdir(exist_ok=True)
            cfg = _config(self._work / f"{dim}d_{physics}_{kind}.yaml", dim,
                          mesh, outdir, physics)
            _run([self._mpi, "-np", str(self._np), str(self._exe),
                  "--config", str(cfg)], f"solver {dim}D {physics} {kind}")
            self._out[(dim, physics, kind)] = outdir

    def __getitem__(self, key):
        dim, physics, _kind = key
        if key not in self._out:
            self._build(dim, physics)
        return self._out[key]


@pytest.fixture(scope="module")
def _runs(tmp_path_factory, build_dir, executable, mpi_cmd, np_procs):
    """The runs, built on demand rather than all at once."""
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    return _Runs(tmp_path_factory.mktemp("doubling"), _mesher(build_dir),
                 executable, mpi_cmd, np_procs)


def _trace(runs, dim: int, physics: str, kind: str, name: str) -> np.ndarray:
    """One receiver as a single vector: the scalar in acoustic, every
    displacement component laid end to end in elastic. Concatenating is what
    makes a component that leaked into another one show up -- a per-component
    norm would let a rotation pass."""
    d = runs[(dim, physics, kind)]
    if physics == "acoustic":
        return np.loadtxt(d / f"{name}_0000.p")[:, 1]
    comps = ("x", "y") if dim == 2 else ("x", "y", "z")
    return np.concatenate([np.loadtxt(d / f"{name}_{c}_0000.d")[:, 1]
                           for c in comps])


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    return float(np.linalg.norm(a[:n] - b[:n]) / np.linalg.norm(b[:n]))


def _analytic(dim: int, name: str) -> np.ndarray:
    """The 3D full-space pressure for this source, exactly as
    `test/waveform/3D/acoustic_analytic/generate_analytical.py` derives it:
    p = -A/(4 pi c^2 r) S''(t - r/c - t0) for a Ricker S. There is no 2D
    counterpart in closed form -- the 2D Green's function carries a tail -- so
    the 2D case is checked against the fine mesh only.
    """
    assert dim == 3
    src, above, below = _geometry(3, "acoustic")
    pos = {**above, **below}[name]
    r = float(np.linalg.norm(np.array(pos) - np.array(src)))
    t = np.arange(NSTEPS) * DT
    a = (np.pi * F0) ** 2
    tau = t - r / VP - T0
    s2 = 2 * a * np.exp(-a * tau ** 2) * (-3 + 12 * a * tau ** 2
                                          - 4 * a ** 2 * tau ** 4)
    return -AMP / (4 * np.pi * VP ** 2 * r) * s2


@pytest.mark.parametrize("physics", ["acoustic", "elastic"])
@pytest.mark.parametrize("dim", [2, 3])
def test_the_slab_sends_almost_nothing_back(_runs, dim, physics):
    """Above the slab the doubled mesh is the fine mesh, so any difference is it.

    The two meshes carry the same elements everywhere above the slab -- same
    lateral count, same row height -- and the direct wave to an A receiver never
    reaches the slab. So `||doubled - fine||` there is the reflection and
    nothing else, and it needs no windowing and no analytic solution.

    The bound is set against the coarse mesh rather than in absolute terms: that
    is a mesh change these receivers *do* feel, so it says the slab's effect is
    small on the scale of things that matter, not merely small.
    """
    _src, above, _below = _geometry(dim, physics)
    for name in above:
        fine = _trace(_runs, dim, physics, "fine", name)
        doubled = _rel(_trace(_runs, dim, physics, "doubled", name), fine)
        coarse = _rel(_trace(_runs, dim, physics, "coarse", name), fine)
        print(f"{dim}D {physics} {name}: slab returns {doubled:.5f}, "
              f"coarsening everywhere returns {coarse:.5f}")
        assert doubled < 0.10, (
            f"{dim}D {physics} {name}: the transition sent back {doubled:.4f} "
            f"of the field into a region it should not reach"
        )
        assert doubled < 0.5 * coarse, (
            f"{dim}D {physics} {name}: the transition returns {doubled:.4f} "
            f"against {coarse:.4f} for coarsening the whole mesh -- not small "
            f"on the scale of mesh changes these receivers feel"
        )


@pytest.mark.parametrize("physics", ["acoustic", "elastic"])
@pytest.mark.parametrize("dim", [2, 3])
def test_crossing_the_slab_costs_no_more_than_being_coarse(_runs, dim, physics):
    """Below it, the doubled mesh must beat the uniformly coarse one.

    Every direct ray to a B receiver crosses the slab. The doubled mesh is fine
    for the first half of that path and coarse for the second, so it has to land
    between the two uniform meshes. Landing outside is the transition adding
    error of its own, which is the failure this exists to catch: an earlier
    version of this test did read worse-than-coarse, and the cause was the
    doubled mesh's lower band being 2000 m tall against the coarse control's
    1500 m. The element sizes are matched region by region now.
    """
    _src, _above, below = _geometry(dim, physics)
    for name in below:
        fine = _trace(_runs, dim, physics, "fine", name)
        doubled = _rel(_trace(_runs, dim, physics, "doubled", name), fine)
        coarse = _rel(_trace(_runs, dim, physics, "coarse", name), fine)
        print(f"{dim}D {physics} {name}: doubled {doubled:.5f} vs coarse "
              f"{coarse:.5f} (ratio {doubled / coarse:.3f})")
        assert doubled > 0.0, (
            f"{dim}D {physics} {name} is bit-identical to the fine mesh")
        assert doubled < coarse, (
            f"{dim}D {physics} {name}: crossing the transition costs "
            f"{doubled:.4f} where being coarse the whole way costs "
            f"{coarse:.4f}. The transition is adding error rather than only "
            f"the coarsening it buys"
        )


def test_the_doubled_mesh_is_bracketed_by_the_analytic_solution(_runs):
    """3D, against the exact full-space solution rather than against a mesh.

    The comparisons above are between simulations, which cannot tell a shared
    error from no error. This one is absolute: `fine` has to reproduce the
    Green's function, and `doubled` has to sit between `fine` and `coarse`.
    """
    _src, _above, below = _geometry(3, "acoustic")
    for name in below:
        ref = _analytic(3, name)
        err = {k: _rel(_trace(_runs, 3, "acoustic", k, name), ref)
               for k in ("fine", "coarse", "doubled")}
        print(f"3D {name} vs analytic: fine {err['fine']:.5f}, "
              f"doubled {err['doubled']:.5f}, coarse {err['coarse']:.5f}")

        # The control. Without it the bracket below could hold around a
        # solution that is wrong on every mesh.
        assert err["fine"] < 0.02, (
            f"3D {name}: the fine mesh misses the analytic solution by "
            f"{err['fine']:.4f}; nothing else here means anything"
        )
        assert err["fine"] < err["doubled"] < err["coarse"], (
            f"3D {name}: fine {err['fine']:.4f}, doubled {err['doubled']:.4f}, "
            f"coarse {err['coarse']:.4f} -- the doubled mesh is not between "
            f"the two uniform ones"
        )
