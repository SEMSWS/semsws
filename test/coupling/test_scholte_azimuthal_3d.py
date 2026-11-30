# SPDX-License-Identifier: GPL-3.0-or-later
"""The seafloor in 3D: water over an azimuthally anisotropic rock.

Two checks of the forward run the Scholte-wave inversion stands on.

**Against SPECFEM3D.** Water (280 m, free surface on top) over a rock in
Montagner-Nataf terms -- a = c = rho vp^2, l = n = rho vs^2, f = a - 2l with
vp 2400, vs 1000, rho 2000, and the 2psi terms gc = 0.15 l, gs = 0.10 l,
bc = 0.05 a -- an explosion 15 m under the seafloor, and six stations at 300
and 450 m from it in four azimuths, each a displacement 5 m into the rock and
a pressure 5 m above it. The anisotropy moves these records by 80-110% of
the isotropic ones.

`specfem3d_scholte/ref/` holds SPECFEM3D Cartesian's records (devel
7e77ed7, set up as in `specfem3d_scholte/specfem_DATA/parameters.md`, the
rock's 21 moduli in `aniso_cij.txt`): the same 30 x 30 x 20 regular mesh, NGLL 5, the same dt
and Ricker, SPECFEM's t0 = 1.2 / f0 matched by the delay here, so samples pair
by index. No absorbing boundary in either: the outer faces are free in the
rock and rigid in the water in both codes, and the top of the water is a
free surface. Worst channel 0.28% (the isotropic rock in the same setup:
0.29%).

**Against the Scholte velocity.** With gc alone the rock's symmetry planes
are x-z and y-z, so along x and along y the wave stays in its sagittal plane
and its velocity is the root of the fluid-solid secular equation with that
plane's moduli: c55 = l - gc along x, c44 = l + gc along y (x = E, y = N).
The arrival is timed between 300 and 450 m along each axis by the
cross-correlation of the windowed vertical displacement. 815.2 m/s along x
against 816.6, 902.5 along y against 898.3.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import binary_in, sim_timeout  # noqa: E402

DATA_DIR = Path(__file__).parent / "specfem3d_scholte"
L2_TOL = 0.01
SPEED_TOL = 0.01
#: The water, and the rock of config_gc.yaml.
ALPHA, RHO_F = 1500.0, 1000.0


def _run(build_dir: Path, work: Path, config: str, mpi_cmd: str, np_procs: int,
         device: str = "cpu") -> Path:
    cfg = yaml.safe_load((DATA_DIR / config).read_text())
    cfg["device"] = {"type": device}
    (work / "semsws.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    # The config says what the mesh is and where it goes, to the mesher too.
    m = subprocess.run([str(binary_in(build_dir, "box_mesh")), "--config", "semsws.yaml"],
                       capture_output=True, text=True, timeout=sim_timeout(600), cwd=work)
    assert m.returncode == 0, f"box_mesh failed:\n{m.stdout}\n{m.stderr}"
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    p = subprocess.run([*launch, str(np_procs), str(binary_in(build_dir, "semsws")),
                        "--config", "semsws.yaml"], capture_output=True, text=True,
                       timeout=sim_timeout(3600), cwd=work)
    assert p.returncode == 0, f"semsws failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    return work / "results"


@pytest.fixture(scope="module")
def runs(tmp_path_factory, build_dir, mpi_cmd, np_procs, device_type, request):
    out = {}
    works = []
    for tag, config in (("aniso", "config.yaml"), ("gc", "config_gc.yaml")):
        work = tmp_path_factory.mktemp(f"scholte_{tag}")
        works.append(work)
        out[tag] = _run(build_dir, work, config, mpi_cmd, np_procs, device_type)
    yield out
    if not request.config.getoption("--keep-results"):
        for w in works:
            shutil.rmtree(w, ignore_errors=True)


def _sem(outdir: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    (path,) = sorted(outdir.glob(name))
    a = np.loadtxt(path)
    return a[:, 0], a[:, 1]


# =============================================================================
# SPECFEM3D
# =============================================================================

@pytest.mark.parametrize("i", range(6))
def test_station_matches_specfem3d(runs, i: int) -> None:
    """The pressure above the seafloor and the three displacements below it,
    each against the largest reference norm of its station."""
    pairs = [(f"P{i}", f"P{i}_*.p", f"XX.P{i}.FXP.semp")]
    pairs += [(f"U{i}", f"U{i}_{c}_*.d", f"XX.U{i}.FX{c.upper()}.semd") for c in "xyz"]
    data = []
    for sta, mine, theirs in pairs:
        s = _sem(runs["aniso"], mine)[1]
        r = np.loadtxt(DATA_DIR / "ref" / theirs)[:, 1]
        n = min(len(s), len(r))
        data.append((sta, theirs, s[:n], r[:n]))
    scale = {}
    for sta, _, _, r in data:
        scale[sta] = max(scale.get(sta, 0.0), float(np.linalg.norm(r)))
    for sta, name, s, r in data:
        err = np.linalg.norm(s - r) / scale[sta]
        print(f"\n{name}: L2 {err:.4f}")
        assert err < L2_TOL, (name, err)


# =============================================================================
# The Scholte velocity
# =============================================================================

def _secular(c, c11, c13, c33, c55, rho):
    """Fluid z > 0 over the solid z < 0, fields exp(i (x + s z - c t)): the
    determinant of shear stress = 0, normal stress = -p and continuous
    normal displacement, over the two decaying solid modes and the fluid's."""
    w2 = c * c
    s2 = np.roots([c55 * c33,
                   c55 * (c55 - rho * w2) + c33 * (c11 - rho * w2) - (c13 + c55) ** 2,
                   (c11 - rho * w2) * (c55 - rho * w2)]).astype(complex)
    cols = []
    for q in s2:
        s = np.sqrt(q)
        s = -s if s.imag > 0 else s
        ux, uz = -(c13 + c55) * s, c11 + c55 * s * s - rho * w2
        cols.append([c55 * 1j * (s * ux + uz), 1j * (c13 * ux + c33 * s * uz), uz])
    sf = 1j * np.sqrt(1.0 - w2 / ALPHA ** 2 + 0j)
    cols.append([0.0, 1.0, -1j * sf / (RHO_F * w2)])
    return np.linalg.det(np.array(cols, dtype=complex).T)


def scholte_velocity(c11, c13, c33, c55, rho) -> float:
    """The root below min(vs, alpha). The determinant's phase jumps where a
    branch changes, a sign change of any fixed projection with no root behind
    it, so the bracket kept is the one whose bisection drives |det| down."""
    top = min(np.sqrt(c55 / rho), ALPHA) * (1.0 - 1e-9)
    cs = np.linspace(0.3 * top, top, 4000)
    d = np.array([_secular(c, c11, c13, c33, c55, rho) for c in cs])
    ph = np.exp(-1j * np.angle(d[len(d) // 2]))
    f = lambda c: (_secular(c, c11, c13, c33, c55, rho) * ph).real
    r = (d * ph).real
    best = None
    for i in np.where(np.sign(r[:-1]) != np.sign(r[1:]))[0]:
        lo, hi = cs[i], cs[i + 1]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if np.sign(f(mid)) == np.sign(f(lo)) else (lo, mid)
        c = 0.5 * (lo + hi)
        m = abs(_secular(c, c11, c13, c33, c55, rho))
        if best is None or m < best[1]:
            best = (c, m)
    assert best is not None and best[1] < 1e-6 * np.abs(d).max(), best
    return best[0]


def test_the_secular_equation_is_scholte_s() -> None:
    """Isotropic, it is the classical equation's root."""
    from scipy.optimize import brentq
    rho, vp, vs = 2000.0, 2400.0, 1000.0

    def classical(c):
        q, s, qf = (np.sqrt(1 - c * c / v ** 2) for v in (vp, vs, ALPHA))
        return (2 - c * c / vs ** 2) ** 2 - 4 * q * s + (RHO_F / rho) * (q / qf) * c ** 4 / vs ** 4
    mu, lam = rho * vs ** 2, rho * vp ** 2 - 2 * rho * vs ** 2
    c = scholte_velocity(lam + 2 * mu, lam, lam + 2 * mu, mu, rho)
    assert c == pytest.approx(brentq(classical, 500.0, vs * (1 - 1e-9)), rel=1e-9)


def _delay(t, a, b) -> float:
    cc = np.correlate(b, a, "full")
    k = int(np.argmax(cc))
    y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
    return (k - (len(a) - 1) + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)) * (t[1] - t[0])


@pytest.mark.parametrize("axis", ["x", "y"])
def test_scholte_velocity_along_the_symmetry_axes(runs, axis: str) -> None:
    cfg = yaml.safe_load((DATA_DIR / "config_gc.yaml").read_text())
    rock = cfg["material"]["solid"]
    delay = cfg["sources"]["list"][0]["wavelet"]["delay"]
    shear = rock["l"] - rock["gc"] if axis == "x" else rock["l"] + rock["gc"]
    c = scholte_velocity(rock["a"], rock["f"], rock["c"], shear, rock["rho"])
    near, far = ("U0", "U4") if axis == "x" else ("U2", "U5")
    t, a = _sem(runs["gc"], f"{near}_z_*.d")
    _, b = _sem(runs["gc"], f"{far}_z_*.d")

    def window(x, tc, h=0.12):
        return x * np.where(abs(t - tc) < h, np.cos(np.pi * (t - tc) / (2 * h)) ** 2, 0.0)
    v = 150.0 / _delay(t, window(a, delay + 300.0 / c), window(b, delay + 450.0 / c))
    print(f"\n{axis}: measured {v:.1f} m/s, secular equation {c:.1f}, "
          f"rel {(v - c) / c:+.4f}")
    assert abs(v - c) / c < SPEED_TOL
