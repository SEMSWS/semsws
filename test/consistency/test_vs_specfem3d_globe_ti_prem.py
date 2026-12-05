# SPDX-License-Identifier: GPL-3.0-or-later
"""Transversely isotropic PREM against SPECFEM3D_GLOBE, given as a
geographic-coordinate material.

The chunk, source, stations, wavelet and filter of
test_vs_specfem3d_globe_regional.py. SPECFEM3D_GLOBE v8.1.0 (b6fa4b6) runs
its own `1D_transversely_isotropic_prem` (`specfem3d_globe_regional/
parameters.md`); semsws has PREM's isotropic form only, so here the solid is
`anisotropic_elastic` in Love's A, C, F, L, N (the `azimuthal`
parameterization with its azimuthal terms left out), read from one
`geographic_grid` file per layer of the mesh through `by_attribute_mixed`.
The files are PREM's TI polynomials sampled on latitude, longitude and depth:
between 220 km and the Moho A = rho vph^2, C = rho vpv^2, L = rho vsv^2,
N = rho vsh^2 and F = eta (A - 2 L), and the isotropic tensor elsewhere.
One file a layer, because a single file would interpolate across the Moho
and the 220: each is sampled on its own side of them, a little past its ends.

The anisotropy is in each point's local frame, vertical radial, which is
what PREM's is: nothing on this side is adapted to SPECFEM's conventions.
Worst component against SPECFEM's TI PREM: 0.12%. Against the isotropic
PREM reference by the same measure the records are 2-11% off
(`test_the_anisotropy_moves_the_records`), so agreement is not the
isotropic case passing twice.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")
signal = pytest.importorskip("scipy.signal")

from conftest import binary_in, sim_timeout, solver_argv  # noqa: E402
from test_vs_specfem3d_globe_regional import DATA, STATIONS, _compare  # noqa: E402

L2_TOL = 0.01
R_EARTH = 6371000.0

#: PREM's radii [m] (Dziewonski & Anderson 1981), as SPECFEM3D_GLOBE uses them.
R400, R220, R80, RMOHO, RMIDDLE_CRUST = 5971.0e3, 6151.0e3, 6291.0e3, 6346.6e3, 6356.0e3

#: The lattice: wide of the 20-degree chunk centred on 38N 141E, constant
#: laterally; 2 km in depth, which interpolates the TI polynomials (linear in
#: radius, so the moduli are quadratic) to better than 1e-6.
LATS = np.arange(20.0, 57.0, 4.0)
LONS = np.arange(118.0, 165.0, 4.0)
DZ = 2000.0
#: How far a layer's file reaches past each of its ends, on its own polynomial.
OVERHANG = 4000.0


def ti_prem(layer: str, r: np.ndarray) -> dict[str, np.ndarray]:
    """SPECFEM3D_GLOBE's `model_prem_aniso` with no crustal model and two
    crustal layers, in SI, as A C F L N rho."""
    x = r / R_EARTH
    one = np.ones_like(x)
    eta = one
    if layer == "transition_400_220":
        rho, vpv, vsv = 7.1089 - 3.8045 * x, 20.3926 - 12.2569 * x, 8.9496 - 4.4597 * x
        vph, vsh = vpv, vsv
    elif layer in ("lvz_220_80", "lid_80_moho"):
        rho = 2.6910 + 0.6924 * x
        vpv, vph = 0.8317 + 7.2180 * x, 3.5908 + 4.6172 * x
        vsv, vsh = 5.8582 - 1.4678 * x, -1.0839 + 5.7176 * x
        eta = 3.3687 - 2.4778 * x
    elif layer == "lower_crust":
        rho, vpv, vsv = 2.9 * one, 6.8 * one, 3.9 * one
        vph, vsh = vpv, vsv
    elif layer == "upper_crust":
        rho, vpv, vsv = 2.6 * one, 5.8 * one, 3.2 * one
        vph, vsh = vpv, vsv
    else:
        raise ValueError(f"no TI PREM for layer {layer!r}")
    rho = rho * 1000.0
    a, c = rho * (vph * 1000.0) ** 2, rho * (vpv * 1000.0) ** 2
    l, n = rho * (vsv * 1000.0) ** 2, rho * (vsh * 1000.0) ** 2
    return {"a": a, "c": c, "f": eta * (a - 2.0 * l), "l": l, "n": n, "rho": rho}


LAYER_RADII = {
    "transition_400_220": (R400, R220),
    "lvz_220_80": (R220, R80),
    "lid_80_moho": (R80, RMOHO),
    "lower_crust": (RMOHO, RMIDDLE_CRUST),
    "upper_crust": (RMIDDLE_CRUST, R_EARTH),
}


def write_layer(path: Path, layer: str) -> Path:
    """One layer's file: `columns lon lat depth a c f l n rho`."""
    r_bottom, r_top = LAYER_RADII[layer]
    top = max(R_EARTH - r_top - OVERHANG, 0.0)
    bottom = R_EARTH - r_bottom + OVERHANG
    depths = np.unique(np.r_[np.arange(top, bottom, DZ), bottom])
    values = ti_prem(layer, R_EARTH - depths)
    names = list(values)
    rows = []
    for lon in LONS:
        for lat in LATS:
            for k, d in enumerate(depths):
                rows.append(" ".join(repr(float(v)) for v in
                                     (lon, lat, d, *(values[m][k] for m in names))))
    path.write_text("columns lon lat depth " + " ".join(names) + "\n"
                    + "\n".join(rows) + "\n")
    return path


def layers_of(plan: Path) -> dict[int, str]:
    """The mesh's attribute -> layer record, from its `.plan`."""
    out = {}
    for line in plan.read_text().splitlines():
        parts = line.split()
        if parts[:1] == ["built_layer"]:
            out[int(parts[1])] = parts[2]
    return out


@pytest.fixture(scope="module")
def chunk(build_dir, tmp_path_factory):
    work = tmp_path_factory.mktemp("globe_ti_prem")
    shutil.copy(DATA / "mesh.yaml", work / "mesh.yaml")
    res = subprocess.run(solver_argv(binary_in(build_dir, "sphere_mesh"), "--config",
                                     "mesh.yaml"),
                         capture_output=True, text=True, timeout=sim_timeout(1800), cwd=work)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    attrs = layers_of(work / "chunk.mesh.plan")
    assert sorted(attrs.values()) == sorted(LAYER_RADII), attrs
    lines = ["attributes:"]
    for attr, layer in sorted(attrs.items()):
        f = write_layer(work / f"ti_{layer}.txt", layer)
        lines += [f"  {attr}:", "    mode: geographic_grid", f"    model: {f}"]
    (work / "ti_prem.yaml").write_text("\n".join(lines) + "\n")
    return work


def _run(chunk: Path, executable: Path, mpi_cmd: str, np_procs: int, case: str,
         material: dict) -> Path:
    work = chunk / case
    if (work / "results").exists():
        return work / "results"
    work.mkdir()
    for f in chunk.glob("chunk.mesh*"):
        (work / f.name).symlink_to(f)
    cfg = yaml.safe_load((DATA / "config_prem.yaml").read_text())
    cfg["material"] = material
    (work / "semsws.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    shutil.copy(DATA / "stf.txt", work / "stf.txt")
    (work / "results").mkdir()
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    p = subprocess.run([*launch, str(np_procs), str(executable), "--config", "semsws.yaml"],
                       capture_output=True, text=True, timeout=sim_timeout(3600), cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return work / "results"


def _ti(chunk, executable, mpi_cmd, np_procs) -> Path:
    return _run(chunk, executable, mpi_cmd, np_procs, "ti_prem",
                {"type": "anisotropic_elastic", "parameterization": "azimuthal",
                 "format": "by_attribute_mixed", "file": str(chunk / "ti_prem.yaml")})


@pytest.mark.parametrize("station", STATIONS)
def test_station_matches_specfem3d_globe(chunk, executable, mpi_cmd, np_procs,
                                         station) -> None:
    results = _ti(chunk, executable, mpi_cmd, np_procs)
    err = _compare(results, DATA / "ref_ti_prem", station)
    print(f"\nti_prem {station}: L2 Z {err[0]:.4f} N {err[1]:.4f} E {err[2]:.4f}")
    assert max(err) < L2_TOL, err


def test_the_anisotropy_moves_the_records(chunk, executable, mpi_cmd, np_procs) -> None:
    """What the comparison is worth: TI PREM against the isotropic PREM
    reference, by the same measure."""
    results = _ti(chunk, executable, mpi_cmd, np_procs)
    worst = max(max(_compare(results, DATA / "ref_prem", s)) for s in STATIONS)
    print(f"\nti_prem vs isotropic PREM: worst {worst:.4f}")
    assert worst > 5 * L2_TOL, worst
