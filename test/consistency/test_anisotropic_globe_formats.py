# SPDX-License-Identifier: GPL-3.0-or-later
"""The anisotropic solid reads every globe format the isotropic one does.

`radial_1d` and `geographic_grid` describe an isotropic Earth. An anisotropic
solid given one is that Earth's isotropic tensor, in whichever
parameterization the config names, so the run has to come back as the
isotropic run of the same block: the same chunk, source and stations as
test_geographic_grid_equivalence.py, the material spelled twice.

Not bit-identical: the two stiffness kernels form the same stress in a
different order of operations, so they agree to rounding
(test_isotropic_tensor_reproduces_isotropic_run sets the same bounds).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("h5py")

from test_geographic_grid_equivalence import (  # noqa: E402
    build_mesh, solve, write_grid)


@pytest.fixture(scope="module")
def chunk(executable, build_dir, tmp_path_factory):
    work = tmp_path_factory.mktemp("aniso_globe_formats")
    return {"work": work, "mesh": build_mesh(build_dir, work),
            "grid": write_grid(work / "by_depth.txt")}


def _rel(a: dict, b: dict) -> float:
    assert a.keys() == b.keys()
    scale = max(float(np.max(np.abs(v))) for v in a.values())
    assert scale > 0.0
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in a) / scale


def _blocks(chunk, fmt: str) -> tuple[dict, dict]:
    if fmt == "radial_1d":
        src = {"format": "radial_1d", "model": "prem", "ellipticity": False}
    else:
        src = {"format": "geographic_grid", "model": str(chunk["grid"])}
    return {"type": "isotropic_elastic", **src}, {"type": "anisotropic_elastic", **src}


@pytest.mark.parametrize("parameterization", ["voigt", "thomsen", "azimuthal"])
@pytest.mark.parametrize("fmt", ["radial_1d", "geographic_grid"])
def test_a_globe_format_gives_the_isotropic_run(chunk, executable, mpi_cmd, fmt,
                                                parameterization,
                                                solver_precision) -> None:
    iso, aniso = _blocks(chunk, fmt)
    aniso["parameterization"] = parameterization
    if fmt not in chunk:   # the isotropic run, once per format
        chunk[fmt] = solve(executable, chunk["mesh"], chunk["work"],
                           f"iso_{fmt}", iso, mpi_cmd, 1)
    a = chunk[fmt]
    b = solve(executable, chunk["mesh"], chunk["work"],
              f"aniso_{fmt}_{parameterization}", aniso, mpi_cmd, 1)
    rel = _rel(a, b)
    print(f"\n{fmt} {parameterization} vs isotropic_elastic: "
          f"max |diff| / max |u| {rel:.2e}")
    assert rel < (1e-4 if solver_precision == "single" else 1e-9), rel


@pytest.mark.parametrize("parameterization", ["voigt", "thomsen"])
def test_an_attenuating_globe_format_gives_the_isotropic_run(
        chunk, executable, mpi_cmd, parameterization, solver_precision) -> None:
    """PREM's Q too. The isotropic medium a globe format builds comes back
    unrelaxed; the anisotropic medium takes it at f0 and shifts it once
    itself. Taken unrelaxed, it was shifted twice: the moduli c^2 rather than
    c times the user's."""
    iso, aniso = _blocks(chunk, "radial_1d")
    atten = {"enabled": True, "f0": 0.05, "n_units": 3}
    iso["attenuation"] = dict(atten)
    aniso["attenuation"] = dict(atten)
    aniso["parameterization"] = parameterization
    if "radial_1d_q" not in chunk:
        chunk["radial_1d_q"] = solve(executable, chunk["mesh"], chunk["work"],
                                     "iso_radial_1d_q", iso, mpi_cmd, 1)
    b = solve(executable, chunk["mesh"], chunk["work"],
              f"aniso_radial_1d_q_{parameterization}", aniso, mpi_cmd, 1)
    rel = _rel(chunk["radial_1d_q"], b)
    print(f"\nradial_1d with Q, {parameterization} vs isotropic_elastic: "
          f"max |diff| / max |u| {rel:.2e}")
    assert rel < (1e-4 if solver_precision == "single" else 1e-9), rel


# =============================================================================
# The anisotropy itself, in the local frame of every point
# =============================================================================

#: An azimuthally anisotropic mantle, a few percent each way, in the local
#: (east, north, up) frame of every point: every user-visible number on a
#: globe is local, as a station's ZNE is.
_A, _L = 3300.0 * 8000.0 ** 2, 3300.0 * 4500.0 ** 2
LOCAL = dict(a=_A, c=0.97 * _A, f=_A - 2.1 * _L, l=_L, n=1.03 * _L, bc=0.02 * _A,
             bs=-0.01 * _A, gc=0.04 * _L, gs=0.03 * _L, ec=0.005 * _A, rho=3300.0)


def _isotropic_parameters(param: str) -> dict:
    """PREM-free constants of the equivalence file's constant model, as the
    isotropic tensor in `param`'s terms."""
    from test_geographic_grid_equivalence import RHO0, VP0, VS0
    mu, lam = RHO0 * VS0 ** 2, RHO0 * VP0 ** 2 - 2 * RHO0 * VS0 ** 2
    if param == "azimuthal":
        return dict(a=lam + 2 * mu, c=lam + 2 * mu, f=lam, l=mu, n=mu, rho=RHO0)
    if param == "thomsen":
        return dict(vp0=VP0, vs0=VS0, epsilon=0.0, delta=0.0, gamma=0.0, tilt=0.0,
                    azimuth=0.0, rho=RHO0)
    c = {f"c{i}{j}": 0.0 for i in range(1, 7) for j in range(i, 7)}
    for i in (1, 2, 3):
        for j in range(i, 4):
            c[f"c{i}{j}"] = lam + 2 * mu if i == j else lam
    for i in (4, 5, 6):
        c[f"c{i}{i}"] = mu
    return dict(c, rho=RHO0)


def _write_parameter_grid(path, values: dict):
    """A geographic model whose columns are the parameters, constant over the
    equivalence file's lattice."""
    from test_geographic_grid_equivalence import DEPTHS, LATS, LONS
    names = list(values)
    rows = [" ".join(repr(v) for v in (lon, lat, d, *values.values()))
            for lon in LONS for lat in LATS for d in DEPTHS]
    path.write_text("columns lon lat depth " + " ".join(names) + "\n" + "\n".join(rows) + "\n")
    return path


@pytest.mark.parametrize("parameterization", ["voigt", "thomsen", "azimuthal"])
def test_a_geographic_model_of_the_parameters_reads_its_columns(
        chunk, executable, mpi_cmd, parameterization, solver_precision) -> None:
    """Columns holding the isotropic tensor give the isotropic run: the
    parameters are read as columns, and the frame turns an isotropic tensor
    into itself."""
    iso = {"type": "isotropic_elastic", "format": "geographic_grid",
           "model": str(write_grid(chunk["work"] / "constant.txt", constant=True))}
    path = _write_parameter_grid(chunk["work"] / f"{parameterization}_cols.txt",
                                 _isotropic_parameters(parameterization))
    if "iso_constant" not in chunk:
        chunk["iso_constant"] = solve(executable, chunk["mesh"], chunk["work"],
                                      "iso_constant", iso, mpi_cmd, 1)
    b = solve(executable, chunk["mesh"], chunk["work"], f"cols_{parameterization}",
              {"type": "anisotropic_elastic", "parameterization": parameterization,
               "format": "geographic_grid", "model": str(path)}, mpi_cmd, 1)
    rel = _rel(chunk["iso_constant"], b)
    print(f"\n{parameterization} columns vs isotropic: {rel:.2e}")
    assert rel < (1e-4 if solver_precision == "single" else 1e-9), rel


@pytest.fixture(scope="module")
def local(chunk, executable, mpi_cmd):
    """The local anisotropic mantle, as constants."""
    material = {"type": "anisotropic_elastic", "parameterization": "azimuthal",
                "format": "constant", **LOCAL}
    return solve(executable, chunk["mesh"], chunk["work"], "local_constant", material,
                 mpi_cmd, 1)


def test_the_anisotropy_moves_the_records(chunk, executable, mpi_cmd, local) -> None:
    """What the comparisons below are worth: the medium is not near-isotropic
    on these records."""
    iso = {"type": "anisotropic_elastic", "parameterization": "azimuthal",
           "format": "constant", **{k: LOCAL[k] for k in ("a", "c", "f", "l", "n", "rho")},
           "c": LOCAL["a"], "n": LOCAL["l"], "f": LOCAL["a"] - 2 * LOCAL["l"]}
    a = solve(executable, chunk["mesh"], chunk["work"], "local_isotropic", iso, mpi_cmd, 1)
    rel = _rel(a, local)
    print(f"\nanisotropic vs isotropic: {rel:.2e}")
    assert rel > 0.02, rel


def test_a_geographic_model_is_in_the_same_local_frame(chunk, executable, mpi_cmd,
                                                       local, solver_precision) -> None:
    """The same numbers as columns are the same medium: every format is local."""
    path = _write_parameter_grid(chunk["work"] / "local_cols.txt", LOCAL)
    b = solve(executable, chunk["mesh"], chunk["work"], "local_geographic",
              {"type": "anisotropic_elastic", "parameterization": "azimuthal",
               "format": "geographic_grid", "model": str(path)}, mpi_cmd, 1)
    rel = _rel(local, b)
    print(f"\nlocal constants vs local columns: {rel:.2e}")
    assert rel < (1e-5 if solver_precision == "single" else 1e-10), rel


def test_the_export_is_local(chunk, executable, build_dir, mpi_cmd, local,
                             solver_precision) -> None:
    """semsws_export_model writes the local parameters: read back as adios2,
    which is local too, they are the same medium. An export of the turned
    moduli would be turned a second time."""
    import subprocess
    import yaml
    from conftest import binary_in
    from test_geographic_grid_equivalence import run_config
    work = chunk["work"]
    cfg = work / "local_export.yaml"
    material = {"type": "anisotropic_elastic", "parameterization": "azimuthal",
                "format": "constant", **LOCAL}
    cfg.write_text(yaml.safe_dump(run_config(chunk["mesh"], work / "export_out", material),
                                  sort_keys=False))
    out = work / "local_bp"
    p = subprocess.run([mpi_cmd, "-np", "1", str(binary_in(build_dir, "semsws_export_model")),
                        "-config", str(cfg), "-out", str(out)], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    names = ["a", "c", "f", "l", "n", "bc", "bs", "gc", "gs", "hc", "hs", "ec", "es",
             "p1c", "p1s", "p3c", "p3s", "t1c", "t1s", "v1c", "v1s"]
    back = {"type": "anisotropic_elastic", "parameterization": "azimuthal",
            "format": "adios2", "rho_file": str(out / "rho.bp"),
            **{f"{n}_file": str(out / f"{n}.bp") for n in names}}
    b = solve(executable, chunk["mesh"], work, "local_adios2", back, mpi_cmd, 1)
    rel = _rel(local, b)
    print(f"\nlocal constants vs their export: {rel:.2e}")
    assert rel < (1e-5 if solver_precision == "single" else 1e-10), rel


def test_the_local_frame_is_east_north_up(chunk, executable, mpi_cmd) -> None:
    """Which way the frame points, end to end: a vertical shear wave.

    With gc > 0 the local north-up shear is l + gc and the east-up one l - gc
    (Parameterization.hpp), so a shear wave going straight up is fast when it
    shakes north and slow when it shakes east. Mrt radiates the first, Mrp the
    second, to a station above the source; recorded in ZNE, the east record
    lags the north one -- by nothing in the isotropic rock -- and a frame with
    east and north exchanged, or the vertical not radial, would not give
    that sign. 200 km at 4500 m/s and gc = 0.06 l is 2.7 s by rays; at 0.05 Hz
    the source is two wavelengths down and the whole-trace lag reads 0.96."""
    import yaml
    from test_geographic_grid_equivalence import CENTRE_LAT, CENTRE_LON, run_config

    lat, lon, depth = CENTRE_LAT + 0.3, CENTRE_LON + 0.3, 200000.0
    rho, vp, vs = 3300.0, 8000.0, 4500.0
    L = rho * vs ** 2
    media = {
        "isotropic": {"type": "isotropic_elastic", "format": "constant",
                      "vp": vp, "vs": vs, "rho": rho},
        "gc": {"type": "anisotropic_elastic", "parameterization": "azimuthal",
               "format": "constant", "a": rho * vp ** 2, "c": rho * vp ** 2,
               "f": rho * vp ** 2 - 2 * L, "l": L, "n": L, "gc": 0.06 * L, "rho": rho},
    }
    work = chunk["work"]

    def record(tag, material, component):
        cfg = run_config(chunk["mesh"], work / f"{tag}_out", material)
        cfg["simulation"]["steps"] = 1200
        src = cfg["sources"]["list"][0]
        src["depth"] = depth
        src["moment_tensor"] = {k: 0.0 for k in ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp")}
        src["moment_tensor"][component] = 1.0e18
        cfg["receivers"]["list"] = [{"name": "A", "latitude": lat, "longitude": lon,
                                     "depth": 0.0}]
        cfg["receivers"]["output"]["frame"] = "zne"
        (work / f"{tag}_out").mkdir(exist_ok=True)
        (work / f"{tag}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        import subprocess
        p = subprocess.run([mpi_cmd, "-np", "1", str(executable), "--config",
                            str(work / f"{tag}.yaml")], capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        from test_geographic_grid_equivalence import read_traces
        t = read_traces(work / f"{tag}_out")
        return np.array([t[f"A/VEL/{c}"] for c in range(3)]), cfg["simulation"]["dt"]

    lag = {}
    for name, material in media.items():
        north, dt = record(f"split_{name}_rt", material, "Mrt")
        east, _ = record(f"split_{name}_rp", material, "Mrp")
        # ZNE: Mrt shakes north and Mrp east, nothing else to speak of.
        assert np.linalg.norm(north[1]) > 20 * np.linalg.norm(north[2])
        assert np.linalg.norm(east[2]) > 20 * np.linalg.norm(east[1])
        cc = np.correlate(east[2], north[1], "full")
        k = int(np.argmax(np.abs(cc)))
        y0, y1, y2 = abs(cc[k - 1]), abs(cc[k]), abs(cc[k + 1])
        lag[name] = (k - (len(north[1]) - 1) + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)) * dt
    rays = depth / np.sqrt(0.94 * L / rho) - depth / np.sqrt(1.06 * L / rho)
    print(f"\neast lags north: isotropic {lag['isotropic']:+.3f} s, gc {lag['gc']:+.3f} s "
          f"(rays {rays:.2f} s)")
    assert abs(lag["isotropic"]) < 0.02 * rays, lag
    assert 0.25 * rays < lag["gc"] < 1.2 * rays, lag
