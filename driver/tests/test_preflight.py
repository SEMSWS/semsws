# SPDX-License-Identifier: GPL-3.0-or-later
"""Preflight detection + dispatch tests (subprocess monkeypatched)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from semsws_driver.core import preflight
from semsws_driver.core.layout import Layout
from semsws_driver.core.run_config import RunConfig


def test_mesh_needs_partition_skips_single_rank():
    assert preflight.mesh_needs_partition({"type": "internal"}, ranks_per_shot=1) is False


def test_mesh_needs_partition_skips_already_partitioned():
    assert preflight.mesh_needs_partition({"type": "prepart_mfem"}, ranks_per_shot=4) is False


def test_mesh_needs_partition_true_for_internal_multi_rank():
    assert preflight.mesh_needs_partition({"type": "internal"}, ranks_per_shot=4) is True
    assert preflight.mesh_needs_partition({"type": "external", "file": "x.mesh"},
                                          ranks_per_shot=4) is True


@pytest.mark.parametrize("fmt", ["grid", "by_attribute", "by_attribute_mixed"])
def test_material_needs_export_true_for_file_backed_formats(fmt):
    """Every format whose data sits in a file N shots would read at once."""
    mat = {"type": "isotropic_elastic", "format": fmt, "file": "model.txt"}
    assert preflight.material_needs_export(mat) is True


@pytest.mark.parametrize("fmt", ["constant", "adios2"])
def test_material_needs_export_false_when_there_is_nothing_to_share(fmt):
    """`constant` has no file to contend on; `adios2` is already the shared form."""
    mat = {"type": "isotropic_elastic", "format": fmt,
           "vp": 3000.0, "vs": 1700.0, "rho": 2200.0}
    assert preflight.material_needs_export(mat) is False


def test_material_needs_export_false_for_coupled():
    mat = {"type": "coupled", "fluid": {}, "solid": {}}
    assert preflight.material_needs_export(mat) is False


def test_material_needs_export_ignores_per_parameter_sub_blocks():
    """`material.vp: {format: grid, ...}` does not start the preflight.

    It is not a shape SEMSWS has any concept of -- it takes one `format` for
    the whole material.
    """
    mat = {"type": "isotropic_elastic",
           "vp":  {"format": "grid", "file": "vp.txt"},
           "vs":  {"type": "constant", "value": 1700.0},
           "rho": {"type": "constant", "value": 2200.0}}
    assert preflight.material_needs_export(mat) is False


def _fake_preflight(tmp_path, monkeypatch):
    """Stub out the subprocess and the YAML render; return a RunConfig."""
    class P:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(preflight.subprocess, "run", lambda cmd, **kw: P())
    monkeypatch.setattr(preflight, "_write_preflight_yaml",
                        lambda **kw: tmp_path / "preflight.yaml")
    fake_bin = tmp_path / "fakebin"; fake_bin.mkdir()
    (fake_bin / "semsws_export_model").write_text("#!/bin/sh\nexit 0\n")
    (fake_bin / "semsws_export_model").chmod(0o755)
    (fake_bin / "semsws").write_text("dummy")
    return RunConfig.from_dict({"binary": str(fake_bin / "semsws"),
                                "ranks_per_shot": 1, "scheduler": "local"})


@pytest.mark.parametrize(
    "mtype,expect_files,expect_q",
    [("isotropic_elastic", {"vp_file", "vs_file", "rho_file"},
      {"qinv_kappa", "qinv_mu"}),
     ("isotropic_acoustic", {"vp_file", "rho_file"}, {"qinv_kappa"})],
)
def test_material_preflight_emits_the_shape_the_solver_accepts(
        tmp_path: Path, monkeypatch, mtype, expect_files, expect_q):
    """The override goes straight into the shot YAML, so its shape matters.

    SEMSWS takes a flat `format: adios2` material with `*_file` keys and the Q
    paths under `attenuation.files`. Which files exist follows from the type
    and from attenuation -- the same rule the export tool applies -- so an
    acoustic material must not be handed a `vs_file` it never wrote.
    """
    L = Layout.at(tmp_path)
    L.make_skeleton()
    rc = _fake_preflight(tmp_path, monkeypatch)

    template = {"material": {
        "type": mtype,
        "format": "grid",
        "file": "model.txt",
        "attenuation": {"enabled": True, "f0": 10.0, "n_units": 3},
    }}

    out = preflight.run_material_preflight(
        template=template, rc=rc, layout=L,
        inputs_h5=tmp_path / "in.h5", launcher="mpirun")

    assert out["format"] == "adios2"
    assert out["type"] == mtype
    assert {k for k in out if k.endswith("_file")} == expect_files
    # `file` pointed at the ASCII model; leaving it would contradict `format`.
    assert "file" not in out

    files = out["attenuation"]["files"]
    assert set(files) == expect_q, (
        f"Q paths must sit under attenuation.files as qinv_*; got {files}")
    assert files["qinv_kappa"].endswith("qinv_kappa.bp")
    # enabled/f0/n_units must survive alongside the new `files` entry.
    assert out["attenuation"]["n_units"] == 3


def test_material_preflight_rejects_an_unsupported_type(tmp_path: Path,
                                                        monkeypatch):
    """semsws-fwi-driver calls this unconditionally, so bad types get here.

    It does not consult `material_needs_export` -- it wants the export for its
    side effect -- so this must say what is wrong rather than raise KeyError
    from the field-set lookup.
    """
    L = Layout.at(tmp_path)
    L.make_skeleton()
    rc = _fake_preflight(tmp_path, monkeypatch)

    template = {"material": {"type": "poroelastic", "format": "grid",
                             "file": "model.txt"}}
    with pytest.raises(ValueError, match="material.type"):
        preflight.run_material_preflight(
            template=template, rc=rc, layout=L,
            inputs_h5=tmp_path / "in.h5", launcher="mpirun")


def test_material_preflight_points_an_anisotropic_solid_at_its_parameters(
        tmp_path: Path, monkeypatch):
    """One `<name>_file` per parameter, the parameterization kept and the
    input's own values dropped."""
    L = Layout.at(tmp_path)
    L.make_skeleton()
    rc = _fake_preflight(tmp_path, monkeypatch)
    template = {"simulation": {"dimension": 3},
                "material": {"type": "anisotropic_elastic", "format": "constant",
                             "parameterization": "azimuthal", "a": 3e10,
                             "c": 3e10, "f": 1e10, "l": 1e10, "n": 1e10,
                             "gc": 1e8, "rho": 2500}}
    out = preflight.run_material_preflight(
        template=template, rc=rc, layout=L,
        inputs_h5=tmp_path / "in.h5", launcher="mpirun")
    assert out["format"] == "adios2" and out["parameterization"] == "azimuthal"
    assert len([k for k in out if k.endswith("_file")]) == 22
    for name in ("a", "gc", "v1s", "rho"):
        assert name not in out
        assert out[f"{name}_file"].endswith(f"{name}.bp")


def test_material_preflight_omits_q_when_attenuation_is_off(
        tmp_path: Path, monkeypatch):
    """No `attenuation.files` when there is no Q -- the export writes none."""
    L = Layout.at(tmp_path)
    L.make_skeleton()
    rc = _fake_preflight(tmp_path, monkeypatch)

    template = {"material": {
        "type": "isotropic_elastic", "format": "grid", "file": "model.txt",
        "attenuation": {"enabled": False},
    }}
    out = preflight.run_material_preflight(
        template=template, rc=rc, layout=L,
        inputs_h5=tmp_path / "in.h5", launcher="mpirun")

    assert "files" not in out.get("attenuation", {})


def test_run_mesh_preflight_invokes_subprocess(tmp_path: Path, monkeypatch):
    L = Layout.at(tmp_path)
    L.make_skeleton()

    captured = []

    def fake_run(cmd, **kw):
        captured.append(cmd)
        # Pretend partition_mesh succeeded.
        class P:
            returncode = 0
            stdout = ""
            stderr = ""
        return P()

    fake_bin = tmp_path / "fakebin" / "partition_mesh"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    fake_semsws = fake_bin.parent / "semsws"
    fake_semsws.write_text("dummy")

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)

    rc = RunConfig.from_dict({"binary": str(fake_semsws), "ranks_per_shot": 4,
                              "scheduler": "local"})
    mesh = {"type": "internal", "size": [100.0, 100.0],
            "elements": [4, 4], "partition_method": "cartesian",
            "partition_grid": [2, 2], "max_freq": 30.0, "ppw": 5.0}
    out = preflight.run_mesh_preflight(
        mesh=mesh, dim=2, rc=rc, layout=L, launcher="mpirun",
    )
    assert out["type"] == "prepart_mfem"
    # SEMSWS expects mesh.prepart_mfem.{directory, n_parts} sub-block.
    assert out["prepart_mfem"]["n_parts"] == 4
    assert Path(out["prepart_mfem"]["directory"]) == L.shared_mesh_partitions_dir
    assert out["max_freq"] == 30.0   # carry-through metadata
    assert captured, "subprocess should have been invoked"
    cmd = captured[0]
    assert cmd[0] == "mpirun"
    # One copy of the serial tool, asked for ranks_per_shot parts.
    assert cmd[1:3] == ["-n", "1"]
    assert cmd[3] == str(fake_bin)
    assert cmd[4:6] == ["-n", "4"]


def test_launcher_local_tag_resolves_to_mpirun(tmp_path: Path, monkeypatch):
    """Regression: launcher='local' must be mapped to mpirun (or similar)
    before subprocess.run; otherwise execve fails with FileNotFoundError."""
    L = Layout.at(tmp_path)
    L.make_skeleton()
    captured = []

    def fake_run(cmd, **kw):
        captured.append(list(cmd))
        class P:
            returncode = 0; stdout = ""; stderr = ""
        return P()

    fake_bin = tmp_path / "fakebin" / "partition_mesh"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    fake_semsws = fake_bin.parent / "semsws"
    fake_semsws.write_text("dummy")
    monkeypatch.setattr(preflight.subprocess, "run", fake_run)

    rc = RunConfig.from_dict({"binary": str(fake_semsws), "ranks_per_shot": 4,
                              "scheduler": "local"})
    mesh = {"type": "internal", "size": [100.0, 100.0],
            "elements": [4, 4], "partition_method": "cartesian",
            "partition_grid": [2, 2]}
    preflight.run_mesh_preflight(
        mesh=mesh, dim=2, rc=rc, layout=L,
        launcher="local",   # logical tag, not an executable
    )
    assert captured[0][0] == "mpirun", \
        f"first arg must be a real executable, got {captured[0][0]!r}"


def test_partition_mesh_command_demands_partition_grid_for_cartesian():
    with pytest.raises(ValueError, match="partition_grid"):
        preflight._build_partition_mesh_cmd(
            mesh={"type": "internal",
                  "size": [100.0, 100.0], "elements": [4, 4],
                  "partition_method": "cartesian"},
            dim=2,
            ranks=4,
            output_dir=Path("/tmp/out"),
            binary=Path("/tmp/partition_mesh"),
        )


def test_the_partition_dimension_comes_from_the_simulation(tmp_path, monkeypatch):
    """`--dim` is the run's dimension, and there is only one place that is.

    It is `simulation.dimension`, not `mesh.dim` (which the solver's schema
    does not accept).
    """
    captured: list[list[str]] = []

    def fake_run(cmd, **kw):
        captured.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)

    fake_semsws = tmp_path / "semsws"
    fake_semsws.touch()
    (tmp_path / "partition_mesh").touch()
    L = Layout.at(tmp_path / "wd")
    rc = RunConfig.from_dict({"binary": str(fake_semsws), "ranks_per_shot": 4,
                              "scheduler": "local"})
    mesh = {"type": "internal", "origin": [0.0, 0.0, 0.0],
            "size": [100.0, 200.0, 300.0], "elements": [4, 6, 8],
            "max_freq": 30.0, "ppw": 5.0}

    preflight.run_mesh_preflight(mesh=mesh, dim=3, rc=rc, layout=L,
                                 launcher="mpirun")

    cmd = captured[0]
    assert "--dim" in cmd
    assert cmd[cmd.index("--dim") + 1] == "3"


def test_a_mesh_that_does_not_match_the_dimension_is_refused(tmp_path):
    """Three entries and `dimension: 2`, or the other way round, is a mistake."""
    with pytest.raises(ValueError, match="elements"):
        preflight._build_partition_mesh_cmd(
            mesh={"type": "internal", "size": [1.0, 1.0],
                  "elements": [4, 4, 4]},
            dim=2, ranks=4,
            output_dir=Path("/tmp/out"),
            binary=Path("/tmp/partition_mesh"),
        )
    with pytest.raises(ValueError, match="size"):
        preflight._build_partition_mesh_cmd(
            mesh={"type": "internal", "size": [1.0, 1.0],
                  "elements": [4, 4]},
            dim=3, ranks=4,
            output_dir=Path("/tmp/out"),
            binary=Path("/tmp/partition_mesh"),
        )


@pytest.mark.parametrize("ranks", [1, 4])
def test_attr_y_threshold_is_refused_as_the_solver_refuses_it(tmp_path, ranks):
    """The solver's schema has no mesh.attr_y_threshold, so it stops here, at
    any rank count, before anything runs."""
    fake_semsws = tmp_path / "semsws"
    fake_semsws.touch()
    rc = RunConfig.from_dict({"binary": str(fake_semsws), "ranks_per_shot": ranks,
                              "scheduler": "local"})
    template = {"mesh": {"type": "internal", "size": [100.0, 100.0],
                         "elements": [4, 4], "attr_y_threshold": 50.0}}
    with pytest.raises(ValueError, match="attr_y_threshold is not a key the solver"):
        preflight.prepare_mesh(template, rc, Layout.at(tmp_path / "wd"))
    cmd = preflight._build_partition_mesh_cmd(
        mesh=template["mesh"], dim=2, ranks=4,
        output_dir=Path("/tmp/out"), binary=Path("/tmp/partition_mesh"))
    assert "--attr-y-threshold" not in cmd


def test_a_box_mesh_is_partitioned_from_its_file():
    """`box_mesh` writes mesh.file; partitioning it is the external route."""
    cmd = preflight._build_partition_mesh_cmd(
        mesh={"type": "box", "file": "box.mesh", "box": {"size": [1.0]}}, dim=2, ranks=4,
        output_dir=Path("/tmp/out"), binary=Path("/tmp/partition_mesh"))
    assert cmd == ["/tmp/partition_mesh", "-n", "4", "box.mesh", "/tmp/out"]


def test_a_cubed_sphere_mesh_is_partitioned_from_its_file():
    """`sphere_mesh` writes a file; partitioning it is the external route."""
    assert preflight.mesh_needs_partition(
        {"type": "cubed_sphere", "file": "earth.mesh"}, ranks_per_shot=4) is True
    cmd = preflight._build_partition_mesh_cmd(
        mesh={"type": "cubed_sphere", "file": "earth.mesh",
              "cubed_sphere": {"domain": "ball", "n_along": 16}},
        dim=3, ranks=4,
        output_dir=Path("/tmp/out"),
        binary=Path("/tmp/partition_mesh"),
    )
    assert cmd == ["/tmp/partition_mesh", "-n", "4", "earth.mesh", "/tmp/out"]
    with pytest.raises(ValueError, match="cubed_sphere mesh requires `file`"):
        preflight._build_partition_mesh_cmd(
            mesh={"type": "cubed_sphere"}, dim=3, ranks=4,
            output_dir=Path("/tmp/out"),
            binary=Path("/tmp/partition_mesh"),
        )


def test_material_needs_export_coupled():
    """A coupled material is exported when either side reads a shared file."""
    side_c = {"type": "isotropic_acoustic", "format": "constant", "vp": 1500, "rho": 1000}
    side_g = {"type": "isotropic_elastic", "format": "grid", "file": "rock.txt"}
    side_a = {"type": "isotropic_elastic", "format": "adios2", "vp_file": "vp.bp",
              "vs_file": "vs.bp", "rho_file": "rho.bp"}
    assert preflight.material_needs_export(
        {"type": "coupled", "fluid": side_c, "solid": side_g})
    assert not preflight.material_needs_export(
        {"type": "coupled", "fluid": side_c, "solid": side_a})


def test_coupled_material_override_points_both_sides_at_parent_files(tmp_path):
    """Each side keeps its attribute and type, drops its source keys, and reads
    the parent-mesh files the coupled export writes."""
    from semsws_driver.core.preflight import coupled_material_override
    material = {
        "type": "coupled",
        "fluid": {"attribute": 1, "type": "isotropic_acoustic", "format": "grid",
                  "file": "water.txt"},
        "solid": {"attributes": [2, 3], "type": "isotropic_elastic",
                  "format": "constant", "vp": 3000, "vs": 1700, "rho": 2500},
    }
    out = coupled_material_override(material, tmp_path)
    assert out["type"] == "coupled"
    fluid, solid = out["fluid"], out["solid"]
    assert fluid["attribute"] == 1 and solid["attributes"] == [2, 3]
    assert fluid["format"] == solid["format"] == "adios2"
    assert "file" not in fluid and "vp" not in solid and "vs_file" not in fluid
    assert fluid["vp_file"] == str((tmp_path / "vp.bp").resolve())
    assert fluid["rho_file"] == str((tmp_path / "rho.bp").resolve())
    for name in ("vp", "vs", "rho"):
        assert solid[f"{name}_file"] == str((tmp_path / f"{name}.bp").resolve())
    # the input is left alone
    assert material["fluid"]["format"] == "grid"


def test_coupled_material_override_reads_the_solid_1_over_q(tmp_path):
    """An attenuating solid reads qinv_kappa / qinv_mu from the parent files
    semsws_export_model writes; an attenuating fluid is refused."""
    from semsws_driver.core.preflight import coupled_material_override
    material = {
        "type": "coupled",
        "fluid": {"attribute": 1, "type": "isotropic_acoustic", "format": "grid",
                  "file": "w.txt"},
        "solid": {"attribute": 2, "type": "isotropic_elastic", "format": "grid",
                  "file": "r.txt", "attenuation": {"enabled": True, "f0": 1.0,
                                                   "n_units": 3, "qmu": 30.0}},
    }
    solid = coupled_material_override(material, tmp_path)["solid"]
    for name in ("qinv_kappa", "qinv_mu"):
        assert solid[f"{name}_file"] == str((tmp_path / f"{name}.bp").resolve())
    assert "qmu" not in solid["attenuation"] and solid["attenuation"]["enabled"]
    material["fluid"]["attenuation"] = {"enabled": True, "f0": 1.0}
    with pytest.raises(ValueError, match="attenuating fluid"):
        coupled_material_override(material, tmp_path)


def test_anisotropic_fields_follow_the_parameterization_and_dimension():
    """The fields `semsws_export_model` writes for an anisotropic solid: its
    parameterization's names in the solver's order, density last."""
    from semsws_driver.core.preflight import material_fields
    voigt = {"type": "anisotropic_elastic", "format": "grid", "file": "m.txt"}
    assert material_fields(voigt, 2) == ("c11", "c13", "c15", "c33", "c35", "c55", "rho")
    three = material_fields(voigt, 3)
    assert len(three) == 22 and three[:3] == ("c11", "c12", "c13") and three[-2:] == ("c66", "rho")
    thomsen = dict(voigt, parameterization="thomsen")
    assert material_fields(thomsen, 2) == ("vp0", "vs0", "epsilon", "delta", "tilt", "rho")
    assert "azimuth" in material_fields(thomsen, 3)
    with pytest.raises(ValueError, match="dimension"):
        material_fields(voigt, None)
    with pytest.raises(ValueError, match="azimuthal"):
        material_fields(dict(voigt, parameterization="azimuthal"), 2)
    assert preflight.material_needs_export(voigt)


def test_coupled_material_override_points_an_anisotropic_solid_at_its_parameters(tmp_path):
    """The solid reads each parameter from the parent-mesh file of that name;
    its own values and files are dropped, its parameterization kept."""
    from semsws_driver.core.preflight import coupled_material_override
    material = {
        "type": "coupled",
        "fluid": {"attribute": 1, "type": "isotropic_acoustic", "format": "constant",
                  "vp": 1500, "rho": 1000},
        "solid": {"attribute": 2, "type": "anisotropic_elastic", "format": "constant",
                  "parameterization": "thomsen", "vp0": 3000, "vs0": 1700,
                  "epsilon": 0.1, "delta": 0.05, "tilt": 20, "rho": 2500},
    }
    with pytest.raises(ValueError, match="dimension"):
        coupled_material_override(material, tmp_path)
    solid = coupled_material_override(material, tmp_path, dim=2)["solid"]
    assert solid["parameterization"] == "thomsen" and solid["format"] == "adios2"
    for name in ("vp0", "vs0", "epsilon", "delta", "tilt", "rho"):
        assert name not in solid
        assert solid[f"{name}_file"] == str((tmp_path / f"{name}.bp").resolve())
    assert "vp_file" not in solid and "vs_file" not in solid


def test_metis_coupled_is_passed_with_the_fluids_attributes(tmp_path):
    """The solver partitions nothing on the driver's route, so a method the
    preflight drops is one the run never gets."""
    mesh = {"type": "external", "file": "m.mesh", "partition_method": "metis_coupled"}
    material = {"type": "coupled", "fluid": {"attributes": [1, 4]}, "solid": {"attribute": 2}}
    kw = dict(mesh=mesh, dim=3, ranks=4, output_dir=tmp_path, binary=Path("partition_mesh"))
    cmd = preflight._build_partition_mesh_cmd(
        fluid_attributes=preflight.fluid_attributes_of(material), **kw)
    assert cmd[cmd.index("-p") + 1] == "metis_coupled"
    assert cmd[cmd.index("--fluid-attributes") + 1] == "1,4"
    assert preflight.fluid_attributes_of({"fluid": {"attribute": 3}}) == [3]
    with pytest.raises(ValueError, match="fluid_attributes"):
        preflight._build_partition_mesh_cmd(**kw)
    # The other words are as before, and take no attributes.
    mesh["partition_method"] = "metis"
    assert "--fluid-attributes" not in preflight._build_partition_mesh_cmd(
        fluid_attributes=[1], **kw)
