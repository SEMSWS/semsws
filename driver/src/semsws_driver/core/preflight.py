# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto-preflight: runs partition_mesh and semsws_export_model once before
per-shot YAMLs are materialised, returning dict overrides that redirect
mesh:/material: at the freshly written shared directories.
"""

from __future__ import annotations

import copy
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Sequence

from .layout import Layout
from .run_config import RunConfig
from .template import dimension, render_shot_yaml

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mesh preflight
# ---------------------------------------------------------------------------

def _preflight_env(rc: RunConfig) -> dict[str, str]:
    """Build the env dict for preflight subprocesses.

    Inherits the parent environment and overlays `run.binding.extra_env`
    and `run.env`, so MPI tuning vars (e.g. OMPI_MCA_pml) reach mesh /
    material preflight invocations the same way they reach per-shot mpirun
    calls.
    """
    return {**os.environ, **rc.binding.extra_env, **rc.env}


def mesh_needs_partition(mesh: dict, ranks_per_shot: int) -> bool:
    if ranks_per_shot <= 1:
        return False
    return str(mesh.get("type", "")) != "prepart_mfem"


def fluid_attributes_of(material: dict) -> list[int]:
    """The element attributes of a coupled material's fluid; none of another's."""
    fluid = material.get("fluid") or {}
    if "attributes" in fluid:
        return [int(a) for a in fluid["attributes"]]
    return [int(fluid["attribute"])] if "attribute" in fluid else []


def _resolve_launcher_executable(launcher: str) -> str:
    """Map a `RunConfig.effective_launcher()` tag to an actual executable."""
    return {"local": "mpirun"}.get(launcher, launcher)


def _resolve_companion_binary(semsws_binary: Path, name: str) -> Path:
    sibling = semsws_binary.resolve().parent / name
    if not sibling.exists():
        which = shutil.which(name)
        if which is not None:
            return Path(which)
        raise FileNotFoundError(
            f"{name} not found next to {semsws_binary}; rebuild SEMSWS or "
            f"add {name} to PATH"
        )
    return sibling


def _partition_method(mesh: dict) -> Optional[str]:
    """`mesh.partition_method`, the solver's key. The older `mesh.partition`
    is still read, as the solver reads a renamed key of its own."""
    if "partition" not in mesh:
        return mesh.get("partition_method")
    if "partition_method" in mesh:
        raise ValueError("mesh.partition is the old name of mesh.partition_method "
                         "and both are given; keep mesh.partition_method")
    log.warning("mesh.partition is now mesh.partition_method; the old name is still read")
    return mesh["partition"]


def _partition_args(mesh: dict, dim: int,
                    fluid_attributes: Optional[Sequence[int]]) -> list[str]:
    """`mesh.partition_method` and what it needs, as partition_mesh takes them:
    the partition the solver would make of this `mesh:` itself."""
    method = _partition_method(mesh)
    if not method:
        return []
    args = ["-p", str(method)]
    if method == "cartesian":
        grid = mesh.get("partition_grid") or []
        if len(grid) < dim:
            raise ValueError(
                f"mesh.partition_method='cartesian' needs a partition_grid entry for "
                f"each of the {dim} dimensions (got {list(grid)})")
        # The solver reads this many of them and no more.
        args += ["-g", ",".join(str(int(n)) for n in grid[:dim])]
    if method == "metis_coupled":
        if not fluid_attributes:
            raise ValueError(
                "mesh.partition_method='metis_coupled' needs the fluid's element "
                "attributes (material.fluid.attribute); pass fluid_attributes")
        args += ["--fluid-attributes", ",".join(str(int(a)) for a in fluid_attributes)]
    return args


def _build_partition_mesh_cmd(
    *, mesh: dict, dim: int, ranks: int, output_dir: Path, binary: Path,
    fluid_attributes: Optional[Sequence[int]] = None,
) -> list[str]:
    cmd: list[str] = [str(binary), "-n", str(ranks),
                      *_partition_args(mesh, dim, fluid_attributes)]
    mtype = str(mesh.get("type", ""))
    if mtype == "internal":
        # From `simulation.dimension`, which is where the solver reads it.
        for key in ("size", "elements", "origin"):
            value = mesh.get(key)
            if value is not None and len(value) != dim:
                raise ValueError(
                    f"internal mesh.{key} has {len(value)} entries and "
                    f"simulation.dimension is {dim}"
                )
        cmd += ["--internal", "--dim", str(int(dim))]
        origin = mesh.get("origin")
        if origin and any(float(x) != 0.0 for x in origin):
            cmd += ["--origin", ",".join(repr(float(x)) for x in origin)]
        size = mesh.get("size")
        if not size:
            raise ValueError("internal mesh requires `size`")
        cmd += ["--size", ",".join(repr(float(x)) for x in size)]
        elements = mesh.get("elements")
        if not elements:
            raise ValueError("internal mesh requires `elements`")
        cmd += ["--elements", ",".join(str(int(x)) for x in elements)]
        cmd += [str(output_dir)]
    elif mtype in ("external", "cubed_sphere", "box"):
        # A cubed-sphere mesh is a file `sphere_mesh` wrote and a box one a file
        # `box_mesh` did, and either partitions like any other; partition_mesh
        # carries a `.plan` record beside it into the partition directory,
        # which is where the solver then reads it.
        if not mesh.get("file"):
            raise ValueError(f"{mtype} mesh requires `file`")
        cmd += [str(mesh["file"]), str(output_dir)]
    else:
        raise ValueError(
            f"unsupported mesh.type for partition preflight: {mtype!r}"
        )
    return cmd


def run_mesh_preflight(
    *,
    mesh: dict,
    dim: int,
    rc: RunConfig,
    layout: Layout,
    launcher: str = "mpirun",
    fluid_attributes: Optional[Sequence[int]] = None,
) -> dict:
    """Run partition_mesh and return a `mesh:` dict pointing at the shared
    partition directory. `fluid_attributes` is what
    `partition_method: metis_coupled` partitions by (`fluid_attributes_of`)."""
    output_dir = layout.shared_mesh_partitions_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    pm_bin = _resolve_companion_binary(rc.binary, "partition_mesh")
    launcher_exe = _resolve_launcher_executable(launcher)
    # One process. partition_mesh is serial -- it never initialises MPI -- so
    # launching it on `ranks_per_shot` ranks started that many copies, each
    # loading or building the whole mesh and writing every part over the
    # others. The part count is its own `-n`, below.
    cmd = [launcher_exe, "-n", "1"] + _build_partition_mesh_cmd(
        mesh=mesh, dim=dim, ranks=rc.ranks_per_shot,
        output_dir=output_dir, binary=pm_bin,
        fluid_attributes=fluid_attributes,
    )
    log.info("[mesh-preflight] %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(layout.workdir),
                          env=_preflight_env(rc),
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        log.error("[mesh-preflight] stdout:\n%s", proc.stdout)
        log.error("[mesh-preflight] stderr:\n%s", proc.stderr)
        raise RuntimeError(
            f"partition_mesh preflight failed (rc={proc.returncode})")
    if proc.stdout.strip():
        log.info("[mesh-preflight] %s", proc.stdout.strip())

    return {
        "type": "prepart_mfem",
        "prepart_mfem": {
            "directory": str(output_dir),
            "n_parts": int(rc.ranks_per_shot),
        },
        # Carry forward optional metadata that downstream cares about.
        # `model` and `ellipticity` too: stated, they are checked against the
        # mesh's record, and dropping them would skip that check.
        **{k: mesh[k] for k in ("max_freq", "ppw", "model", "ellipticity")
           if k in mesh},
    }


def _check_prepart(mesh: dict, ranks: int) -> None:
    """The solver stops on this too, once per shot."""
    if mesh.get("type") != "prepart_mfem":
        return
    prepart = mesh.get("prepart_mfem") or {}
    n_parts = prepart.get("n_parts", prepart.get("nparts"))
    if n_parts is not None and int(n_parts) != int(ranks):
        raise ValueError(f"mesh.prepart_mfem.n_parts ({n_parts}) != "
                         f"run.ranks_per_shot ({ranks}); make them equal")


def _refuse_attr_y_threshold(mesh: dict) -> None:
    """The solver has no `mesh.attr_y_threshold` and refuses it as an unknown
    key, so it is refused here too. The split is partition_mesh's own
    `--attr-y-threshold`, into a `prepart_mfem` mesh."""
    if "attr_y_threshold" in mesh:
        raise ValueError(
            "mesh.attr_y_threshold is not a key the solver accepts; split the "
            "mesh into attributes with `partition_mesh --internal "
            "--attr-y-threshold <h>` (attribute 1 at or above the height h, 2 "
            "below) and read the result as mesh.type: prepart_mfem")


def prepare_mesh(template: dict, rc: RunConfig, layout: Layout) -> Optional[dict]:
    """The `mesh:` block every shot reads in place of the template's: the
    shared partition, made here, when the ranks need one; None when they
    read the template's own."""
    mesh = template.get("mesh") or {}
    _refuse_attr_y_threshold(mesh)
    if not mesh_needs_partition(mesh, rc.ranks_per_shot):
        _check_prepart(mesh, rc.ranks_per_shot)
        return None
    layout.shared_mesh_dir.mkdir(parents=True, exist_ok=True)
    return run_mesh_preflight(
        mesh=mesh, dim=dimension(template), rc=rc, layout=layout,
        launcher=rc.effective_launcher(),
        fluid_attributes=fluid_attributes_of(template.get("material") or {}))


# ---------------------------------------------------------------------------
# Material preflight
# ---------------------------------------------------------------------------

# Formats whose data sits in a file every shot would otherwise read at once.
# `constant` has nothing to read; `adios2` is already the shared form.
_EXPORTABLE_FORMATS = ("grid", "by_attribute", "by_attribute_mixed")

# What semsws_export_model writes, per material type. Fully determined by the
# type and by whether attenuation is on -- there is nothing else to ask.
_EXPORT_FIELDS = {
    "isotropic_acoustic": ("vp", "rho"),
    "isotropic_elastic": ("vp", "vs", "rho"),
    # Named by `material.parameterization` and the dimension; see
    # `anisotropic_parameters`.
    "anisotropic_elastic": None,
}

# The anisotropic solid's parameters, in the order the solver reads and
# `semsws_export_model` writes them (`AnisotropicParameterNames` in
# include/common/AnisotropicModuli.hpp, which this mirrors; density is last).
# The ctest anisotropic_parameter_names_match_driver holds the two together.
_VOIGT_2D = ("c11", "c13", "c15", "c33", "c35", "c55")
_VOIGT_3D = tuple(f"c{i}{j}" for i in range(1, 7) for j in range(i, 7))
_ANISOTROPIC_PARAMETERS = {
    ("voigt", 2): _VOIGT_2D,
    ("voigt", 3): _VOIGT_3D,
    ("thomsen", 2): ("vp0", "vs0", "epsilon", "delta", "tilt"),
    ("thomsen", 3): ("vp0", "vs0", "epsilon", "delta", "gamma", "tilt",
                     "azimuth"),
    ("azimuthal", 3): ("a", "c", "f", "l", "n", "bc", "bs", "gc", "gs", "hc",
                       "hs", "ec", "es", "p1c", "p1s", "p3c", "p3s", "t1c",
                       "t1s", "v1c", "v1s"),
}
#: Every name an anisotropic parameterization may give a model field.
ANISOTROPIC_PARAMETER_NAMES = frozenset(
    n for names in _ANISOTROPIC_PARAMETERS.values() for n in names)


def anisotropic_parameters(material: dict, dim: int | None) -> tuple[str, ...]:
    """The fields an anisotropic solid's model is held in, density last.

    `material` is the solid's own block. The parameterization defaults to
    `voigt`, as in the solver; the Voigt names depend on the dimension, so a
    caller without one is refused rather than guessed for.
    """
    param = str(material.get("parameterization", "voigt"))
    if dim is None:
        raise ValueError(
            "an anisotropic solid's model fields depend on "
            "simulation.dimension; pass dim")
    names = _ANISOTROPIC_PARAMETERS.get((param, int(dim)))
    if names is None:
        raise ValueError(
            f"material.parameterization={param!r} is not available in "
            f"{dim}D")
    return names + ("rho",)


def material_fields(material: dict, dim: int | None = None) -> tuple[str, ...]:
    """What `semsws_export_model` writes for one single-material block."""
    mtype = str(material.get("type", ""))
    if mtype == "anisotropic_elastic":
        return anisotropic_parameters(material, dim)
    return _EXPORT_FIELDS[mtype]
_EXPORT_Q_FIELDS = {
    "isotropic_acoustic": ("qinv_kappa",),
    "isotropic_elastic": ("qinv_kappa", "qinv_mu"),
    # the 1/Q of the nearest isotropic medium it relaxes through
    "anisotropic_elastic": ("qinv_kappa", "qinv_mu"),
}


# A coupled material carries one block per side, each the solver's own
# single-material shape; the export writes the two sides into one vp / vs / rho
# over the parent mesh (vs zero in the water), and each side reads its own
# elements back out of those files.
_COUPLED_SIDE_FIELDS = {"fluid": ("vp", "rho"), "solid": ("vp", "vs", "rho")}
# Keys that name where a side's values come from in its input format, and so
# do not survive the switch to adios2.
_SOURCE_KEYS = ("file", "vp", "vs", "rho", "model", "ellipticity", "crust1",
                "vp_file", "vs_file", "rho_file", "qinv_kappa_file",
                "qinv_mu_file")


def _source_keys(block: dict) -> list[str]:
    """`_SOURCE_KEYS`, plus an anisotropic block's parameter values and
    files (`c11`, `epsilon_file`, ...)."""
    keys = list(_SOURCE_KEYS)
    for k in block:
        base = k[:-len("_file")] if k.endswith("_file") else k
        if base in ANISOTROPIC_PARAMETER_NAMES:
            keys.append(k)
    return keys


def _side_fields(side: str, block: dict, dim: int | None) -> tuple[str, ...]:
    if block.get("type") == "anisotropic_elastic":
        return anisotropic_parameters(block, dim)
    return _COUPLED_SIDE_FIELDS[side]


def material_needs_export(material: dict) -> bool:
    """Read the same keys the solver reads: `type` and `format` (one
    `format` for the whole material)."""
    if str(material.get("type", "")) == "coupled":
        return any(str((material.get(side) or {}).get("format", ""))
                   in _EXPORTABLE_FORMATS for side in _COUPLED_SIDE_FIELDS)
    if str(material.get("type", "")) not in _EXPORT_FIELDS:
        return False
    return str(material.get("format", "")) in _EXPORTABLE_FORMATS


def _write_preflight_yaml(
    *,
    template: dict,
    layout: Layout,
    inputs_h5: Path,
    mesh_override: Optional[dict] = None,
    shot_id_for_preflight: int = 0,
) -> Path:
    """Write a self-contained YAML for the export tool. The tool ignores
    sources/receivers/output, but the validator demands them, so we emit
    a reasonable shot YAML."""
    out = layout.shared_model_dir / "preflight.yaml"
    return render_shot_yaml(
        template=template, shot_id=shot_id_for_preflight,
        inputs_h5=inputs_h5, out_path=out, mesh_override=mesh_override,
        output_directory=layout.shared_model_dir,
    )


def run_material_preflight(
    *,
    template: dict,
    rc: RunConfig,
    layout: Layout,
    inputs_h5: Path,
    launcher: str = "mpirun",
    mesh_override: Optional[dict] = None,
) -> dict:
    """Run semsws_export_model and return a material override dict pointing
    at the shared BP directory.

    `mesh_override` is the shots' (`prepare_mesh`). A .bp model holds each
    rank's elements in that rank's order, so the export has to be on the
    partition the shots read it on."""
    bp_dir = layout.shared_model_bp_dir
    bp_dir.mkdir(parents=True, exist_ok=True)

    yaml_path = _write_preflight_yaml(
        template=template, layout=layout, inputs_h5=inputs_h5,
        mesh_override=mesh_override,
    )
    export_bin = _resolve_companion_binary(rc.binary, "semsws_export_model")
    launcher_exe = _resolve_launcher_executable(launcher)
    cmd = [launcher_exe, "-n", str(rc.ranks_per_shot),
           str(export_bin),
           "-config", str(yaml_path),
           "-out", str(bp_dir)]
    log.info("[material-preflight] %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(layout.shared_model_dir),
                          env=_preflight_env(rc),
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        log.error("[material-preflight] stdout:\n%s", proc.stdout)
        log.error("[material-preflight] stderr:\n%s", proc.stderr)
        raise RuntimeError(
            f"semsws_export_model preflight failed (rc={proc.returncode})")
    if proc.stdout.strip():
        log.info("[material-preflight] %s", proc.stdout.strip())

    return material_override(
        template.get("material", {}), bp_dir,
        dim=(template.get("simulation") or {}).get("dimension"))


def material_override(material: dict, bp_dir: Path, *, dim: int | None = None) -> dict:
    """`material` pointed at model files in `bp_dir`, the ones
    `semsws_export_model` writes: the same block the solver reads, with
    `format: adios2`, the parameter paths as `*_file` and, attenuating, the
    1/Q paths under `attenuation.files`. Which files there are follows from
    the type and from attenuation, exactly as it does in the export tool.
    An anisotropic medium needs `dim` to name its parameters."""
    mtype = str(material.get("type", ""))
    if mtype == "coupled":
        return coupled_material_override(material, bp_dir, dim=dim)
    if mtype not in _EXPORT_FIELDS:
        raise ValueError(
            f"material preflight does not support material.type={mtype!r} "
            f"(supported: {', '.join(sorted(_EXPORT_FIELDS))}); "
            f"semsws_export_model writes no model for it"
        )
    dropped = set(_source_keys(material)) - set(_SOURCE_KEYS)
    out: dict = {k: copy.deepcopy(v) for k, v in material.items()
                 if k not in ("file", "vp", "vs", "rho") and k not in dropped}
    out["format"] = "adios2"
    bp_dir = Path(bp_dir).resolve()
    for name in material_fields(material, dim):
        out[f"{name}_file"] = str(bp_dir / f"{name}.bp")

    # qinv_kappa.bp / qinv_mu.bp hold 1/Q, not Q; the keys say so because the
    # contents changed with them. See Q_PARAMETERISATION.md in the solver repo.
    atten = dict(material.get("attenuation") or {})
    if atten.get("enabled"):
        # Scalar Q belongs to `format: constant`; the solver rejects it
        # alongside `format: adios2`, where Q comes from the files.
        atten.pop("qkappa", None)
        atten.pop("qmu", None)
        atten["files"] = {name: str(bp_dir / f"{name}.bp")
                          for name in _EXPORT_Q_FIELDS[mtype]}
        out["attenuation"] = atten
    return out


def coupled_material_override(material: dict, bp_dir: Path, *,
                              dim: int | None = None) -> dict:
    """A coupled material pointed at parent-mesh model files.

    Each side keeps its attribute(s), its type and anything else it said, and
    reads `format: adios2` from `bp_dir/{vp,vs,rho}.bp` -- the files
    `semsws_export_model` writes for a coupled model, one field per parameter
    over the whole parent mesh. The solver takes each side's elements out of
    them (`CoupledSimulationFacade`). An attenuating solid reads its 1/Q from
    `bp_dir/qinv_{kappa,mu}.bp` as well, which `semsws_export_model` writes for
    it; an attenuating fluid is refused, as the solver refuses it. An
    anisotropic solid reads its parameters from `bp_dir/<name>.bp`, and
    needs `dim` to name them.
    """
    out = copy.deepcopy(material)
    for side in _COUPLED_SIDE_FIELDS:
        block = dict(out.get(side) or {})
        fields = _side_fields(side, block, dim)
        atten = dict(block.get("attenuation") or {})
        if atten.get("enabled"):
            if side == "fluid":
                raise ValueError(
                    "material.fluid: an attenuating fluid is not supported in a "
                    "coupled model (the solver carries Q in the solid only)")
            # Scalar Q belongs to `format: constant`; under adios2 the 1/Q
            # comes from the files.
            atten.pop("qkappa", None)
            atten.pop("qmu", None)
            block["attenuation"] = atten
        for key in _source_keys(block):
            block.pop(key, None)
        block["format"] = "adios2"
        q = ("qinv_kappa", "qinv_mu") if atten.get("enabled") else ()
        for name in tuple(fields) + q:
            block[f"{name}_file"] = str((Path(bp_dir) / f"{name}.bp").resolve())
        out[side] = block
    return out


def run_placement(
    *,
    template: dict,
    rc: RunConfig,
    layout: Layout,
    inputs_h5: Path,
    out: Path,
    launcher: str = "mpirun",
    mesh_override: Optional[dict] = None,
    material_override: Optional[dict] = None,
) -> Path:
    """Place an observation description on the campaign's mesh, once, with
    make_observation: the file every shot reads. Only the config's simulation,
    mesh and material are read."""
    yaml_path = layout.shared_model_dir / "placement.yaml"
    layout.shared_model_dir.mkdir(parents=True, exist_ok=True)
    render_shot_yaml(template=template, shot_id=0, inputs_h5=inputs_h5, out_path=yaml_path,
                     mesh_override=mesh_override, material_override=material_override,
                     output_directory=layout.shared_model_dir)
    tool = _resolve_companion_binary(rc.binary, "make_observation")
    cmd = [_resolve_launcher_executable(launcher), "-n", "1", str(tool),
           "--config", str(yaml_path), "--in", str(inputs_h5), "--out", str(out)]
    log.info("[placement] %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(layout.shared_model_dir), env=_preflight_env(rc),
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        log.error("[placement] stdout:\n%s", proc.stdout)
        log.error("[placement] stderr:\n%s", proc.stderr)
        raise RuntimeError(f"make_observation failed (rc={proc.returncode})")
    return out
