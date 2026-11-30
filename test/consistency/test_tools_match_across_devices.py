# SPDX-License-Identifier: GPL-3.0-or-later
"""Every C++ tool, run twice on the same input, once per device.

The finite-difference tests cover the solver's kernels on a device. Nothing
covered the tools that sit between the iterations -- the smoothing, the mask,
the preconditioner, the model update, the L-BFGS direction -- and the driver
now hands them the run's device rather than leaving them on the CPU, so on a
GPU run every one of them is doing arithmetic that had never been checked
there.

A tool that is wrong on a device is not loud about it. The FWI loop still
completes, every shot still runs, and the misfit simply stops falling: the
gradient is right and the direction built from it is not. That is what this
looks for, by running each tool on the CPU and on the device with byte-equal
inputs and comparing what comes out.

Runs only when the suite is given a device (`--device cuda`), since on the CPU
the two runs would be the same run.
"""

from __future__ import annotations

import subprocess

import pytest

from sem_tools import tool_path as _tool
from test_acoustic_kernel_fd import (  # noqa: E402
    GRID_D, GRID_N, SHOT_ID, _dots, _launch, _write_bundle, _write_grid_model,
)
from test_lbfgs_metric import _inversion  # noqa: E402
from conftest import sim_timeout  # noqa: E402


# What the two runs are allowed to differ by, as a fraction of the field's own
# norm. Not zero: a reduction and a smoothing sweep visit their terms in a
# different order on a device, and in single precision that is visible in the
# last couple of digits. It is nowhere near what a real defect costs -- a
# dropped term, a field left on the host, a mask applied to the wrong DOFs all
# land at O(1) -- so the number only has to be small, not tight.
RTOL = {"single": 1e-4, "double": 1e-9}

# Two tools are allowed more, and for one reason: they do not compute their
# answer, they converge to it.
#
# smooth_kernel solves (M + sigma^2 K) u = M g with CG under an algebraic
# multigrid preconditioner. Hypre builds its coarse grids differently on a
# device -- different coarsening, different smoothers -- so the iterates take
# a different path and stop at a different point on the same tolerance. The
# answers are both solutions of the same system to the same residual; they are
# not the same vector, and no amount of care makes them one. Measured on the
# Earth Simulator at 2.5e-4 once the field reached the solver intact, against
# 64 when it did not, so the number still separates a working device path from
# a broken one by five orders.
LOOSER = {"smooth_kernel": 2e-3}


def _rel_l2_difference(a, b, cfg, executable, mpi_cmd, tmp):
    """||a - b|| / ||a||, through field_dot rather than a differencing chain.

    <a-b, a-b> = <a,a> - 2<a,b> + <b,b>, so three dots answer it without
    putting scale_field and sum_kernels -- themselves under test here -- in
    the path of the measurement.
    """
    def dot(x, y, tag):
        out = tmp / f"dot_{tag}.txt"
        _launch(_tool(executable, "field_dot"),
                ["--a", str(x), "--b", str(y), "--config", str(cfg),
                 "--output", str(out), "--device", "cpu"], mpi_cmd, 1)
        return _dots(out)["DOT"]

    aa = dot(a, a, "aa")
    bb = dot(b, b, "bb")
    ab = dot(a, b, "ab")
    if aa <= 0.0:
        pytest.fail(f"the reference output {a.name} is identically zero")
    return (max(aa - 2.0 * ab + bb, 0.0) ** 0.5) / (aa ** 0.5)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory, executable, mpi_cmd):
    """A kernel and a model to feed the tools, made once and on the CPU.

    Both runs have to start from the same bytes, or the comparison is between
    two different inputs rather than two devices.
    """
    tmp = tmp_path_factory.mktemp("tool_devices")
    bundle = tmp / "bundle.h5"
    _write_bundle(bundle)
    model = tmp / "m0.txt"
    _write_grid_model(model)
    d = tmp / "run"
    d.mkdir()
    kernel, vp, cfg = _inversion(d, bundle, model, executable, mpi_cmd, "cpu")
    hessian = kernel.parent / f"hessian_vp_src{SHOT_ID:03d}.bp"
    return dict(tmp=tmp, kernel=kernel, model=vp, cfg=cfg,
                hessian=hessian if hessian.exists() else None)


def _cases(inputs, out_dir, device):
    """(name, argv) for each tool, with its output under `out_dir`."""
    k, m, cfg = inputs["kernel"], inputs["model"], inputs["cfg"]
    d = ["--device", device]
    hess = inputs["hessian"]

    def o(name):
        return str(out_dir / f"{name}.bp")

    return [
        ("smooth_kernel",
         ["--config", str(cfg), "--input", str(k), "--output", o("smooth"),
          "--alpha", "150.0", "--constant"] + d),
        ("mask",
         ["--config", str(cfg), "--input", str(k), "--output", o("mask")] + d),
        ("scale_field",
         ["--input", str(k), "--output", o("scale"), "--scale", "-2.5"] + d),
        ("scale_field_by_field",
         ["--input", str(k), "--output", o("scale_by"), "--by-field", str(m)]
         + d),
        ("sum_kernels",
         ["--config", str(cfg), "--inputs", f"{k},{k}",
          "--output", o("sum")] + d),
    ] + ([
        # Only when the run left one: the pseudo-Hessian is written per shot
        # and the tool refuses without it.
        ("precondition_gradient",
         ["--config", str(cfg), "--gradient", str(k), "--hessian", str(hess),
          "--output", o("precond")] + d),
    ] if hess else []) + [
        ("update_model",
         ["--config", str(cfg), "--model", str(m), "--gradient", str(k),
          "--output", o("update"), "--lr", "10.0"] + d),
    ]


def test_each_tool_gives_the_same_answer_on_both_devices(
        inputs, executable, mpi_cmd, device_type, solver_precision):
    """Same bytes in, same numbers out, whichever device did the arithmetic."""
    if device_type == "cpu":
        pytest.skip("both runs would be the same run; pass --device cuda")

    tmp = inputs["tmp"]
    cpu_dir = tmp / "out_cpu"; cpu_dir.mkdir(exist_ok=True)
    dev_dir = tmp / "out_dev"; dev_dir.mkdir(exist_ok=True)

    base_tol = RTOL[solver_precision]
    ran: list[str] = []
    off: list[str] = []

    for (name, cpu_argv), (_, dev_argv) in zip(_cases(inputs, cpu_dir, "cpu"),
                                               _cases(inputs, dev_dir,
                                                      device_type)):
        exe = _tool(executable, name.split("_by_field")[0])
        # Kept, because a tool that disagrees across devices has usually said
        # what it did: the smoother prints the width it used and its solver
        # prints its iterations, and one of the two runs having done something
        # different is visible there long before it is visible in a norm.
        logs = {}
        for tag, argv in (("cpu", cpu_argv), (device_type, dev_argv)):
            r = subprocess.run([mpi_cmd, "-np", "1", str(exe)] + argv,
                               capture_output=True, text=True, timeout=sim_timeout(900))
            if r.returncode != 0:
                pytest.fail(f"{name} on {tag} failed:\n{r.stdout[-2000:]}\n"
                            f"{r.stderr[-2000:]}")
            logs[tag] = (r.stdout + r.stderr).strip().splitlines()

        a = cpu_dir / f"{cpu_argv[cpu_argv.index('--output') + 1].split('/')[-1]}"
        b = dev_dir / a.name
        rel = _rel_l2_difference(a, b, inputs["cfg"], executable, mpi_cmd, tmp)
        tol = max(base_tol, LOOSER.get(name, 0.0))
        ran.append(f"{name}={rel:.3e}")
        if not (rel < tol):
            # The two runs' own accounts of themselves, only for the tools
            # that disagree, and only the lines that differ.
            a, b = logs["cpu"], logs[device_type]
            only_a = [ln for ln in a if ln not in b]
            only_b = [ln for ln in b if ln not in a]
            # Capped per side rather than over the pair: listing one side's
            # unique lines first and then truncating showed only that side,
            # which is the half that was already understood.
            diff = [f"      cpu: {ln}" for ln in only_a[:10]] \
                 + [f"      {device_type}: {ln}" for ln in only_b[:10]]
            off.append(f"{name}: {rel:.3e}  "
                       f"({len(only_a)} cpu-only, {len(only_b)} "
                       f"{device_type}-only log lines)\n" + "\n".join(diff))

    assert ran, "no tool ran; the case table produced nothing"
    # Every tool's number goes in the message, not only the failing ones, and
    # in the message rather than through print: under xdist the workers'
    # stdout does not reach the log, so a printed table is a table nobody
    # reads. What the near misses came to is the useful part of a failure.
    assert not off, (
        f"{len(off)} of {len(ran)} tools disagree between cpu and "
        f"{device_type}: " + ", ".join(off)
        + "\n  all: " + "  ".join(ran)
    )
