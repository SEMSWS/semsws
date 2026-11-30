# SPDX-License-Identifier: GPL-3.0-or-later
"""`field_raw --batch`: many dumps and loads in one launch.

A launch costs seconds -- the process, the mesh, the space -- for
milliseconds of work, and the driver's Gauss-Newton CG made several a field
at every step (sum the per-shot kernels, dump them, load a perturbation, ...).
`--batch` runs a list of them on the mesh loaded once. Each job has to give
what the single-mode launch gives: a dump of one file the same values, a dump
of several their sum, a load the same .bp, the measure the same weights.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import sim_timeout
from sem_tools import tool_path as _tool
from test_log_space_tools import Fields, _launch, M0  # noqa: E402


def _raw(path: Path) -> np.ndarray:
    b = path.read_bytes()
    assert b[:8] == b"SEMRAW1\0"
    nprocs, ncomp, ndof, _ = struct.unpack("<4q", b[8:40])
    return np.frombuffer(b[40 + 8 * nprocs:], "<f8").reshape(ncomp, ndof).copy()


@pytest.fixture
def fields(tmp_path, executable, mpi_cmd, np_procs) -> Fields:
    return Fields(tmp_path, executable, mpi_cmd, np_procs)


def test_a_batch_does_what_single_launches_do(fields, tmp_path):
    f = fields
    a, b = f.uniform(2.0 * M0), f.uniform(0.5 * M0)
    single = {"a": tmp_path / "a1.raw", "w": tmp_path / "w1.raw", "x": tmp_path / "x1.raw"}
    tool = _tool(f.exe, "field_raw")
    _launch(tool, ["--config", f.cfg, "--dump", a, "--out", single["a"]], f.mpi, f.np)
    _launch(tool, ["--config", f.cfg, "--measure", "--out", single["w"]], f.mpi, f.np)
    _launch(tool, ["--config", f.cfg, "--coords", "--out", single["x"]], f.mpi, f.np)

    jobs = tmp_path / "jobs.txt"
    jobs.write_text("\n".join([
        "# one launch",
        f"dump {tmp_path / 'a2.raw'} {a}",
        f"dump {tmp_path / 'ab.raw'} {a} {b}",
        f"measure {tmp_path / 'w2.raw'}",
        "",
        f"coords {tmp_path / 'x2.raw'}",
        f"load {tmp_path / 'a_back.bp'} {single['a']} {a}",
    ]) + "\n")
    _launch(tool, ["--config", f.cfg, "--batch", jobs], f.mpi, f.np)

    assert np.array_equal(_raw(tmp_path / "a2.raw"), _raw(single["a"]))
    assert np.array_equal(_raw(tmp_path / "w2.raw"), _raw(single["w"]))
    assert np.array_equal(_raw(tmp_path / "x2.raw"), _raw(single["x"]))
    ab = _raw(tmp_path / "ab.raw")[0]
    assert np.allclose(ab, 2.5 * M0, rtol=1e-6), (ab.min(), ab.max())
    # dump -> load through the same template is the file again
    assert np.array_equal(f.values(tmp_path / "a_back.bp"), f.values(a))


def test_a_bad_batch_line_is_refused(fields, tmp_path):
    from test_log_space_tools import _run
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("dump only_an_output.raw\n")
    res = _run(fields.exe, fields.np, "field_raw", ["--config", fields.cfg, "--batch", jobs])
    assert res.returncode != 0
    assert "cannot read" in res.stderr + res.stdout


def test_smooth_kernel_smooths_several_fields_in_one_launch(fields, tmp_path):
    """Each --input/--output pair of one launch is the launch of that pair
    alone: the same widths, the same operator, the same file."""
    f = fields
    a, b = f.uniform(2.0 * M0), f.zero_right
    tool = _tool(f.exe, "smooth_kernel")
    common = ["--config", f.cfg, "--constant", "--alpha", "300"]
    _launch(tool, common + ["--input", a, "--output", tmp_path / "sa1.bp"], f.mpi, f.np)
    _launch(tool, common + ["--input", b, "--output", tmp_path / "sb1.bp"], f.mpi, f.np)
    _launch(tool, common + ["--input", a, "--output", tmp_path / "sa2.bp",
                            "--input", b, "--output", tmp_path / "sb2.bp"], f.mpi, f.np)
    for one, two in (("sa1", "sa2"), ("sb1", "sb2")):
        assert np.array_equal(f.values(tmp_path / f"{one}.bp"),
                              f.values(tmp_path / f"{two}.bp")), one
    # and the step one is smoothed: it is not the input
    assert not np.array_equal(f.values(tmp_path / "sb2.bp"), f.values(b))


def _bp_route(f, tool, ops, field: Path, tmp: Path, tag: str) -> np.ndarray:
    """What the FWI driver did before smooth_kernel read raw files: a field
    from numpy loaded into a .bp, smoothed, dumped back."""
    raw_in = tmp / f"{tag}_in.raw"
    _launch(_tool(f.exe, "field_raw"), ["--config", f.cfg, "--dump", field,
                                        "--out", raw_in], f.mpi, f.np)
    _launch(_tool(f.exe, "field_raw"), ["--config", f.cfg, "--load", raw_in,
                                        "--like", field, "--out", tmp / f"{tag}_in.bp"],
            f.mpi, f.np)
    _launch(tool, ops + ["--input", tmp / f"{tag}_in.bp", "--output",
                         tmp / f"{tag}_out.bp"], f.mpi, f.np)
    _launch(_tool(f.exe, "field_raw"), ["--config", f.cfg, "--dump", tmp / f"{tag}_out.bp",
                                        "--out", tmp / f"{tag}_out.raw"], f.mpi, f.np)
    return _raw(tmp / f"{tag}_out.raw")


@pytest.mark.parametrize("freeze", [[], ["--freeze-attr", "2"]])
def test_a_raw_pair_smooths_to_what_the_bp_route_gives(fields, tmp_path, freeze):
    """A .raw pair skips the field_raw launch on either side of a smoothing,
    and must not move a value: the same casts, the same operator."""
    f = fields
    tool = _tool(f.exe, "smooth_kernel")
    ops = ["--config", f.cfg, "--constant", "--alpha", "300", *freeze]
    want = _bp_route(f, tool, ops, f.zero_right, tmp_path, "bp")
    _launch(tool, ops + ["--input", tmp_path / "bp_in.raw",
                         "--output", tmp_path / "direct.raw"], f.mpi, f.np)
    assert np.array_equal(_raw(tmp_path / "direct.raw"), want)
    assert not np.array_equal(want, _raw(tmp_path / "bp_in.raw"))


def test_a_mixed_pair_is_refused(fields, tmp_path):
    from test_log_space_tools import _run
    res = _run(fields.exe, fields.np, "smooth_kernel",
               ["--config", fields.cfg, "--constant", "--alpha", "300",
                "--input", fields.zero_right, "--output", tmp_path / "out.raw"])
    assert res.returncode != 0
    assert ".raw in and out" in res.stderr + res.stdout


def _serve(f, ops, where: Path) -> subprocess.Popen:
    from conftest import launcher_argv
    return subprocess.Popen(
        launcher_argv(f.np) + [str(_tool(f.exe, "smooth_kernel"))]
        + [str(a) for a in ops] + ["--serve", str(where)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _request(where: Path, n: int, text: str, proc: subprocess.Popen) -> None:
    (where / f"{n}.jobs.tmp").write_text(text)
    (where / f"{n}.jobs.tmp").rename(where / f"{n}.jobs")
    t0 = time.monotonic()
    while not (where / f"{n}.done").exists():
        assert proc.poll() is None, proc.communicate()[0][-3000:]
        assert time.monotonic() - t0 < 300, "the server did not answer"
        time.sleep(0.01)


def test_a_server_smooths_each_request_as_a_launch_does(fields, tmp_path):
    """`--serve` builds the operator once and answers request after request;
    each answer is what a launch of its own writes."""
    f = fields
    ops = ["--config", f.cfg, "--constant", "--alpha", "300", "--freeze-attr", "2"]
    want = _bp_route(f, _tool(f.exe, "smooth_kernel"), ops, f.zero_right, tmp_path, "bp")
    where = tmp_path / "serve"
    where.mkdir()
    proc = _serve(f, ops, where)
    try:
        _request(where, 1, f"{tmp_path / 'bp_in.raw'} {tmp_path / 's1.raw'}\n", proc)
        # a later request, two pairs, the first of them smoothed again
        _request(where, 2, f"{tmp_path / 's1.raw'} {tmp_path / 's2.raw'}\n"
                           f"{tmp_path / 'bp_in.raw'} {tmp_path / 's3.raw'}\n", proc)
        (where / "3.jobs").write_text("end\n")
        out = proc.communicate(timeout=sim_timeout(120))[0]
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out[-3000:]
    assert np.array_equal(_raw(tmp_path / "s1.raw"), want)
    assert np.array_equal(_raw(tmp_path / "s3.raw"), want)
    assert not np.array_equal(_raw(tmp_path / "s2.raw"), want)


def test_a_server_stops_when_its_directory_goes(fields, tmp_path):
    """A driver that died leaves no server behind once its scratch is gone."""
    where = tmp_path / "serve"
    where.mkdir()
    proc = _serve(fields, ["--config", fields.cfg, "--constant", "--alpha", "300"], where)
    try:
        time.sleep(1.0)
        shutil.rmtree(where)
        out = proc.communicate(timeout=sim_timeout(120))[0]
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out[-3000:]
