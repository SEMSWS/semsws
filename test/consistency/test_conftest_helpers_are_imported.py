# SPDX-License-Identifier: GPL-3.0-or-later
"""Helpers have to be imported, and caps have to come from one place.

Two ways of breaking a cluster run, both of which cost a whole job before
anyone finds out, and both of which a parse can catch in a tenth of a second.

The first is writing a helper's name into the noqa comment instead of the
import list, which leaves the call unresolved. Twelve files carried that at
once.

The second is a timeout written as a number. They were moved to sim_timeout so
one setting covers a machine that is slower than the one the number was
picked on, but one of them sat in a default argument and survived the sweep.
On the cluster the CPU run spent 600.04 s under a 600 s cap and was cut off
while the GPU run passed, which reads as a device-dependent failure and is
not one.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

HELPERS = {"sim_timeout", "solver_argv", "launcher_argv", "same_answer_rtol",
           "placement_abs", "datum_equivalence_rtol", "fd_rtol_floor"}
ROOT = Path(__file__).resolve().parent.parent


def _files():
    return sorted(p for p in ROOT.rglob("test_*.py") if p.name != Path(__file__).name)


@pytest.mark.parametrize("path", _files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_timeout_is_written_as_a_number(path):
    tree = ast.parse(path.read_text(), str(path))

    bad = []
    for node in ast.walk(tree):
        # keyword: subprocess.run(..., timeout=900)
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "timeout" and isinstance(kw.value, ast.Constant) \
                        and isinstance(kw.value.value, (int, float)):
                    bad.append(f"line {kw.value.lineno}: timeout={kw.value.value}")
        # default argument: def run(..., timeout: int = 600)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            pairs = list(zip(args.args[len(args.args) - len(args.defaults):],
                             args.defaults))
            pairs += [(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults)
                      if d is not None]
            for a, d in pairs:
                if "timeout" in a.arg and isinstance(d, ast.Constant) \
                        and isinstance(d.value, (int, float)):
                    bad.append(f"line {d.lineno}: {a.arg}={d.value} (default)")

    assert not bad, (
        f"{path.relative_to(ROOT)} sets a timeout to a literal: {bad}. "
        "Use sim_timeout(<default>) so one setting covers a slower machine."
    )


@pytest.mark.parametrize("path", _files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_helper_called_is_also_imported(path):
    tree = ast.parse(path.read_text(), str(path))

    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    # a fixture arrives as a test argument rather than an import
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            imported.update(a.arg for a in node.args.args)
            imported.update(a.arg for a in node.args.kwonlyargs)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    imported.add(t.id)
        elif isinstance(node, (ast.Import,)):
            imported.update(a.asname or a.name.split(".")[0] for a in node.names)

    called = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id in HELPERS
    }

    missing = sorted(called - imported)
    assert not missing, (
        f"{path.relative_to(ROOT)} calls {missing} without importing it. "
        "Check that the name is in the import list and not in the noqa comment."
    )
