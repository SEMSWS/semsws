# SPDX-License-Identifier: GPL-3.0-or-later
"""How the suite learns the build's precision (conftest._read_precision).

Every single-precision tolerance in the suite keys off it, so a wrong answer
does not fail anything by itself: it runs a single build at double tolerances
and the failures read as defects. A CMakeCache may name an MFEM build tree
rather than an install, and that has to be read too.
"""

from __future__ import annotations

from pathlib import Path

from conftest import _read_precision


def _mfem(root: Path, word: str, *, installed: bool) -> Path:
    """An MFEM whose config header says `word`; returns what MFEM_DIR names."""
    if installed:
        cfg = root / "include" / "mfem" / "config"
        cmake = root / "lib" / "cmake" / "mfem"
        cmake.mkdir(parents=True)
    else:
        cfg = root / "config"
        cmake = root
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "_config.hpp").write_text(f"#define MFEM_USE_{word.upper()}\n")
    return cmake


def test_the_build_s_own_record_wins(tmp_path):
    (tmp_path / "CMakeCache.txt").write_text("SEM_PRECISION:INTERNAL=single\n")
    assert _read_precision(tmp_path) == "single"


def test_precision_txt_beside_a_build_or_under_a_prefix(tmp_path):
    (tmp_path / "precision.txt").write_text("single\n")
    assert _read_precision(tmp_path) == "single"
    prefix = tmp_path / "prefix"
    (prefix / "share" / "semsws").mkdir(parents=True)
    (prefix / "share" / "semsws" / "precision.txt").write_text("double\n")
    assert _read_precision(prefix) == "double"


def test_an_mfem_build_tree_is_read(tmp_path):
    mfem = _mfem(tmp_path / "mfem-build", "single", installed=False)
    build = tmp_path / "build"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(f"MFEM_DIR:UNINITIALIZED={mfem}\n")
    assert _read_precision(build) == "single"


def test_an_installed_mfem_is_read(tmp_path):
    mfem = _mfem(tmp_path / "mfem", "single", installed=True)
    build = tmp_path / "build"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(f"SEM_MFEM_DIR:PATH={mfem}\n")
    assert _read_precision(build) == "single"


def test_nothing_to_read_is_no_answer_not_double(tmp_path):
    (tmp_path / "CMakeCache.txt").write_text("MFEM_DIR:PATH=/nowhere/lib/cmake/mfem\n")
    assert _read_precision(tmp_path) is None
    assert _read_precision(tmp_path / "empty") is None
