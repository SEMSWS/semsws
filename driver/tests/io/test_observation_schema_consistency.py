# SPDX-License-Identifier: GPL-3.0-or-later
"""The observation file's names, declared in C++ (ObservationSchema.hpp) and in
Python (observation_schema.py), are the same names.

The two follow one rule -- kAttrGaugeLength is ATTR_GAUGE_LENGTH -- so every
constant of either side is paired by name and compared; one declared on a
single side fails, and so does one whose value differs.
"""

from __future__ import annotations

import re
from pathlib import Path

from semsws_driver.io import observation_schema as S

HEADER = Path(__file__).resolve().parents[3] / "include" / "config" / "ObservationSchema.hpp"
_RE = re.compile(r"inline\s+constexpr\s+const\s+char\*\s+k(\w+)\s*=\s*\"([^\"]*)\"\s*;")
_PREFIXES = ("FORMAT_", "ATTR_", "GROUP_", "DATASET_", "KIND_", "COORDS_")


def _snake(camel: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", camel).upper()


def test_both_sides_declare_the_same_names_and_values():
    cpp = {_snake(k): v for k, v in _RE.findall(HEADER.read_text(encoding="utf-8"))}
    assert len(cpp) > 40, f"parsed only {len(cpp)} constants from {HEADER}"
    py = {k: getattr(S, k) for k in dir(S)
          if k.startswith(_PREFIXES) and isinstance(getattr(S, k), str)}
    assert sorted(set(cpp) - set(py)) == [], "declared in C++ only"
    assert sorted(set(py) - set(cpp)) == [], "declared in Python only"
    assert {k: v for k, v in cpp.items() if py[k] != v} == {}
