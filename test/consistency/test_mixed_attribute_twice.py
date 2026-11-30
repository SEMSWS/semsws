# SPDX-License-Identifier: GPL-3.0-or-later
"""A mixed-attribute file that gives one attribute twice is refused.

Nothing decides which of the two is the material. Which one a run took
depended on the modes and the order of the entries; it is refused now, naming
the attribute, as the plain by_attribute table already was.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_attenuation_needs_q as A  # noqa: E402
from test_attenuation_needs_q import run  # noqa: E402,F401  (fixture)

BANDS = {
    "isotropic_acoustic": "mode: constant, vp: {0}, rho: 2000.0",
    "isotropic_elastic": "mode: constant, vp: {0}, vs: 1000.0, rho: 2000.0",
    "anisotropic_elastic": "mode: constant, c11: 2.0e+10, c13: 7.0e+9, c15: 0.0, "
                           "c33: 2.0e+10, c35: 0.0, c55: 6.0e+9, rho: {0}",
}


@pytest.mark.parametrize("mat_type,dim", [*A.MEDIA, ("anisotropic_elastic", 2)])
def test_an_attribute_given_twice(run, tmp_path, mat_type, dim):  # noqa: F811
    band = BANDS[mat_type]
    mixed = tmp_path / "mixed.yaml"
    material = {"type": mat_type, "format": "by_attribute_mixed", "file": str(mixed)}

    mixed.write_text("attributes:\n  1: {" + band.format(2000.0) + "}\n")
    A._ran(run(dim, A._box(dim), material, A._source(mat_type)))

    with mixed.open("a") as f:
        f.write("  1: {" + band.format(2500.0) + "}\n")
    code, said = run(dim, A._box(dim), material, A._source(mat_type))
    assert code != 0, "attribute 1 was given twice and the run went ahead:\n" + said[-2000:]
    assert "attribute 1 is given more than once" in said, said[-2000:]
