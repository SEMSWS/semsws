#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The forward driver's anisotropic parameters are the solver's.

driver/src/semsws_driver/core/preflight.py keeps `_ANISOTROPIC_PARAMETERS`, the
fields `semsws_export_model` writes for an anisotropic solid, as a copy of
`AnisotropicParameterNames` (include/common/AnisotropicModuli.hpp). The driver
is a separate package with no access to the C++, so the copy is checked here:
the solver's lists come from a program that prints them, the driver's from the
assignments in preflight.py, evaluated alone so that the driver's own imports
(yaml and the rest) are not needed.

Every pair the driver lists must be the solver's, density last; every pair the
solver accepts must be in the driver. azimuthal is 3D only: the config refuses
it in 2D (ConfigSchema.cpp), so the driver has no 2D entry for it.

Usage: anisotropic_parameter_names_match_driver.py <dump program> <repo root>
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

NAMES = ("_VOIGT_2D", "_VOIGT_3D", "_ANISOTROPIC_PARAMETERS")
REFUSED = {("azimuthal", 2)}


def driver_lists(preflight: Path) -> dict:
    tree = ast.parse(preflight.read_text(), str(preflight))
    found = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in NAMES):
            found[node.targets[0].id] = node
    missing = [n for n in NAMES if n not in found]
    if missing:
        sys.exit(f"{preflight}: no assignment to {', '.join(missing)}")
    scope = {"__builtins__": {"range": range, "tuple": tuple}}
    for name in NAMES:
        code = compile(ast.Module(body=[found[name]], type_ignores=[]),
                       str(preflight), "exec")
        exec(code, scope)
    return scope["_ANISOTROPIC_PARAMETERS"]


def solver_lists(dump: str) -> dict:
    out = subprocess.run([dump], check=True, capture_output=True, text=True).stdout
    lists = {}
    for line in out.splitlines():
        param, dim, *names = line.split()
        lists[(param, int(dim))] = tuple(names)
    return lists


def main() -> int:
    dump, root = sys.argv[1], Path(sys.argv[2])
    driver = driver_lists(root / "driver/src/semsws_driver/core/preflight.py")
    solver = solver_lists(dump)
    errors = []
    for key, names in sorted(driver.items()):
        want = solver.get(key)
        if want is None:
            errors.append(f"{key}: in the driver, not in the solver")
        elif tuple(names) + ("rho",) != want:
            errors.append(f"{key}: driver {tuple(names) + ('rho',)}, solver {want}")
    for key in sorted(set(solver) - set(driver) - REFUSED):
        errors.append(f"{key}: in the solver, not in the driver")
    for e in errors:
        print(e, file=sys.stderr)
    if not errors:
        print(f"{len(driver)} parameterizations agree")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
