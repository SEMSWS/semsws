#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""check_layers.py catches what it says it catches.

Each case puts one violation into a copy of the sources, and the check has to
fail on it and name it. The copy as it stands has to pass, or the failures
would prove nothing.

Usage: check_layers_test.py <repo root>
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GEO = "src/geo/GeoCoords.cpp"                # a library below all it must not see
CMAKE = "src/CMakeLists.txt"


def include(text):
    return lambda root: _write(root / GEO, f"#include {text}\n", append=True)


def replace(file, old, new):
    def act(root):
        text = (root / file).read_text()
        assert text.count(old) == 1, f"{file}: {old!r} is there {text.count(old)} times"
        (root / file).write_text(text.replace(old, new))
    return act


def _write(path, text, append=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w") as f:
        f.write(text)


#: what is injected, how, and a word the report has to hold
CASES = [
    ("an include by name", include('"config/YamlConfig.hpp"'), "sem_config"),
    ("timeinteg/", include('"timeinteg/TimeIntegrator.hpp"'), "sem_simulation"),
    ("common/ above itself", lambda root: _write(
        root / "include/common/Types.hpp", '#include "geo/GeoCoords.hpp"\n', True),
     "sem_geo"),
    ("mesher/", include('"mesher/sphere/ChunkMesh.hpp"'), "sem_sphere_mesher"),
    ("the solver in mesher/box", lambda root: _write(
        root / "mesher/box/src/BandedBox.cpp", '#include "geo/GeoCoords.hpp"\n', True),
     "sem_box_mesher includes"),
    ("tools/", include('"tools/ToolArgs.hpp"'), "the programs"),
    ("angle brackets", include("<config/YamlConfig.hpp>"), "sem_config"),
    ("a relative path", include('"../../include/io/DivCurl.hpp"'),
     "sem_io"),
    ("a new directory of headers", lambda root: _write(
        root / "include/extras/New.hpp", "#pragma once\n"), "extras/"),
    ("a cycle of DEPS", replace(CMAKE, "    DEPS sem_geo sem_util\n",
                                "    DEPS sem_geo sem_util sem_material\n"),
     "depends on itself"),
    ("a DEPS entry nothing uses", replace(
        CMAKE, "    DEPS sem_integ sem_material\n",
        "    DEPS sem_integ sem_material sem_io\n"), "includes nothing of it"),
    ("a source in another's library", replace(
        CMAKE, "    util/MemoryReport.cpp\n",
        "    util/MemoryReport.cpp\n    geo/GeoCoords.cpp\n"), "sem_util compiles"),
]


def main(root: Path) -> int:
    wrong = []
    with tempfile.TemporaryDirectory() as tmp:
        def run(copy):
            p = subprocess.run([sys.executable, str(root / "cmake/check_layers.py"),
                                str(copy)], capture_output=True, text=True)
            return p.returncode, p.stdout + p.stderr

        def fresh(name):
            copy = Path(tmp) / name
            for d in ("src", "include", "mesher"):
                shutil.copytree(root / d, copy / d)
            return copy

        rc, report = run(fresh("clean"))
        if rc != 0:
            wrong.append(f"the sources as they are:\n{report}")
        for k, (what, inject, word) in enumerate(CASES):
            copy = fresh(str(k))
            inject(copy)
            rc, report = run(copy)
            if rc == 0 or word not in report:
                wrong.append(f"{what}: exit {rc}, wanted {word!r} in\n{report}")
            shutil.rmtree(copy)
    print("\n".join(wrong) or f"all {len(CASES)} violations caught")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
