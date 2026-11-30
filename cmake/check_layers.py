#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check that every source's #include stays within the layers its library
declares (add_sem_library ... DEPS in src/CMakeLists.txt, target_link_libraries
in mesher/), and that the declarations are themselves a layering.

The libraries are static and every executable links the `sem` INTERFACE
target, which carries all of them, so an undeclared dependency never fails a
link: it only shows when someone tries to use a layer on its own. Headers live
under one include root, so the compiler does not stop it either. This does.

A directory -- src/<d> with include/<d>, or mesher/<d> -- belongs to the
library that compiles its sources; a directory of headers alone to the entry
for it in HEADER_ONLY, and src/tools and src/semsws.cpp to the programs, which
may include anything and be included by nothing. An include, in quotes or in
angle brackets, by include root or relative to the file, is allowed when the
directory it names belongs to the includer's own library or to the transitive
closure of its DEPS. A DEPS entry that nothing in the library includes, a cycle
of DEPS and a directory that belongs to nobody are violations too. Exit 1 with
one line per violation.

Usage: check_layers.py <repo root>
"""

from __future__ import annotations

import os
import re
import sys
from collections import Counter
from pathlib import Path

SUFFIXES = (".cpp", ".hpp", ".cu", ".h")
PROGRAMS = "the programs"
#: Directories without a source to compile: the layer below all the others.
HEADER_ONLY = {"common"}


def unit(path: str) -> str | None:
    """The directory a path in the repository belongs to, or None when it is
    not one that is layered: "config", "mesher/box", "tools"."""
    parts = path.split("/")
    if parts[0] in ("src", "include") and len(parts) > 2:
        return parts[1]
    if parts[0] == "src":
        return "tools"                                # src/semsws.cpp
    if parts[0] == "mesher" and len(parts) > 3 and parts[2] != "test":
        return "/".join(parts[:2])
    return None


def parse_cmake(root: Path):
    """{library: (sources from the root, deps)}."""
    libs: dict[str, tuple[list[str], list[str]]] = {}
    first_of: dict[str, str] = {}
    for file in [root / "src" / "CMakeLists.txt",
                 *sorted((root / "mesher").glob("*/CMakeLists.txt"))]:
        text = re.sub(r"#[^\n]*", "", file.read_text())
        here = file.parent.relative_to(root).as_posix()
        sets = {"PROJECT_SOURCE_DIR": "", "CMAKE_CURRENT_SOURCE_DIR": here}

        def words(body):
            out = []
            for w in body.split():
                w = re.sub(r"\$\{(\w+)\}",
                           lambda m: sets.get(m.group(1), m.group(0)), w)
                out += w.split()
            return out

        def from_root(w):
            w = w.lstrip("/")
            return w if (root / w).exists() else f"{here}/{w}"

        for m in re.finditer(r"\bset\((\w+)\s+(.*?)\)", text, re.S):
            sets[m.group(1)] = " ".join(words(m.group(2)))
        for m in re.finditer(r"\badd_(sem_)?library\((\w+)(.*?)\)\s*\n", text,
                             re.S):
            if m.group(2) == "sem":       # the INTERFACE target of them all
                continue
            sources, deps, key = [], [], "SOURCES"
            for w in words(m.group(3)):
                if w in ("SOURCES", "DEPS", "EXTRA_LIBS"):
                    key = w
                elif key == "SOURCES" and w.endswith((".cpp", ".cu")):
                    sources.append(from_root(w))
                elif key == "DEPS":
                    deps.append(w)
            # A mesher's directory is one library here, whatever its
            # CMakeLists.txt splits it into.
            name = m.group(2)
            if here != "src":
                name = first_of.setdefault(here, name)
            libs.setdefault(name, ([], []))
            libs[name][0].extend(sources)
            libs[name][1].extend(deps)
        # Dependencies written outside add_sem_library: a linked library, or
        # the include directory of one of mesher/'s.
        for m in re.finditer(r"target_link_libraries\((\w+)(.*?)\)", text, re.S):
            if m.group(1) in libs:
                libs[m.group(1)][1].extend(
                    w for w in words(m.group(2)) if w.startswith("sem_"))
        for m in re.finditer(r"target_include_directories\((\w+)(.*?)\)", text,
                             re.S):
            for w in words(m.group(2)) if m.group(1) in libs else ():
                d = re.search(r"mesher/(\w+)/include", w)
                if d:
                    libs[m.group(1)][1].append(f"mesher/{d.group(1)}")
    return libs


def closure(deps, name):
    seen, todo = set(), [name]
    while todo:
        for d in deps.get(todo.pop(), ()):
            if d not in seen:
                seen.add(d)
                todo.append(d)
    return seen


def main(root: Path) -> int:
    bad = []
    libs = parse_cmake(root)

    # Who owns each directory. A directory belongs to one library; a source
    # compiled into another one is misplaced, and is checked as its directory's.
    compiled: dict[str, Counter] = {}
    for lib, (sources, _) in libs.items():
        for s in sources:
            compiled.setdefault(unit(s), Counter())[lib] += 1
    owner = {d: c.most_common(1)[0][0] for d, c in compiled.items()}
    owner.update({d: d for d in HEADER_ONLY})
    owner["tools"] = PROGRAMS
    for lib, (sources, _) in libs.items():
        bad += [f"CMakeLists.txt: {lib} compiles {s}, which belongs to "
                f"{owner[unit(s)]}" for s in sources if owner[unit(s)] != lib]

    # The declared dependencies, a directory named for its library.
    deps = {lib: {owner.get(d, d) for d in ds} - {lib}
            for lib, (_, ds) in libs.items()}
    for lib in libs:
        if lib in closure(deps, lib):
            bad.append(f"CMakeLists.txt: {lib} depends on itself through DEPS "
                       f"{sorted(deps[lib])}")

    roots = [root / "src", root / "include",
             *sorted((root / "mesher").glob("*/include"))]
    used: dict[str, set] = {}
    files = sorted(p for base in ("src", "include", "mesher")
                   for p in (root / base).rglob("*")
                   if p.suffix in SUFFIXES)
    unowned = set()
    for path in files:
        rel = path.relative_to(root).as_posix()
        d = unit(rel)
        if d is None:
            continue
        if d not in owner:
            unowned.add(d)
            continue
        lib = owner[d]
        allowed = {lib, *HEADER_ONLY} | closure(deps, lib)
        for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            m = re.match(r'\s*#\s*include\s*(["<])([^">]+)[">]', line)
            if not m:
                continue
            here = [path.parent] if m.group(1) == '"' else []
            found = next((r / m.group(2) for r in here + roots
                          if (r / m.group(2)).is_file()), None)
            if found is not None:
                at = os.path.relpath(os.path.realpath(found),
                                     os.path.realpath(root))
                target = unit(Path(at).as_posix())
            else:                      # not there (yet): by the name it uses
                parts = m.group(2).split("/")
                target = next((n for n in ("/".join(parts[:2]), parts[0])
                               if n in owner and len(parts) > 1), None)
            if target is None or target not in owner:
                continue
            used.setdefault(lib, set()).add(owner[target])
            if lib != PROGRAMS and owner[target] not in allowed:
                bad.append(f"{rel}:{i}: {lib} includes {m.group(2)} "
                           f"({owner[target]}), not among its DEPS")
    for d in sorted(unowned):
        bad.append(f"{d}/: compiled into no library, and not in HEADER_ONLY")
    for lib in libs:
        bad += [f"CMakeLists.txt: {lib} declares {d} and includes nothing of it"
                for d in sorted(deps[lib] - used.get(lib, set()))]

    for b in bad:
        print(b)
    print(f"check_layers: {len(bad)} violations", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else ".")))
