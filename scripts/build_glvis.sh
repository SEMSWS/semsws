#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Build GLVis from source against the MFEM built by build_mfem.sh.
#
# GLVis needs an OpenGL development stack. Do NOT let Spack provide it: with no
# external OpenGL registered, `spack install glvis` concretises to mesa built
# on LLVM and compiles both from source, which is hours of build and enough
# memory pressure to take the machine down. The system already ships the mesa
# runtime, so the headers belong to the distro:
#
#   sudo apt install libgl-dev libglu1-mesa-dev libglew-dev libsdl2-dev \
#                    libfreetype-dev libfontconfig-dev libglm-dev libpng-dev
#
#   ./scripts/build_glvis.sh [source-dir] [install-prefix]
#
set -euo pipefail

GLVIS_SRC="${1:-$HOME/program/glvis}"
GLVIS_PREFIX="${2:-$HOME/program/opt/glvis}"
MFEM_PREFIX="${MFEM_PREFIX:-$HOME/program/opt/mfem}"

# Bounded parallelism on purpose — an unthrottled build on this box froze it.
JOBS="${JOBS:-4}"

source "$HOME/program/spack/share/spack/setup-env.sh"
spack load cmake openmpi

missing=""
for header in /usr/include/GL/gl.h /usr/include/GL/glew.h /usr/include/SDL2/SDL.h; do
    [ -f "${header}" ] || missing="${missing} ${header}"
done
if [ -n "${missing}" ]; then
    echo "Missing OpenGL/SDL development headers:${missing}" >&2
    echo "Install them with the apt line at the top of this script." >&2
    exit 1
fi

if [ ! -d "${GLVIS_SRC}/.git" ]; then
    git clone https://github.com/GLVis/glvis.git "${GLVIS_SRC}"
fi

cmake -S "${GLVIS_SRC}" -B "${GLVIS_SRC}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${GLVIS_PREFIX}" \
    -DMFEM_DIR="${MFEM_PREFIX}" \
    -Dmfem_DIR="${MFEM_PREFIX}/lib/cmake/mfem"

cmake --build "${GLVIS_SRC}/build" -j"${JOBS}"
cmake --install "${GLVIS_SRC}/build"

echo
echo "GLVis installed to ${GLVIS_PREFIX}"
echo "Add ${GLVIS_PREFIX}/bin to PATH, then: glvis -m mesh.mesh"
