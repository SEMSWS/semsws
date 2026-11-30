#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Build MFEM from source in double precision, against the hypre / METIS /
# OpenMPI already installed under Spack.
#
# The Spack-installed MFEM stays where it is; this build lives in its own
# prefix so the two can coexist and semsws-GR can be pointed at either with
# -DMFEM_DIR=.
#
#   ./scripts/build_mfem.sh [source-dir] [install-prefix]
#
set -euo pipefail

MFEM_SRC="${1:-$HOME/program/mfem}"
MFEM_PREFIX="${2:-$HOME/program/opt/mfem}"
MFEM_BRANCH="${MFEM_BRANCH:-master}"

source "$HOME/program/spack/share/spack/setup-env.sh"
spack load cmake openmpi hypre metis zlib-ng

HYPRE_DIR="$(spack location -i hypre)"
METIS_DIR="$(spack location -i metis)"

if [ ! -d "${MFEM_SRC}/.git" ]; then
    git clone --branch "${MFEM_BRANCH}" https://github.com/mfem/mfem.git "${MFEM_SRC}"
fi

cmake -S "${MFEM_SRC}" -B "${MFEM_SRC}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${MFEM_PREFIX}" \
    -DCMAKE_C_COMPILER=mpicc \
    -DCMAKE_CXX_COMPILER=mpicxx \
    -DMFEM_USE_MPI=YES \
    -DMFEM_USE_METIS=YES \
    -DMFEM_USE_METIS_5=YES \
    -DMFEM_PRECISION=double \
    -DMFEM_USE_ZLIB=YES \
    -DMFEM_ENABLE_EXAMPLES=NO \
    -DMFEM_ENABLE_MINIAPPS=YES \
    -DHYPRE_DIR="${HYPRE_DIR}" \
    -DMETIS_DIR="${METIS_DIR}" \
    -DBUILD_SHARED_LIBS=OFF

cmake --build "${MFEM_SRC}/build" -j"$(nproc)"
cmake --install "${MFEM_SRC}/build"

echo
echo "MFEM installed to ${MFEM_PREFIX}"
echo "Configure semsws-GR with -DMFEM_DIR=${MFEM_PREFIX}"
