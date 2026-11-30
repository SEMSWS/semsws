#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Fetch CRUST1.0 into data/crust1.0/.
#
# The model is not redistributed with this repository: it states no terms, so
# nothing grants the right to ship it here. It is downloaded from UCSD, where
# its authors publish it, and the four tables are checked against the bytes
# this repository was developed and tested with.
#
#   ./scripts/fetch_crust1.sh [target-dir]      # default: <repo>/data/crust1.0
#
# Running it again once the tables are in place downloads nothing.
#
set -euo pipefail

URL="https://igppweb.ucsd.edu/~gabi/crust1/crust1.0.tar.gz"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-${REPO}/data/crust1.0}"

# SHA-256 of the tables in UCSD's crust1.0.tar.gz (dated 2013-08-28).
SUMS="77ea8ef6407643944aea4a7ba2e839ae302aa319227361572ca8af11cbe8b2cf  crust1.bnds
3d784c285e818e554a39987c7cc06cfb076cb8e50451213448167be6978d52f3  crust1.vp
7e0c5d5fa4c1215dcab44555b9f323937e54555706d1cafaf5527f0730a66d72  crust1.vs
12ff9b679ee8bd6d08005d894d0e0d92fb3f14e5f564d18eb4e29a843325c70f  crust1.rho"

fail() {
    echo "fetch_crust1: $*" >&2
    exit 1
}

for tool in sha256sum tar; do
    command -v "${tool}" > /dev/null || fail "${tool} is required and not on PATH"
done

if [ -d "${TARGET}" ] && (cd "${TARGET}" && echo "${SUMS}" | sha256sum --check --quiet --status); then
    echo "fetch_crust1: ${TARGET} already holds CRUST1.0; nothing to do"
    exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

echo "fetch_crust1: downloading ${URL}"
if command -v curl > /dev/null; then
    curl -fsSL --retry 3 -o "${WORK}/crust1.0.tar.gz" "${URL}" \
        || fail "download failed: ${URL}"
elif command -v wget > /dev/null; then
    wget -q -O "${WORK}/crust1.0.tar.gz" "${URL}" \
        || fail "download failed: ${URL}"
else
    fail "neither curl nor wget is on PATH"
fi

mkdir "${WORK}/x"
tar -xzf "${WORK}/crust1.0.tar.gz" -C "${WORK}/x" \
    crust1.bnds crust1.vp crust1.vs crust1.rho readme \
    || fail "the archive does not hold the expected files"

(cd "${WORK}/x" && echo "${SUMS}" | sha256sum --check --quiet) \
    || fail "checksum mismatch: the archive at ${URL} is not the CRUST1.0 this
repository was tested against. Nothing was written to ${TARGET}."

mkdir -p "${TARGET}"
for f in crust1.bnds crust1.vp crust1.vs crust1.rho; do
    mv "${WORK}/x/${f}" "${TARGET}/${f}"
done
# The model's own readme, under the name it has always had here.
mv "${WORK}/x/readme" "${TARGET}/readme.txt"
chmod 644 "${TARGET}"/crust1.* "${TARGET}/readme.txt"

echo "fetch_crust1: CRUST1.0 written to ${TARGET} (checksums verified)"
