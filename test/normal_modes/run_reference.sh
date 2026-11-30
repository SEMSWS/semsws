#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Mode-summation reference seismograms for a semsws whole-Earth run.
#
#   MODESLIB_DIR=/opt/modeslib test/normal_modes/run_reference.sh OUTDIR [RUN_YAML]
#
# RUN_YAML defaults to examples/global/1_prem_spherical.yaml. In OUTDIR this
#   1. writes the gravity-free, attenuation-free, ocean-free isotropic PREM with
#      modeslib's generate_prem (option 1, no ocean, 2000 layers, cancel
#      attenuation) -- the Earth semsws solves;
#   2. runs minosy with yannos_elastic_nograv.dat (Cancel Gravity = T,
#      use T ref = F; l <= 60, f <= 20 mHz), well under a minute;
#   3. writes nms.dat / sources.dat / receivers.dat with make_nms_inputs.py
#      for RUN_YAML's source and stations;
#   4. runs nms: one file per station and component, U{Z,N,E}_<name>, plus
#      source.gnu (the wavelet compare.py applies to the solver's traces);
#      and again in OUTDIR/conv with the mode sum truncated higher up, which
#      compare.py uses to tell where the reference itself has converged.
#
# modeslib is AGPLv3 and is never copied into this repository: only its
# binaries are run, from MODESLIB_DIR/bin.
#
# PYTHON picks the interpreter for make_nms_inputs.py (needs PyYAML).

set -euo pipefail

usage() { sed -n '2,20p' "$0" >&2; exit 2; }
[[ $# -ge 1 && $# -le 2 ]] || usage
: "${MODESLIB_DIR:?set MODESLIB_DIR to the modeslib tree holding bin/minosy and bin/nms}"

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=$1
RUN_YAML=${2:-$REPO/examples/global/1_prem_spherical.yaml}
PYTHON=${PYTHON:-python3}
BIN=$MODESLIB_DIR/bin

for exe in generate_prem minosy nms; do
    [[ -x $BIN/$exe ]] || { echo "run_reference: $BIN/$exe not found or not executable" >&2; exit 1; }
done
[[ -f $RUN_YAML ]] || { echo "run_reference: no such config: $RUN_YAML" >&2; exit 1; }
RUN_YAML=$(cd "$(dirname "$RUN_YAML")" && pwd)/$(basename "$RUN_YAML")

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
cd "$OUT"

echo "[1/4] model: generate_prem (PREM, no ocean, 2000 layers, no attenuation)"
# Answers, in order: output name, 1 = "PREM (the real one)", 2 = no ocean,
# number of layers, cancel attenuation.
printf 'model\n1\n2\n2000\nT\n' | "$BIN/generate_prem" > generate_prem.log 2>&1
[[ -s model ]] || { echo "run_reference: generate_prem wrote no model (see $OUT/generate_prem.log)" >&2; exit 1; }

echo "[2/4] eigenfunctions: minosy with yannos_elastic_nograv.dat"
cp "$HERE/yannos_elastic_nograv.dat" yannos.dat
rm -f fctS.direct fctS.info fctT.direct fctT.info perS perT perS.lost perT.lost
"$BIN/minosy" > minosy.log 2>&1
for f in fctS.direct fctT.direct perS perT; do
    [[ -s $f ]] || { echo "run_reference: minosy did not write $f (see $OUT/minosy.log)" >&2; exit 1; }
done
for f in perS.lost perT.lost; do
    if [[ -s $f ]]; then
        echo "run_reference: minosy lost modes ($OUT/$f is not empty)" >&2; exit 1
    fi
done

echo "[3/4] nms inputs from $RUN_YAML"
rm -rf conv
"$PYTHON" "$HERE/make_nms_inputs.py" "$RUN_YAML" -o "$OUT"

run_nms() {   # run_nms DIR: nms in DIR, then check it wrote every trace
    (cd "$1" && rm -f U[ZNERT]_* source.gnu && "$BIN/nms" > nms.stdout 2>&1)
    local nrec nout
    nrec=$(sed -n '2p' "$1/receivers.dat" | tr -d ' ')
    nout=$(ls "$1"/U[ZNE]_* 2>/dev/null | wc -l)
    if [[ $nout -ne $((3 * nrec)) || ! -s $1/source.gnu ]]; then
        echo "run_reference: nms wrote $nout traces for $nrec stations (see $1/nms.log, nms.stdout)" >&2
        exit 1
    fi
    echo "      $nout traces in $1"
}

echo "[4/4] mode summation: nms"
run_nms "$OUT"
if [[ -f conv/nms.dat ]]; then
    # Same everything but a higher f4, so more modes: compare.py uses it to
    # find the traces where the truncated mode sum has not converged.
    for f in fctS.direct fctS.info fctT.direct fctT.info; do ln -sf "../$f" "conv/$f"; done
    run_nms "$OUT/conv"
fi
echo "done"
