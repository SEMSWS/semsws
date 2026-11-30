#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# The movies and figures of the 2026 Kumamoto whole-Earth runs (Mw 6.8, JMA CMT
# centroid 32.54 N 130.69 E, 10 km; Ricker f0 0.016 Hz delayed 95 s; 25 s mesh).
#
#   kumamoto2026.sh RUN_DIR OUT_DIR [NMS_ALL NMS_FUND]
#
# RUN_DIR holds the run's vis/ (surface and great_circle snapshots with
# fields [VEL, DIV, CURL], every 30 s) and seismograms_solid<shot>.h5, the
# receiver line GC000..GC359 (every degree along azimuth 90 from the
# epicentre, frame: cartesian). NMS_ALL / NMS_FUND are modeslib nms runs of
# the same source and stations (all overtones, n = 0 only); with them the
# normal-mode comparison is made too.
#
# Everything is written under OUT_DIR. Frames are deleted once encoded.
set -euo pipefail
[[ $# -eq 2 || $# -eq 4 ]] || { sed -n '2,13p' "$0" >&2; exit 2; }
RUN=$(cd "$1" && pwd); OUT=$2; mkdir -p "$OUT"; cd "$OUT"

EPI=32.54,130.69          # the disc and the line leave here
AZ=90                     # along this azimuth
T0=95                     # run time of the origin: the wavelet delay
GLOBE_CAM=0.35,1,-0.25    # oblique view of the whole globe
H5=$(ls "$RUN"/seismograms_solid[0-9]*.h5 | head -n 1)
TIMES=$RUN/vis/solid/wavefield/surface/times.txt
TITLE='Mw 6.8 Kumamoto, Japan'
SUB='2026-07-28 07:27 UTC'
# Palette B, slow (4 frames per snapshot), one envelope of 10 snapshots, P/S
# discs at the mantle's 99.5th percentile with the cores at 3 times its gain.
CUT=(--sem "$RUN/vis" --field VEL --t0 $T0 --epicentre $EPI --azimuth $AZ --agc 10
     --size 1000 --style vivid --gain 1 --interp 4 --core-boost 3
     --colors '1.0,0.55,0.05;0.10,0.75,0.70' --title "$TITLE" --subtitle "$SUB"
     --credit semsws-GR)

movie() {   # movie FRAMES NAME: encode (with the 720p version) and drop the frames
    semsws-viz movie "$1" "$2.mp4" && rm -rf "$1"
}

# ---- globe and disc
semsws-viz cutaway f_globe "${CUT[@]}" --whole --cam $GLOBE_CAM
for kind in cutaway PS_half P S; do
    case $kind in
        cutaway) extra=(--regions) ;;
        PS_half) extra=(--regions --ps half) ;;
        *)       extra=(--regions --ps $kind) ;;
    esac
    semsws-viz cutaway f_$kind "${CUT[@]}" "${extra[@]}"
done
# the same discs with one colour scale for all layers (no --regions, no core boost)
for kind in PS_half P S; do
    case $kind in PS_half) extra=(--ps half) ;; *) extra=(--ps $kind) ;; esac
    semsws-viz cutaway f_${kind}_nolayernorm "${CUT[@]}" "${extra[@]}"
done

# ---- the receiver line, timed like the frames above
semsws-viz record-section "$H5" f_rs --t0 $T0 --show envelope --times "$TIMES" --interp 4 \
    --title 'Record section: Mw 6.8 Kumamoto, receivers every 1 deg along azimuth 90'
for c in Z T; do
    semsws-viz wiggle "$H5" f_wig$c --t0 $T0 --comp $c --times "$TIMES" --interp 4
done

# ---- side by side
for right in rs wigZ wigT; do
    semsws-viz compose f_globe f_$right f_globe_$right --epicentre $EPI --azimuth $AZ \
        --view whole --cam $GLOBE_CAM
    movie f_globe_$right kumamoto2026_globe_${right}_p25
done
for kind in PS_half P S PS_half_nolayernorm P_nolayernorm S_nolayernorm; do
    semsws-viz compose f_$kind f_rs f_${kind}_rs --epicentre $EPI --azimuth $AZ --view cutaway
    movie f_${kind}_rs kumamoto2026_${kind}_rs_p25
done
for kind in globe cutaway PS_half P S; do movie f_$kind kumamoto2026_${kind}_p25; done
rm -rf f_rs f_wigZ f_wigT f_*_nolayernorm

# ---- stills
semsws-viz record-section "$H5" record_section_p25.png --t0 $T0 --show envelope \
    --title 'Record section: Mw 6.8 Kumamoto, receivers every 1 deg along azimuth 90'
# group velocities measured on the run (R1 on Z 25-100 s, G1 on T 40-100 s, 30-150 deg)
PH=(--t0 $T0 --depth 10 --u-rayleigh 3.87 --u-love 4.13
    --title $'Mw 6.8 Kumamoto, 25 s: which wave is which\nenvelope, receivers every 1 deg along azimuth 90'
    --note 'The run has ellipticity and the curves are spherical, so small offsets are expected.')
semsws-viz phases "$H5" record_section_p25_phases.png "${PH[@]}"
semsws-viz phases "$H5" record_section_p25_mantle_disc.png "${PH[@]}" --mantle

if [[ $# -eq 4 ]]; then
    semsws-viz modes-compare "$H5" "$3" "$4" modes
fi
