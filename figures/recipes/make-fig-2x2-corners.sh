#!/usr/bin/env bash
# Rebuild the 2 x 2 corners version of the parameter-space + landscape figure,
# sized for a full journal page width (183 mm, AGU double-column).
#
# Columns are levels of log U/Ks, rows are levels of log Kh/Ks, so relief is read
# along a row and drainage spacing down a column. The four landscapes come from
# select_corners run over the landscapes that have elevts files, under the
# default 2.0-decade floor on the spread in U, Kh and Ks.
#
# They are named outright below so the published figure is pinned to these four
# whatever else enters the ensemble. The selection that chose them reproduces
# them: drop the four --elevts lines and pass --mode corners instead, which
# searches the landscapes that have an elevts file under --elevts-dir.
#
# Inputs are the steady-state manifest and the saved elevation arrays, both
# written before feature extraction: this figure describes the generated
# ensemble, so it depends on no extracted feature and no trained model. The
# manifest supplies the parameters, the cell size, and the narrow column that
# restricts the scatters to the landscapes that passed the steady-state test.
#
# Text runs on a three-step ladder: 9 pt for axis labels, headers and marker
# letters, 8 pt for annotations, 7 pt for tick and colourbar numbers (the print
# floor). Panel letters are bold 10 pt.
#
# Swap the --out extension for .pdf (and raise --dpi) for the vector version.
set -euo pipefail

HASH=$(git rev-parse --short HEAD 2>/dev/null || echo nogit)
OUTDIR=${OUTDIR:-figures}

DATA=${DATA:-data}
# The full manifest, not the shorter retained list: only this one carries the
# LE parameters, and the retained subset is recovered from its narrow column.
MANIFEST="$DATA/landscapes/steady-state/steady-state-mean-f5-window-mean-0e0cebb.csv"

python pipeline/plot_param_landscapes.py \
    --manifest "$MANIFEST" \
    --elevts "$DATA/landscapes/elevts-122007-8-99.npy" \
    --elevts "$DATA/landscapes/elevts-122009-9-99.npy" \
    --elevts "$DATA/landscapes/elevts-181254-4-99.npy" \
    --elevts "$DATA/landscapes/elevts-122602-0-99.npy" \
    --ncols 2 \
    `# 800 x 360 cells = 24.0 x 10.8 km, the largest window the smallest of` \
    `# these four grids (122007-8, 1800 x 360) allows all four to share` \
    --crop-cols 800 --crop-rows 360 \
    --annotate-relief \
    --axis-headers --col-labels low high --row-labels high low \
    --header-pad 16 \
    --letter-x 0.975 --letter-y 0.04 --letter-ha right --letter-va bottom \
    `# page width; the parameter row is held to 1.45 so the maps get the height` \
    --width-cm 18.3 --height-cm 14.5 --param-row-height 1.45 \
    --row-gap 0.30 --map-right 0.90 \
    --font-size 8 --annot-size 8 \
    --label-size 9 --header-size 9 --mark-label-size 9 --note-size 9 \
    --cbar-label-size 9 --tick-size 7 --cbar-tick-size 7 --letter-size 10 \
    --map-xlabel '' \
    `# C lower-left, D upper-right, E and F directly above their points` \
    --mark-label-pos C 0 -18 -15  --mark-label-pos C 1 -18 -15 \
    --mark-label-pos D 0 6 5      --mark-label-pos D 1 6 5 \
    --mark-label-pos E 0 -4 7     --mark-label-pos E 1 -4 7 \
    --mark-label-pos F 0 -4 7     --mark-label-pos F 1 -4 7 \
    --summary --dpi 280 \
    --out "$OUTDIR/fig-2x2-corners-$HASH.png"
