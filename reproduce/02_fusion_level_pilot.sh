#!/bin/sh
# Section 6.2 "Fusion level": one-fold (fold 0) pilot of early, intermediate, late-feature and late-score fusion.
. "$(dirname "$(readlink -f "$0")")/common.sh"
use_split old
DEV="${DEV:-cuda:0}"
step "early (channels / tiles) and intermediate (stage 3 / 5 / 7) fusion, batch 16"
PATH="$(dirname "$(command -v $PY)"):$PATH" sh queues/run_fusion_depth.sh $DEV 16 early_channel early_tile mid:3 mid:5 mid:7
step "late feature fusion: concat / mean / max / attention"
PATH="$(dirname "$(command -v $PY)"):$PATH" sh queues/run_fusion.sh $DEV 16
step "late score fusion rules + comparison table"
$PY -m cardiomegaly.fusion.fusion --dir runs/pl/fold0
$PY -m cardiomegaly.fusion.fusion_compare --dir runs/pl/fold0
