#!/bin/sh
# Base recipe: one EfficientNet-B0 per view, 5 folds, plus the jointly trained concatenation model
# (Table 1 "Base" column, Table 2 reference and "Pooled-feature concatenation"). ~45 runs, ~10-15 min each.
. "$(dirname "$(readlink -f "$0")")/common.sh"
use_split old
DEV="${DEV:-cuda:0}"
step "fold 0: per-view models + joint concat + mean of views"
mkdir -p runs/pl/fold0
for v in DV LeftLat RightLat; do
  [ -f runs/pl/fold0/metrics_$v.json ] || $PY -m cardiomegaly.training.train --view $v --fold 0 --device $DEV --outdir runs/pl/fold0
done
[ -f runs/pl/fold0/metrics_joint_DV-LeftLat-RightLat.json ] || \
  $PY -m cardiomegaly.training.train_joint --views DV LeftLat RightLat --fold 0 --device $DEV --outdir runs/pl/fold0
$PY -m cardiomegaly.fusion.ensemble --dir runs/pl/fold0
step "folds 1-4";   PATH="$(dirname "$(command -v $PY)"):$PATH" sh queues/run_cv.sh $DEV
step "pool";        $PY -m cardiomegaly.evaluation.cv_summary; $PY -m cardiomegaly.evaluation.dog_level_stats
