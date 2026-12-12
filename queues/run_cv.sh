#!/bin/sh
# 5-fold CV of the base-recipe B0 per-view models, folds 1-4 (fold 0: reproduce/01_base_per_view.sh).
# Per fold: three single-view models (baseline config: EffNet-B0, BCE,
# stretch resize, seed 42),
# the 3-view joint model (pooled-feature concatenation) and the post-hoc mean of views.
#
# Resumable by design: any step whose output file already exists is skipped,
# and a failed step (typically an OOM from another user's job on this shared
# box) is logged but does not abort the rest of the grid -- rerun the script
# to retry only what's missing.
#
# Runs everything on a single GPU (cuda:0, sequential) rather than splitting
# across both cards in parallel: GPU1 is often the tighter one on this shared
# box and the fold-1 joint run OOM'd previously from that contention.
set -u
cd "$(dirname "$0")/.." || exit 1
DEV="${1:-cuda:0}"
mkdir -p logs/pl

run_step () {
    # run_step <done-check-file> <log-file> <cmd...>
    donefile="$1"; log="$2"; shift 2
    if [ -f "$donefile" ]; then
        echo "skip   $donefile (already done)"
        return 0
    fi
    echo "=== $* ==="
    if "$@" > "$log" 2>&1; then
        echo "ok     $donefile"
    else
        echo "FAILED $donefile -- see $log"
    fi
}

for fold in 1 2 3 4; do
    OUT="runs/pl/fold$fold"
    mkdir -p "$OUT"

    for view in DV LeftLat RightLat; do
        run_step "$OUT/metrics_${view}.json" "logs/pl/fold${fold}_${view}.log" \
            python -m cardiomegaly.training.train --view "$view" --fold "$fold" --device "$DEV" --outdir "$OUT"
    done

    run_step "$OUT/metrics_joint_DV-LeftLat-RightLat.json" "logs/pl/fold${fold}_joint3.log" \
        python -m cardiomegaly.training.train_joint --views DV LeftLat RightLat --fold "$fold" \
            --device "$DEV" --outdir "$OUT"

    run_step "$OUT/ensemble.json" "logs/pl/fold${fold}_ensemble.log" \
        python -m cardiomegaly.fusion.ensemble --dir "$OUT"


    echo "fold $fold pass complete (see above for any FAILED steps)"
done
echo "ALL CV FOLDS COMPLETE"
