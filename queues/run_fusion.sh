#!/bin/sh
# Run the four embedding-fusion modes sequentially on one GPU (shared machine:
# GPU 0 has the only usable headroom). Same batch size across all four so the
# comparison is internally fair. Fold 0, three views.
set -e
cd "$(dirname "$0")/.."
DEV="${1:-cuda:0}"
BS="${2:-16}"

for fusion in concat mean max attention; do
    echo "=== fusion=$fusion ==="
    python -m cardiomegaly.training.train_joint --views DV LeftLat RightLat --fusion "$fusion" \
        --fold 0 --device "$DEV" --outdir runs/pl/fold0 --batch-size "$BS" \
        > "logs/pl/fusion_${fusion}.log" 2>&1
done
echo "ALL FUSION RUNS COMPLETE"
