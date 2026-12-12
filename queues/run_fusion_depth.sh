#!/bin/sh
# Fusion-depth sweep on fold 0: where in the network the three views meet.
# Batch size is matched across every run so the comparison is internally fair.
#
# Resumable by design: a spec whose metrics JSON already exists is skipped, and
# one failure (typically an OOM caused by another user's job on this shared box)
# is reported but does not abort the rest of the sweep.
#
# Usage: ./queues/run_fusion_depth.sh cuda:0 16 early_channel mid:3 mid:5
#        spec is <fusion> or <fusion>:<fuse-stage>  (stage applies to mid only)
cd "$(dirname "$0")/.." || exit 1
DEV="${1:-cuda:0}"
BS="${2:-16}"
shift 2
OUT=runs/pl/fold0
VIEWS="DV LeftLat RightLat"
STATUS=0

mkdir -p "$OUT" logs/pl

for spec in "$@"; do
    fusion=${spec%%:*}
    stage=${spec#*:}
    [ "$stage" = "$fusion" ] && stage=5
    case "$fusion" in
        concat) tag="joint_DV-LeftLat-RightLat" ;;
        mid)    tag="joint_mid${stage}_DV-LeftLat-RightLat" ;;
        *)      tag="joint_${fusion}_DV-LeftLat-RightLat" ;;
    esac

    if [ -f "$OUT/metrics_${tag}.json" ]; then
        echo "skip   $tag (already done)"
        continue
    fi

    echo "=== $spec -> $tag on $DEV (bs $BS) ==="
    if python -m cardiomegaly.training.train_joint --views $VIEWS --fusion "$fusion" --fuse-stage "$stage" \
            --fold 0 --device "$DEV" --outdir "$OUT" --batch-size "$BS" \
            > "logs/pl/depth_${tag}.log" 2>&1; then
        echo "ok     $tag"
    else
        echo "FAILED $tag -- see logs/pl/depth_${tag}.log"
        STATUS=1
    fi
done

exit $STATUS
