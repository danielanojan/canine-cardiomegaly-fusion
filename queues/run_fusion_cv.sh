#!/bin/sh
# 5-fold CV of the trained 3-view fusion strategies for one backbone
# (2026-10-05): early_channel, early_tile, mid (first 14x14 stage),
# mean, max, attention. concat comes from run_cv_joint.sh. Batch 24 for all,
# matching the concat runs so the comparison is internally fair. Writes into
# runs/pl/fold{f}_{cfg}; compare with `python -m cardiomegaly.fusion.fusion_cv --suffix _{cfg}`.
#
# Usage: ./queues/run_fusion_cv.sh <device> <config> [batch-size] ["<folds>"]
#        config b0 = the EfficientNet-B0 baseline (runs/pl/fold{f}, no suffix)
set -u
cd "$(dirname "$0")/.." || exit 1
DEV="$1"; CFG="$2"; BS="${3:-24}"; FOLDS="${4:-0 1 2 3 4}"
PY="${PY:-python}"
VIEWS="DV LeftLat RightLat"
mkdir -p logs/pl

SUF="_$CFG"
case "$CFG" in
    b0)          BB=effnet_b0; SUF="" ;;  # baseline lives in runs/pl/fold{f}
    effnetb3)    BB=effnet_b3 ;;
    convnext)    BB=convnext_tiny ;;
    convnexts)   BB=convnext_small ;;
    effnetv2s)   BB=effnetv2_s ;;
    resnet50)    BB=resnet50 ;;
    densenet121) BB=densenet121 ;;
    swint)       BB=swin_t ;;
    *) echo "unknown config: $CFG" >&2; exit 1 ;;
esac
STAGE=$($PY -c "from cardiomegaly.training.train_joint import MID_STAGE; print(MID_STAGE['$BB'])")

# OOM_TRIES / OOM_WAIT (env): a run that dies with a GPU out-of-memory error
# (usually another user's job filling the card) is retried after a wait, up to
# OOM_TRIES extra attempts; the OOM log is kept as <log>.oom<n>.
run_step () {
    donefile="$1"; log="$2"; shift 2
    if [ -f "$donefile" ]; then
        echo "skip   $donefile (already done)"
        return 0
    fi
    attempt=0
    while :; do
        echo "=== $* ===  ($(date '+%F %T'))"
        if "$@" > "$log" 2>&1; then
            echo "ok     $donefile"
            return 0
        fi
        if [ "$attempt" -lt "${OOM_TRIES:-3}" ] && \
           grep -qE "out of memory|CUDNN_STATUS_(NOT_INITIALIZED|ALLOC_FAILED)|CUBLAS_STATUS_ALLOC_FAILED" "$log"; then
            attempt=$((attempt + 1))
            cp "$log" "$log.oom$attempt"
            echo "OOM    $donefile -- attempt $attempt, retrying in ${OOM_WAIT:-600}s"
            sleep "${OOM_WAIT:-600}"
            continue
        fi
        echo "FAILED $donefile -- see $log"
        return 0
    done
}

for fold in $FOLDS; do
    OUT="runs/pl/fold${fold}${SUF}"
    for fusion in early_channel early_tile mid mean max attention; do
        if [ "$fusion" = mid ]; then tag="joint_mid${STAGE}_DV-LeftLat-RightLat"
        else tag="joint_${fusion}_DV-LeftLat-RightLat"; fi
        run_step "$OUT/metrics_${tag}.json" "logs/pl/fold${fold}_${tag}_${CFG}.log" \
            $PY -m cardiomegaly.training.train_joint --views $VIEWS --fusion "$fusion" --fold "$fold" \
                --device "$DEV" --outdir "$OUT" --backbone "$BB" --batch-size "$BS"
    done
    echo "fold $fold pass complete"
done
echo "FUSION CV COMPLETE ($CFG, folds $FOLDS)  ($(date '+%F %T'))"
