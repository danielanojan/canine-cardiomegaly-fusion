#!/bin/sh
# OOF per-view preds on TRAIN for the HP-sweep B0 (lr3e-4 wd1e-2 strong aug EMA0.997), 2026-11-07, for breed-aware AutoInt fusion.
# 45 runs (cardiomegaly.training.train_view_oof: 3 views x 3 held-out train folds x 5 outer folds), 6 workers/GPU.
# -> runs/pl/oof_b0new/fold{f}. Log logs/pl/run_oofnew_queue.out (ends "OOFNEW QUEUE COMPLETE"); status ./queues/oofnew_status.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
GPUS="${GPUS:-0 1}"   # GPU indices to use (nvidia-smi numbering; leave CUDA_VISIBLE_DEVICES unset)
Q=logs/pl/oofnew_queue; JOBS=$Q.jobs; CLAIMED=$Q.claimed; LOCK=$Q.lock
NEED=4500
TAGV=DV-LeftLat-RightLat
mkdir -p logs/pl
# job line: <name> <done-file> <train script + args (no --device)>
{
for f in 0 1 2 3 4; do
    vf=$(( (f + 1) % 5 ))
    for k in 0 1 2 3 4; do
        [ "$k" = "$f" ] && continue; [ "$k" = "$vf" ] && continue
        for v in DV LeftLat RightLat; do
            echo "oof_f${f}_${v}_k$k runs/pl/oof_b0new/fold$f/metrics_oof_${v}_k$k.json -m cardiomegaly.training.train_view_oof --view $v --fold $f --heldout $k --num-workers 8 --lr 3e-4 --weight-decay 1e-2 --aug strong --ema-decay 0.997 --outroot runs/pl/oof_b0new"
        done
    done
done
} > "$JOBS"

free_mib () { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

run_one () {  # run_one <dev> <name> <donefile> <cmd...>
    dev=$1; name=$2; donef=$3; shift 3
    log="logs/pl/oofnew_${name}.log"
    for try in 1 2 3; do
        [ -f "$donef" ] && return 0
        echo "$(date '+%F %T') start $name on $dev (try $try)"
        if eval "$PY $* --device $dev" > "$log" 2>&1 && [ -f "$donef" ]; then
            echo "$(date '+%F %T') ok    $name :: $(grep -E 'TEST' "$log" | tail -n 4 | tr '\n' ' ' | cut -c1-400)"; return 0
        fi
        echo "$(date '+%F %T') FAIL  $name ($(grep -m1 -oE 'OutOfMemory|out of memory|Error.*' "$log" | head -n 1)) -- retry in 10 min"
        sleep 600
    done
    return 1
}

worker () {  # worker <dev> <pass>
    while :; do
        job=$( (
            flock 9
            n=0
            while read -r name donef rest; do
                n=$((n + 1))
                grep -qx "$2:$n" "$CLAIMED" 2>/dev/null && continue
                echo "$2:$n" >> "$CLAIMED"
                [ -f "$donef" ] && continue
                echo "$name $donef $rest"; break
            done < "$JOBS"
        ) 9>"$LOCK")
        [ -z "$job" ] && return 0
        while [ "$(free_mib "${1#cuda:}")" -lt "$NEED" ]; do sleep 60; done
        eval "run_one $1 $job"
        sleep 20
    done
}

echo "$(date '+%F %T') OOFNEW QUEUE START ($(wc -l < "$JOBS") jobs)"
: > "$CLAIMED"
for pass in 1 2; do
    for k in 1 2 3 4 5 6; do for g in $GPUS; do worker cuda:$g $pass & sleep 20; done; done
    wait
    echo "$(date '+%F %T') pass $pass finished"
done
missing=$(while read -r name donef rest; do [ -f "$donef" ] || echo "$name"; done < "$JOBS")
echo "still failing: ${missing:-none}"
echo "$(date '+%F %T') OOFNEW QUEUE COMPLETE"
