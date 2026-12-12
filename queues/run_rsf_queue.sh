#!/bin/sh
# Reliability-supervised fusion, B0 (proposal 1, 2026-11-06). 45 OOF single-view runs
# (cardiomegaly.training.train_view_oof: 3 views x 3 held-out train folds x 5 outer folds), 2 workers per
# GPU, then cardiomegaly.training.train_rsf per outer fold (fast). -> runs/pl/rsf/fold{f}
# Log logs/pl/run_rsf_queue.out (ends "RSF QUEUE COMPLETE"); status ./queues/rsf_status.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
GPUS="${GPUS:-0 1}"   # GPU indices to use (nvidia-smi numbering; leave CUDA_VISIBLE_DEVICES unset)
Q=logs/pl/rsf_queue; JOBS=$Q.jobs; CLAIMED=$Q.claimed; LOCK=$Q.lock
NEED=6000
TAGV=DV-LeftLat-RightLat
mkdir -p logs/pl
# job line: <name> <done-file> <train script + args (no --device)>
{
for f in 0 1 2 3 4; do
    vf=$(( (f + 1) % 5 ))
    for k in 0 1 2 3 4; do
        [ "$k" = "$f" ] && continue; [ "$k" = "$vf" ] && continue
        for v in DV LeftLat RightLat; do
            echo "oof_f${f}_${v}_k$k runs/pl/rsf/fold$f/metrics_oof_${v}_k$k.json -m cardiomegaly.training.train_view_oof --view $v --fold $f --heldout $k --num-workers 10"
        done
    done
done
} > "$JOBS"

free_mib () { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

run_one () {  # run_one <dev> <name> <donefile> <cmd...>
    dev=$1; name=$2; donef=$3; shift 3
    log="logs/pl/rsf_${name}.log"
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

echo "$(date '+%F %T') RSF QUEUE START ($(wc -l < "$JOBS") jobs)"
: > "$CLAIMED"
for pass in 1 2; do
    for k in 1 2; do for g in $GPUS; do worker cuda:$g $pass & sleep 30; done; done
    wait
    echo "$(date '+%F %T') pass $pass finished"
done
missing=$(while read -r name donef rest; do [ -f "$donef" ] || echo "$name"; done < "$JOBS")
echo "still failing: ${missing:-none}"
# fusion step: needs all 9 OOF files of a fold
for f in 0 1 2 3 4; do
    n=$(ls runs/pl/rsf/fold$f/oof_*_k*.csv 2>/dev/null | wc -l)
    if [ "$n" -eq 9 ]; then
        echo "$(date '+%F %T') rsf fusion fold $f"
        $PY -m cardiomegaly.training.train_rsf --fold $f --device cuda:0 > logs/pl/rsf_fusion_f$f.log 2>&1 \
            && grep TEST logs/pl/rsf_fusion_f$f.log || echo "rsf fusion fold $f FAILED"
    else
        echo "rsf fusion fold $f SKIPPED: only $n/9 OOF files"
    fi
done
echo "$(date '+%F %T') RSF QUEUE COMPLETE"
