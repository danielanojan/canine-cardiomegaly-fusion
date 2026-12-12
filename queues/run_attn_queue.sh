#!/bin/sh
# Attention-based view fusion, B0 (2026-11-05): cardiomegaly.training.train_joint --fusion
# {xview, cls_tf, bottleneck} (cardiomegaly.training.attn_fusion) x 5 folds = 15 runs into
# runs/pl/fold{f} (the B0 dirs, next to the 2026-10-05 gated `attention` runs).
# 6 workers (3 per GPU). A worker starts a job only if the GPU has >= NEED MiB
# free (probe peak 3.5 GB + margin), else waits 60 s. Failed run (usually an
# OOM from another user) -> wait 10 min, retry up to 3x; pass 2 retries
# anything still missing. Finished runs (metrics json present) are skipped, so
# the script can simply be relaunched.
# Log: logs/pl/run_attn_queue.out, per run logs/pl/attn_{fusion}_f{fold}.log
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
GPUS="${GPUS:-0 1}"   # GPU indices to use (nvidia-smi numbering; leave CUDA_VISIBLE_DEVICES unset)
Q=logs/pl/attn_queue; JOBS=$Q.jobs; CLAIMED=$Q.claimed; LOCK=$Q.lock
NEED=5000
TAGV=DV-LeftLat-RightLat
mkdir -p logs/pl
{ for f in 0 1 2 3 4; do for fu in xview cls_tf bottleneck; do echo "$fu $f"; done; done; } > "$JOBS"

free_mib () { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

done_run () { [ -f "runs/pl/fold$2/metrics_joint_$1_$TAGV.json" ]; }

run_one () {  # run_one <fusion> <fold> <dev>
    log="logs/pl/attn_$1_f$2.log"
    for try in 1 2 3; do
        done_run "$1" "$2" && return 0
        echo "$(date '+%F %T') start $1 fold=$2 on $3 (try $try)"
        if $PY -m cardiomegaly.training.train_joint --views DV LeftLat RightLat --fusion "$1" --fold "$2" \
               --device "$3" --num-workers 12 --outdir "runs/pl/fold$2" > "$log" 2>&1; then
            echo "$(date '+%F %T') ok    $1 fold=$2 :: $(grep TEST "$log")"; return 0
        fi
        echo "$(date '+%F %T') FAIL  $1 fold=$2 ($(grep -m1 -oE 'OutOfMemory|out of memory|Error.*' "$log" | head -1)) -- retry in 10 min"
        sleep 600
    done
    return 1
}

worker () {  # worker <dev> <pass>
    while :; do
        job=$( (
            flock 9
            n=0
            while read -r fu fold; do
                n=$((n + 1))
                grep -qx "$2:$n" "$CLAIMED" 2>/dev/null && continue
                done_run "$fu" "$fold" && { echo "$2:$n" >> "$CLAIMED"; continue; }
                echo "$2:$n" >> "$CLAIMED"; echo "$fu $fold"; break
            done < "$JOBS"
        ) 9>"$LOCK")
        [ -z "$job" ] && return 0
        set -- "$1" "$2" $job
        while [ "$(free_mib "${1#cuda:}")" -lt "$NEED" ]; do sleep 60; done
        run_one "$3" "$4" "$1"
        sleep 20
    done
}

echo "$(date '+%F %T') ATTN QUEUE START"
: > "$CLAIMED"
for pass in 1 2; do
    for k in 1 2 3; do for g in $GPUS; do worker cuda:$g $pass & sleep 45; done; done
    wait
    echo "$(date '+%F %T') pass $pass finished"
done
missing=$(while read -r fu f; do done_run "$fu" "$f" || echo "$fu fold=$f"; done < "$JOBS")
echo "still failing: ${missing:-none}"
echo "$(date '+%F %T') ATTN QUEUE COMPLETE"
