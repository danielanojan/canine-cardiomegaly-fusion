#!/bin/sh
# Cross-view mutual distillation, B0 (2026-10-24): cardiomegaly.training.train_mutual,
# lambda in {0 (control), 0.5, 1} x 5 folds = 15 runs.
# 4 workers (2 per GPU). A worker starts a job only if the GPU has >= NEED MiB
# free (probe peak 4.5 GB + margin), else waits 60 s. Failed run (usually an
# OOM from another user) -> wait 10 min, retry up to 3x; a final pass retries
# anything still missing. Finished runs (metrics_RightLat.json present) are
# skipped, so the script can simply be relaunched. Then cardiomegaly.evaluation.compare_mutual.
# Log: logs/pl/run_mutual_queue.out, per run logs/pl/mutual_f{fold}_l{lam}.log
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
GPUS="${GPUS:-0 1}"   # GPU indices to use (nvidia-smi numbering; leave CUDA_VISIBLE_DEVICES unset)
Q=logs/pl/mutual_queue; JOBS=$Q.jobs; CLAIMED=$Q.claimed; LOCK=$Q.lock
NEED=6500
mkdir -p logs/pl
{ for f in 0 1 2 3 4; do for l in 0 1 0.5; do echo "$l $f"; done; done; } > "$JOBS"

free_mib () { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

done_run () { [ -f "runs/pl/fold$2_mutual$1/metrics_RightLat.json" ]; }

run_one () {  # run_one <lam> <fold> <dev>
    log="logs/pl/mutual_f$2_l$1.log"
    for try in 1 2 3; do
        done_run "$1" "$2" && return 0
        echo "$(date '+%F %T') start lam=$1 fold=$2 on $3 (try $try)"
        if $PY -m cardiomegaly.training.train_mutual --lam "$1" --fold "$2" --device "$3" --num-workers 16 > "$log" 2>&1; then
            echo "$(date '+%F %T') ok    lam=$1 fold=$2 :: $(grep DONE "$log")"; return 0
        fi
        echo "$(date '+%F %T') FAIL  lam=$1 fold=$2 ($(grep -m1 -oE 'OutOfMemory|out of memory|Error.*' "$log" | head -1)) -- retry in 10 min"
        sleep 600
    done
    return 1
}

worker () {  # worker <dev> <pass>
    while :; do
        job=$( (
            flock 9
            n=0
            while read -r lam fold; do
                n=$((n + 1))
                grep -qx "$2:$n" "$CLAIMED" 2>/dev/null && continue
                done_run "$lam" "$fold" && { echo "$2:$n" >> "$CLAIMED"; continue; }
                echo "$2:$n" >> "$CLAIMED"; echo "$lam $fold"; break
            done < "$JOBS"
        ) 9>"$LOCK")
        [ -z "$job" ] && return 0
        set -- "$1" "$2" $job
        while [ "$(free_mib "${1#cuda:}")" -lt "$NEED" ]; do sleep 60; done
        run_one "$3" "$4" "$1"
        sleep 20   # let the run's memory show up before the next free check
    done
}

echo "$(date '+%F %T') MUTUAL QUEUE START"
: > "$CLAIMED"
for pass in 1 2; do
    for k in 1 2; do for g in $GPUS; do worker cuda:$g $pass & sleep 90; done; done
    wait
    echo "$(date '+%F %T') pass $pass finished"
done
missing=$(while read -r l f; do done_run "$l" "$f" || echo "lam=$l fold=$f"; done < "$JOBS")
echo "still failing: ${missing:-none}"
$PY -m cardiomegaly.evaluation.compare_mutual
echo "$(date '+%F %T') MUTUAL QUEUE COMPLETE"
