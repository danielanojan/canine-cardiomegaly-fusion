#!/bin/sh
# TMC + multi-scale cross-attention on B0 (2026-11-06), 30 jobs, runs NEXT TO
# run_next3_queue.sh with 2 workers per GPU (4 total):
#  tmc   cardiomegaly.training.train_tmc: evidential per-view B0 (3 views x 5 folds, DS-combined offline
#        by cardiomegaly.analysis.analyse_tmc) + original joint TMC (5 folds) -> runs/pl/tmc/fold{f}
#  ms    cardiomegaly.training.train_mv --fusion xattn_ms (7x7 + 14x14 cross-view attention), aux 0.5,
#        init perview / imagenet x 5 folds -> runs/pl/fold{f}/*joint_mv-*-xattn_ms-*
# Log logs/pl/run_tmcms_queue.out (ends "TMCMS QUEUE COMPLETE"); status ./queues/tmcms_status.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
GPUS="${GPUS:-0 1}"   # GPU indices to use (nvidia-smi numbering; leave CUDA_VISIBLE_DEVICES unset)
Q=logs/pl/tmcms_queue; JOBS=$Q.jobs; CLAIMED=$Q.claimed; LOCK=$Q.lock
NEED=6000
TAGV=DV-LeftLat-RightLat
mkdir -p logs/pl
# job line: <name> <done-file> <train script + args (no --device)>
{
for f in 0 1 2 3 4; do
    for v in DV LeftLat RightLat; do
        echo "tmc_${v}_f$f runs/pl/tmc/fold$f/metrics_tmc_$v.json -m cardiomegaly.training.train_tmc --views $v --fold $f --num-workers 10"
    done
    echo "tmc_joint_f$f runs/pl/tmc/fold$f/metrics_tmc_joint_$TAGV.json -m cardiomegaly.training.train_tmc --views DV LeftLat RightLat --fold $f --num-workers 10"
    for init in perview imagenet; do
        echo "ms_${init}_f$f runs/pl/fold$f/metrics_joint_mv-$init-xattn_ms-aux0.5_$TAGV.json -m cardiomegaly.training.train_mv --backbone effnet_b0 --suffix= --fold $f --init $init --fusion xattn_ms --aux-weight 0.5 --num-workers 10"
    done
done
} > "$JOBS"

free_mib () { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

run_one () {  # run_one <dev> <name> <donefile> <cmd...>
    dev=$1; name=$2; donef=$3; shift 3
    log="logs/pl/tmcms_${name}.log"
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

echo "$(date '+%F %T') TMCMS QUEUE START ($(wc -l < "$JOBS") jobs)"
: > "$CLAIMED"
for pass in 1 2; do
    for k in 1 2; do for g in $GPUS; do worker cuda:$g $pass & sleep 30; done; done
    wait
    echo "$(date '+%F %T') pass $pass finished"
done
missing=$(while read -r name donef rest; do [ -f "$donef" ] || echo "$name"; done < "$JOBS")
echo "still failing: ${missing:-none}"
echo "$(date '+%F %T') TMCMS QUEUE COMPLETE"
