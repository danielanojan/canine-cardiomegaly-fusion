#!/bin/sh
# B0 own-hyperparameter sweep (2026-11-06). Per-view B0 (cardiomegaly.training.train), all 5 folds x 3 views.
#  Stage A: LR {3e-5,1e-4,3e-4} x WD {1e-4,1e-2,5e-2}  (9 cells x 15 = 135 runs;
#           lr1e-4_wd1e-4 = re-run of the baseline settings -> run-to-run noise)
#  Select:  cardiomegaly.analysis.analyse_b0hp --select-stage-a (mean over folds of val AUC of 3-view mean)
#  Stage B: at the val-best LR/WD: EMA 0.99, EMA 0.997, strong aug, strong aug + EMA 0.997
#           (4 x 15 = 60 runs)
#  Then:    cardiomegaly.analysis.analyse_b0hp -> runs/pl/b0hp/b0hp.json
# 6 workers per GPU, job starts only if >= NEED MiB free; failed run -> wait 10 min,
# retry up to 3x; pass 2 retries leftovers. Finished runs are skipped (relaunchable).
# Log: logs/pl/run_b0hp_queue.out (ends "B0HP QUEUE COMPLETE"); status ./queues/b0hp_status.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
GPUS="${GPUS:-0 1}"   # GPU indices to use (nvidia-smi numbering; leave CUDA_VISIBLE_DEVICES unset)
Q=logs/pl/b0hp_queue; LOCK=$Q.lock
NEED=4500
mkdir -p logs/pl runs/pl/b0hp

emit () {  # emit <cfg> <extra -m cardiomegaly.training.train args>
    cfg=$1; shift
    for f in 0 1 2 3 4; do for v in DV LeftLat RightLat; do
        echo "${cfg}_f${f}_$v runs/pl/b0hp/$cfg/fold$f/metrics_$v.json -m cardiomegaly.training.train --view $v --fold $f --outdir runs/pl/b0hp/$cfg/fold$f --num-workers 8 $*"
    done; done
}

free_mib () { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

run_one () {  # run_one <dev> <name> <donefile> <cmd...>
    dev=$1; name=$2; donef=$3; shift 3
    log="logs/pl/b0hp_${name}.log"
    for try in 1 2 3; do
        [ -f "$donef" ] && return 0
        echo "$(date '+%F %T') start $name on $dev (try $try)"
        if eval "$PY $* --device $dev" > "$log" 2>&1 && [ -f "$donef" ]; then
            echo "$(date '+%F %T') ok    $name :: $(grep -E 'DONE|TEST  auc=' "$log" | tr '\n' ' ' | cut -c1-200)"; return 0
        fi
        echo "$(date '+%F %T') FAIL  $name ($(grep -m1 -oE 'OutOfMemory|out of memory|Error.*' "$log" | head -n 1)) -- retry in 10 min"
        sleep 600
    done
    return 1
}

worker () {  # worker <dev> <pass> <jobs> <claimed>
    while :; do
        job=$( (
            flock 9
            n=0
            while read -r name donef rest; do
                n=$((n + 1))
                grep -qx "$2:$n" "$4" 2>/dev/null && continue
                echo "$2:$n" >> "$4"
                [ -f "$donef" ] && continue
                echo "$name $donef $rest"; break
            done < "$3"
        ) 9>"$LOCK")
        [ -z "$job" ] && return 0
        while [ "$(free_mib "${1#cuda:}")" -lt "$NEED" ]; do sleep 60; done
        eval "run_one $1 $job"
        sleep 15
    done
}

run_stage () {  # run_stage <tag>
    jobs=$Q.$1.jobs; claimed=$Q.$1.claimed
    echo "$(date '+%F %T') STAGE $1 START ($(wc -l < "$jobs") jobs)"
    : > "$claimed"
    for pass in 1 2; do
        for k in 1 2 3 4 5 6; do for g in $GPUS; do worker cuda:$g $pass "$jobs" "$claimed" & sleep 20; done; done
        wait
        echo "$(date '+%F %T') stage $1 pass $pass finished"
    done
    missing=$(while read -r name donef rest; do [ -f "$donef" ] || echo "$name"; done < "$jobs")
    echo "stage $1 still failing: ${missing:-none}"
}

echo "$(date '+%F %T') B0HP QUEUE START"
{ for lr in 3e-5 1e-4 3e-4; do for wd in 1e-4 1e-2 5e-2; do
    emit "lr${lr}_wd${wd}" --lr $lr --weight-decay $wd
done; done; } > $Q.A.jobs
run_stage A

set -- $($PY -m cardiomegaly.analysis.analyse_b0hp --select-stage-a)
LR=$1; WD=$2; B="lr${LR}_wd${WD}"
echo "$(date '+%F %T') stage A val-best: $B"
{
emit "${B}_ema0.99"         --lr $LR --weight-decay $WD --ema-decay 0.99
emit "${B}_ema0.997"        --lr $LR --weight-decay $WD --ema-decay 0.997
emit "${B}_strong"          --lr $LR --weight-decay $WD --aug strong
emit "${B}_strong_ema0.997" --lr $LR --weight-decay $WD --aug strong --ema-decay 0.997
} > $Q.B.jobs
run_stage B

$PY -m cardiomegaly.analysis.analyse_b0hp > logs/pl/b0hp_analysis.out 2>&1
tail -n 20 logs/pl/b0hp_analysis.out
echo "$(date '+%F %T') B0HP QUEUE COMPLETE"
