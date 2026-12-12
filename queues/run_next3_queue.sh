#!/bin/sh
# "Next 3" fusion experiments on B0 (2026-11-06), user's go for proposals 1-3:
#  (3) gmu    trained gate / GMU over FROZEN per-view B0 models (cardiomegaly.training.train_gmu;
#             gate+gmu heads x fit on train|val, all in one job per fold)
#             -> runs/pl/gmu/fold{f}            (fold 0 already done in the smoke test)
#  (1) mv     cardiomegaly.training.train_mv on B0: per-view init + aux loss + residual cross-attn,
#             same 5 variants as the ConvNeXt-S run of 2026-10-06
#             -> runs/pl/fold{f}/*joint_mv-*
#  (2) vdrop  view dropout (p 0.2 / 0.4) for gated attention + bottleneck
#             (cardiomegaly.training.train_joint --view-dropout) -> runs/pl/vdrop/p{p}/fold{f}
# 8 workers (4 per GPU), job starts only if >= NEED MiB free; failed run -> wait
# 10 min, retry up to 3x; pass 2 retries leftovers. Finished runs are skipped,
# so the script can be relaunched.
# Log: logs/pl/run_next3_queue.out (ends "NEXT3 QUEUE COMPLETE"); status ./queues/next3_status.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
GPUS="${GPUS:-0 1}"   # GPU indices to use (nvidia-smi numbering; leave CUDA_VISIBLE_DEVICES unset)
Q=logs/pl/next3_queue; JOBS=$Q.jobs; CLAIMED=$Q.claimed; LOCK=$Q.lock
NEED=6000
TAGV=DV-LeftLat-RightLat
mkdir -p logs/pl
# job line: <name> <done-file> <train script + args (no --device)>
{
for f in 1 2 3 4; do
    echo "gmu_f$f runs/pl/gmu/fold$f/metrics_joint_gmu-gmu-val_$TAGV.json -m cardiomegaly.training.train_gmu --fold $f --num-workers 10"
done
for f in 0 1 2 3 4; do
    for v in "perview xattn 0.5" "perview late 0.5" "perview late 0" "imagenet xattn 0.5" "imagenet late 0.5"; do
        set -- $v
        echo "mv_$1-$2-aux$3_f$f runs/pl/fold$f/metrics_joint_mv-$1-$2-aux$3_$TAGV.json -m cardiomegaly.training.train_mv --backbone effnet_b0 --suffix= --fold $f --init $1 --fusion $2 --aux-weight $3 --num-workers 10"
    done
    for p in 0.2 0.4; do for fu in attention bottleneck; do
        echo "vdrop${p}_${fu}_f$f runs/pl/vdrop/p$p/fold$f/metrics_joint_${fu}_$TAGV.json -m cardiomegaly.training.train_joint --views DV LeftLat RightLat --fusion $fu --fold $f --view-dropout $p --outdir runs/pl/vdrop/p$p/fold$f --num-workers 10"
    done; done
done
} > "$JOBS"

free_mib () { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

run_one () {  # run_one <dev> <name> <donefile> <cmd...>
    dev=$1; name=$2; donef=$3; shift 3
    log="logs/pl/next3_${name}.log"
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

echo "$(date '+%F %T') NEXT3 QUEUE START ($(wc -l < "$JOBS") jobs)"
: > "$CLAIMED"
for pass in 1 2; do
    for k in 1 2 3 4; do for g in $GPUS; do worker cuda:$g $pass & sleep 30; done; done
    wait
    echo "$(date '+%F %T') pass $pass finished"
done
missing=$(while read -r name donef rest; do [ -f "$donef" ] || echo "$name"; done < "$JOBS")
echo "still failing: ${missing:-none}"
echo "$(date '+%F %T') NEXT3 QUEUE COMPLETE"
