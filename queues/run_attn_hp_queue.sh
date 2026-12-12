#!/bin/sh
# Attention fusion follow-ups, B0 (2026-11-05). 72 runs of cardiomegaly.training.train_joint:
#  (a) seed check: fold 0, seeds 1 2 3 x {attention, xview, cls_tf, bottleneck}
#      -> runs/pl/seeds/s{seed}/fold0   (seed 42 = the main runs in runs/pl/fold0)
#  (b) HP sweep, all 5 folds x 4 methods x 3 configs -> runs/pl/hp/{cfg}/fold{f}
#      lr_lo  backbone LR 5e-5 (default 1e-4)
#      lr_hi  backbone LR 2e-4
#      reg    attention dropout 0.3 + half-size head (dim 128; gated hidden 64)
#      config is chosen per method on mean VAL AUC (default config included);
#      test is only read for the chosen one (cardiomegaly.analysis.analyse_attention_hp).
# 8 workers (4 per GPU), start only if >= NEED MiB free; OOM/failed run -> wait
# 10 min, retry up to 3x; pass 2 retries leftovers. Done runs (metrics json)
# are skipped, so the script can be relaunched.
# Log: logs/pl/run_attn_hp_queue.out (ends "ATTN HP QUEUE COMPLETE");
# status: ./queues/attn_hp_status.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
GPUS="${GPUS:-0 1}"   # GPU indices to use (nvidia-smi numbering; leave CUDA_VISIBLE_DEVICES unset)
Q=logs/pl/attn_hp_queue; JOBS=$Q.jobs; CLAIMED=$Q.claimed; LOCK=$Q.lock
NEED=5000
TAGV=DV-LeftLat-RightLat
mkdir -p logs/pl
# job line: <name> <fusion> <fold> <outdir> <extra args...>
{
for s in 1 2 3; do for fu in attention xview cls_tf bottleneck; do
    echo "seed$s $fu 0 runs/pl/seeds/s$s/fold0 --seed $s"; done; done
for f in 0 1 2 3 4; do for fu in attention xview cls_tf bottleneck; do
    echo "lr_lo $fu $f runs/pl/hp/lr_lo/fold$f --lr 5e-5"
    echo "lr_hi $fu $f runs/pl/hp/lr_hi/fold$f --lr 2e-4"
    if [ "$fu" = attention ]; then dim=64; else dim=128; fi
    echo "reg $fu $f runs/pl/hp/reg/fold$f --attn-dropout 0.3 --attn-dim $dim"
done; done
} > "$JOBS"

free_mib () { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

done_run () { [ -f "$2/metrics_joint_$1_$TAGV.json" ]; }  # <fusion> <outdir>

run_one () {  # run_one <dev> <name> <fusion> <fold> <outdir> <extra...>
    dev=$1; name=$2; fu=$3; fold=$4; out=$5; shift 5
    log="logs/pl/attnhp_${name}_${fu}_f${fold}.log"
    mkdir -p "$out"
    for try in 1 2 3; do
        done_run "$fu" "$out" && return 0
        echo "$(date '+%F %T') start $name $fu fold=$fold on $dev (try $try)"
        if $PY -m cardiomegaly.training.train_joint --views DV LeftLat RightLat --fusion "$fu" --fold "$fold" \
               --device "$dev" --num-workers 10 --outdir "$out" "$@" > "$log" 2>&1; then
            echo "$(date '+%F %T') ok    $name $fu fold=$fold :: $(grep TEST "$log")"; return 0
        fi
        echo "$(date '+%F %T') FAIL  $name $fu fold=$fold ($(grep -m1 -oE 'OutOfMemory|out of memory|Error.*' "$log" | head -1)) -- retry in 10 min"
        sleep 600
    done
    return 1
}

worker () {  # worker <dev> <pass>
    while :; do
        job=$( (
            flock 9
            n=0
            while read -r name fu fold out rest; do
                n=$((n + 1))
                grep -qx "$2:$n" "$CLAIMED" 2>/dev/null && continue
                done_run "$fu" "$out" && { echo "$2:$n" >> "$CLAIMED"; continue; }
                echo "$2:$n" >> "$CLAIMED"; echo "$name $fu $fold $out $rest"; break
            done < "$JOBS"
        ) 9>"$LOCK")
        [ -z "$job" ] && return 0
        while [ "$(free_mib "${1#cuda:}")" -lt "$NEED" ]; do sleep 60; done
        run_one "$1" $job
        sleep 20
    done
}

echo "$(date '+%F %T') ATTN HP QUEUE START"
: > "$CLAIMED"
for pass in 1 2; do
    for k in 1 2 3 4; do for g in $GPUS; do worker cuda:$g $pass & sleep 30; done; done
    wait
    echo "$(date '+%F %T') pass $pass finished"
done
missing=$(while read -r name fu f out rest; do done_run "$fu" "$out" || echo "$name $fu fold=$f"; done < "$JOBS")
echo "still failing: ${missing:-none}"
echo "$(date '+%F %T') ATTN HP QUEUE COMPLETE"
