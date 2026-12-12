#!/bin/sh
# Seed check of the tuned B0 recipe (paper: mean of views over 3 seeds). Seed 42 is the paper model
# (runs/pl/b0hp/lr3e-4_wd1e-2_strong_ema0.997, from run_b0hp_queue.sh); this adds seeds 1 and 2
# -> runs/pl/seedcheck/jpeg_s{1,2}. 30 runs; memory ledger per GPU, OOM retry 10 min x3, finished runs skipped.
# Trimmed from the project's run_bbhires_queue.sh (which also ran other backbones, not used in the paper).
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python}"
GPUS="${GPUS:-0 1}"   # GPU indices to use (nvidia-smi numbering; leave CUDA_VISIBLE_DEVICES unset)
Q=logs/pl/seedcheck_queue; LOCK=$Q.lock; CAP="${GPU_CAP_MIB:-22500}"
mkdir -p logs/pl runs/pl/seedcheck

emit_seed () {  # emit_seed <jpeg|cache> <seed>   (exact ref224 recipe: patience 6, epochs 40)
    c="$1_s$2"; ir=""; [ "$1" = cache ] && ir="--img-root img_cache640"
    for f in 0 1 2 3 4; do for v in DV LeftLat RightLat; do
        echo "seed_${c}_f${f}_$v 2800 runs/pl/seedcheck/$c/fold$f/metrics_$v.json -m cardiomegaly.training.train --view $v --fold $f --outdir runs/pl/seedcheck/$c/fold$f --num-workers 8 --lr 3e-4 --weight-decay 1e-2 --aug strong --ema-decay 0.997 --seed $2 $ir"
    done; done
}
free_mib () { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }
reserve () { ( flock 8
      used=$(awk '{s+=$2} END {print s+0}' $Q.gpu$1 2>/dev/null)
      [ $((used + $3)) -le $CAP ] && [ "$(free_mib $1)" -ge "$3" ] || exit 1
      echo "$2 $3" >> $Q.gpu$1 ) 8>"$LOCK.mem"; }
release () { ( flock 8; grep -v "^$2 " $Q.gpu$1 > $Q.gpu$1.tmp; mv $Q.gpu$1.tmp $Q.gpu$1 ) 8>"$LOCK.mem"; }
run_one () {  # run_one <dev> <name> <need> <donefile> <cmd...>
    dev=$1; name=$2; need=$3; donef=$4; shift 4; g=${dev#cuda:}
    log="logs/pl/seedcheck_${name}.log"
    for try in 1 2 3; do
        [ -f "$donef" ] && return 0
        until reserve $g $name $need; do sleep 30; done
        echo "$(date '+%F %T') start $name on $dev (try $try)"
        if eval "$PY $* --device $dev" > "$log" 2>&1 && [ -f "$donef" ]; then
            release $g $name; echo "$(date '+%F %T') ok    $name :: $(grep -E 'TEST  auc=' "$log" | cut -c1-60)"; return 0
        fi
        release $g $name
        echo "$(date '+%F %T') FAIL  $name ($(grep -m1 -oE 'OutOfMemory|out of memory|Error.*' "$log" | head -n 1)) -- retry in 10 min"
        sleep 600
    done
    return 1
}
worker () {  # worker <dev> <pass> <jobs> <claimed>
    while :; do
        job=$( ( flock 9; n=0
            while read -r name need donef rest; do
                n=$((n + 1)); grep -qx "$2:$n" "$4" 2>/dev/null && continue
                echo "$2:$n" >> "$4"; [ -f "$donef" ] && continue
                echo "$name $need $donef $rest"; break
            done < "$3" ) 9>"$LOCK")
        [ -z "$job" ] && return 0
        eval "run_one $1 $job"; sleep 10
    done
}
run_stage () {  # run_stage <tag>
    jobs=$Q.$1.jobs; claimed=$Q.$1.claimed; : > "$claimed"
    echo "$(date '+%F %T') STAGE $1 START ($(wc -l < "$jobs") jobs)"
    for pass in 1 2; do
        for k in 1 2 3 4 5 6; do for g in $GPUS; do worker cuda:$g $pass "$jobs" "$claimed" & sleep 20; done; done
        wait; echo "$(date '+%F %T') stage $1 pass $pass finished"
    done
    missing=$(while read -r name need donef rest; do [ -f "$donef" ] || echo "$name"; done < "$jobs")
    echo "stage $1 still failing: ${missing:-none}"
}

echo "$(date '+%F %T') SEEDCHECK QUEUE START"
: > $Q.gpu0; : > $Q.gpu1
{ for s in 1 2; do emit_seed jpeg $s; done; } > $Q.S.jobs
run_stage S
$PY -m cardiomegaly.analysis.analyse_bbhires --seedcheck > logs/pl/seedcheck_analysis.out 2>&1; cat logs/pl/seedcheck_analysis.out
echo "$(date '+%F %T') SEEDCHECK QUEUE COMPLETE"
