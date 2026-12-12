#!/bin/bash
# Level 2 metadata-injection queue (2026-11-27): 5 fusions x 5 folds x 3 views = 75 runs of cardiomegaly.training.train_meta
# (v2, 2026-11-27 09:55: PAR 4->8; waits for runs already in flight instead of duplicating)
# GPU 1 ONLY, 8 parallel, 6 loader workers each. Disconnect-safe: launch with nohup setsid.
# Log: logs/pl/run_metal2_queue.out (ends "METAL2 QUEUE COMPLETE"); status ./queues/metal2_status.sh
# Stop: kill -- -$(cat logs/pl/metal2_queue.pgid)
cd "$(dirname "$(readlink -f "$0")")/.."
PY="${PY:-python}"
DEV="${DEV:-cuda:0}"; PAR="${PAR:-8}"
mkdir -p logs/pl/metal2 runs/pl/metal2
ps -o pgid= $$ | tr -d ' ' > logs/pl/metal2_queue.pgid
run_one () {
    fu=$1; f=$2; v=$3; out=runs/pl/metal2/$fu/fold$f; done=$out/metrics_$v.json; log=logs/pl/metal2/${fu}_f${f}_$v.log
    for try in 1 2 3; do
        while pgrep -f "cardiomegaly.training.train_meta --view $v --fold $f --fusion $fu " >/dev/null; do sleep 30; done
        [ -f $done ] && return 0
        echo "$(date '+%F %T') start ${fu}_f${f}_$v (try $try)"
        if $PY -m cardiomegaly.training.train_meta --view $v --fold $f --fusion $fu --outdir $out --device $DEV --num-workers 6 > $log 2>&1 && [ -f $done ]; then
            echo "$(date '+%F %T') ok    ${fu}_f${f}_$v :: $(grep -E 'TEST auc' $log)"; return 0
        fi
        echo "$(date '+%F %T') FAIL  ${fu}_f${f}_$v ($(grep -m1 -oE 'out of memory|OutOfMemory|Error.*' $log | head -1)) -- retry in 10 min"
        sleep 600
    done
}
export -f run_one; export PY DEV
echo "$(date '+%F %T') METAL2 QUEUE START (v2, PAR 8)"
for f in 0 1 2 3 4; do for fu in none concat film xattn offset; do for v in DV LeftLat RightLat; do echo "$fu $f $v"; done; done; done \
  | xargs -P $PAR -L 1 bash -c 'run_one $0 $1 $2'
echo "$(date '+%F %T') all runs finished; analysing"
$PY -m cardiomegaly.analysis.analyse_metal2 > logs/pl/metal2_analysis.out 2>&1
echo "$(date '+%F %T') METAL2 QUEUE COMPLETE"
