#!/bin/bash
# Retrain the paper model (tuned EfficientNet-B0, 3 per-view models x 5 folds) from scratch
# into a fresh directory and compare its pooled test AUC (mean of views) with the original
# run (runs/pl/b0hp/lr3e-4_wd1e-2_strong_ema0.997, 0.871; seed SD ~0.003).
# Usage: [PY=python] [DEV=cuda:0] [PAR=5] [OUT=runs/repro/paper_b0] bash reproduce/verify_paper_model.sh
# Disconnect-safe: nohup setsid bash reproduce/verify_paper_model.sh > logs/repro_paper_b0.out 2>&1 &
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
PY="${PY:-python}"; DEV="${DEV:-cuda:0}"; PAR="${PAR:-5}"; OUT="${OUT:-runs/repro/paper_b0}"
REC="--lr 3e-4 --weight-decay 1e-2 --aug strong --ema-decay 0.997"
mkdir -p "$OUT" logs/repro
echo "$(date '+%F %T') START $OUT on $DEV, $PAR parallel"
jobs_list () { for f in 0 1 2 3 4; do for v in DV LeftLat RightLat; do echo "$f $v"; done; done; }
run_one () {
  f=$1; v=$2; d="$OUT/fold$f"; mkdir -p "$d"
  [ -f "$d/metrics_$v.json" ] && { echo "skip f$f $v"; return; }
  for try in 1 2 3; do
    if $PY -m cardiomegaly.training.train --view $v --fold $f --outdir "$d" --device $DEV --num-workers 8 $REC \
         > "logs/repro/paper_b0_f${f}_$v.log" 2>&1 && [ -f "$d/metrics_$v.json" ]; then
      echo "$(date '+%F %T') ok   f$f $v"; return; fi
    echo "$(date '+%F %T') FAIL f$f $v (try $try), retry in 10 min"; sleep 600
  done
}
export -f run_one; export PY DEV OUT REC
jobs_list | xargs -P "$PAR" -n 2 bash -c 'run_one "$@"' _
echo "$(date '+%F %T') TRAINING DONE"
$PY reproduce/compare_runs.py runs/pl/b0hp/lr3e-4_wd1e-2_strong_ema0.997 "$OUT"
echo "REPRO PAPER B0 COMPLETE"
