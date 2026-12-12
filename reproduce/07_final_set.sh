#!/bin/sh
# All paper numbers on the final 2,147-study set (CPU, ~15 min, plus one GPU inference pass;
# SKIP_GPU=1 skips it, e.g. without the model checkpoints).
#
# One study (UVH 167245) was removed on 2026-11-27 after its grade conflicted between two sources. The models of
# steps 01-04 had already been trained on the 2,148-study split; they are NOT retrained. Instead the study is
# removed from a copy of their stored predictions and the analyses are re-run on that copy, so every number in
# the paper refers to the same 2,147 studies. Results go to results/ (the files used by scripts/make_table2.py
# and scripts/make_figures.py). The Level 1/2 metadata results were produced on the current split already.
. "$(dirname "$(readlink -f "$0")")/common.sh"
DEV="${DEV:-cuda:0}"
F=final_set
mkdir -p results "$F"
step "copy runs/ without checkpoints -> $F/runs, remove the study"
rsync -a --delete --exclude '*.pt' runs/ "$F/runs/"
cp splits_current.csv "$F/splits.csv"
ln -sfn ../cardiomegaly "$F/cardiomegaly"
for x in labels_per_image.csv "${CARDIO_LABELS_SRC:-Charlie_labels.csv}"; do [ -e "$x" ] && ln -sf "../$x" "$F/$x"; done
$PY scripts/exclude_study.py --root "$F/runs" --uvh 167245

step "re-run the analyses on the copy"
( cd "$F" && export PYTHONPATH="$PWD" &&
  $PY -m cardiomegaly.fusion.fusion_cv --suffix "" &&
  $PY -m cardiomegaly.evaluation.compare_mutual &&
  $PY -m cardiomegaly.analysis.analyse_next3 &&
  $PY -m cardiomegaly.analysis.analyse_rsf &&
  $PY -m cardiomegaly.analysis.analyse_tmc &&
  $PY -m cardiomegaly.analysis.analyse_b0hp &&
  $PY -m cardiomegaly.evaluation.ceiling_check &&
  $PY -m cardiomegaly.analysis.analyse_bbhires --seedcheck &&
  ATTN_OUT=runs/attention_analysis $PY -m cardiomegaly.analysis.analyse_attention &&
  $PY ../scripts/final_set_extra.py ../results/final_set_extra.json &&
  $PY ../scripts/diversity_stats.py ../results/diversity_stats.json &&
  $PY ../scripts/oppoint_stats.py ../results/oppoint_stats.json ) || { echo "analysis failed"; exit 1; }

step "permutation importance (GPU inference with the trained joint models, current split)"
if [ "${SKIP_GPU:-0}" = 1 ]; then
  echo "  SKIP_GPU=1: keeping results/view_ablation.json as it is"
  [ -f results/view_ablation.json ] && cp results/view_ablation.json "$F/runs/attention_analysis/"
else
  use_split current
  ATTN_OUT="$F/runs/attention_analysis" $PY -m cardiomegaly.evaluation.view_ablation --device $DEV
fi

step "VHS / CTR baseline on the final set"
if [ -f vhs_baseline/out/vhs_ctr_per_image.csv ]; then
  mkdir -p "$F/vhs_baseline/out"
  cp vhs_baseline/map_to_results.py "$F/vhs_baseline/"; cp vhs_baseline/out/vhs_ctr_per_image.csv "$F/vhs_baseline/out/"
  $PY scripts/exclude_study.py --root "$F/vhs_baseline/out" --uvh 167245
  ( cd "$F/vhs_baseline" && PYTHONPATH="$PWD/.." $PY map_to_results.py ) > results/vhs_ctr.txt 2>/dev/null
else
  echo "  vhs_baseline/out/vhs_ctr_per_image.csv not found -- run the VHS baseline first (06), skipping"
fi

step "collect results"
cp "$F"/runs/pl/fusion_cv.json "$F"/runs/pl/mutual_cv.json "$F"/runs/pl/b0hp/ceiling_check.json \
   "$F"/runs/pl/bbhires/seedcheck.json results/
cp "$F"/runs/attention_analysis/next3.json "$F"/runs/attention_analysis/rsf.json "$F"/runs/attention_analysis/tmc.json \
   "$F"/runs/attention_analysis/attention_summary.json "$F"/runs/attention_analysis/view_ablation.json results/
cp runs/attention_analysis/attention_hp.json results/          # fold-0 seed check: fold 0 never contained the study
cp runs/pl/fold0/fusion_compare.json results/fusion_level_pilot_fold0.json   # fold-0 pilot (step 02), unaffected likewise
cp runs/pl/clinical/clinical_b0_strong_ema.json runs/pl/catfusion/catfusion_l1.json runs/pl/metal2/metal2.json results/
echo "FINAL SET COMPLETE -> results/"
