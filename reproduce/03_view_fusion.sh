#!/bin/sh
# Table 2: the 15 view-fusion strategies, 5-fold, base recipe; attention seed check (Figure 2b).
. "$(dirname "$(readlink -f "$0")")/common.sh"
use_split old
DEV="${DEV:-cuda:0}"
step "joint fusion strategies (early/mid/mean/max/gated attention)"; PY=$PY sh queues/run_fusion_cv.sh $DEV b0
$PY -m cardiomegaly.fusion.fusion_cv --suffix ""
step "QMF-style confidence gating (CPU)";        $PY -m cardiomegaly.fusion.qmf_check
step "cross-view mutual distillation + co-training control"; PY=$PY bash queues/run_mutual_queue.sh
step "attention fusion: cross-view, CLS transformer, bottleneck"; PY=$PY bash queues/run_attn_queue.sh
for f in 0 1 2 3 4; do $PY -m cardiomegaly.evaluation.dump_attention --fold $f --fusion attention; done
step "attention seed check (fold 0, 4 seeds) + HP sweep"; PY=$PY bash queues/run_attn_hp_queue.sh
step "GMU / softmax gate, per-view-init cross-attention, view dropout"; PY=$PY bash queues/run_next3_queue.sh
step "TMC (separate + joint)";                  PY=$PY bash queues/run_tmcms_queue.sh
step "reliability-supervised fusion + stacking"; PY=$PY bash queues/run_rsf_queue.sh
