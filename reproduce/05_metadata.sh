#!/bin/sh
# Section 6.3: clinical metadata. Level 1 (score level, 48 configurations) uses out-of-fold train logits of the
# tuned per-view models; Level 2 (end-to-end, 4 injections + matched control) retrains the per-view networks.
. "$(dirname "$(readlink -f "$0")")/common.sh"
use_split old
step "OOF train logits of the tuned B0 (45 runs)"; PY=$PY bash queues/run_oofnew_queue.sh
use_split current
step "metadata-only baseline + referral-history fusion"; $PY -m cardiomegaly.fusion.fusion_clinical
step "Level 1: 12 methods x 4 feature groups";            $PY -m cardiomegaly.fusion.fusion_cat_l1 --jobs 12
step "Level 2: concat / FiLM / cross-attention / offset + control (75 runs)"; PY=$PY bash queues/run_metal2_queue2.sh
