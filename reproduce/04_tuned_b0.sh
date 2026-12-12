#!/bin/sh
# Tuned recipe (Table 1 "Tuned" column, the paper model): 195-run B0 sweep selected on validation AUC,
# ceiling analysis (oracle view, best fixed weights, missed positives) and two extra seeds.
. "$(dirname "$(readlink -f "$0")")/common.sh"
use_split old
step "B0 HP sweep (stage A grid, val-selected stage B)"; PY=$PY bash queues/run_b0hp_queue.sh
$PY -m cardiomegaly.evaluation.ceiling_check
step "seed check (seeds 1, 2)";                          PY=$PY bash queues/run_seedcheck_queue.sh
