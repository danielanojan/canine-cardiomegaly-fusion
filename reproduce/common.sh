# Sourced by every reproduce/*.sh. Run from anywhere; everything executes in the repo root.
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
export PY="${PY:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs/pl logs/sub logs/repro
step () { echo; echo "$(date '+%F %T') ### $*"; }
# GPUs: DEV (default cuda:0) for single-device scripts, GPUS (default "0 1") for the multi-GPU
# queues; on one GPU: DEV=cuda:0 GPUS=0. Every training script skips runs whose metrics file exists,
# so any step can be re-launched after a crash.

# Two versions of the cross-validation split (both written byte-identically by 00_data.sh):
#   old     = splits_pre20261127.csv, 2,148 studies: the split the models in steps 01-04 (and the OOF
#             runs of step 05) were trained on, before one study's grade was found to conflict
#   current = splits_current.csv,     2,147 studies: UVH 167245 removed (same folds otherwise); used to
#             train the Level 2 metadata models and for ALL numbers in the paper (step 07)
# Training scripts read splits.csv, so use_split copies the right version there.
use_split () {
  src="splits_current.csv"; [ "$1" = old ] && src="splits_pre20261127.csv"
  [ -f "$src" ] || { echo "missing $src -- run reproduce/00_data.sh first"; exit 1; }
  cp "$src" splits.csv; echo "split: $1 ($src -> splits.csv)"
}
