#!/bin/sh
# Automated VHS / CTR baseline (Table 1) and the Grad-CAM figure (Figure 3).
. "$(dirname "$(readlink -f "$0")")/common.sh"
step "VHS/CTR baseline"
echo "  separate detectron2 environment: follow vhs_baseline/README.md (writes vhs_baseline/out/vhs_ctr_per_image.csv)"
step "Grad-CAM figure (tuned B0, fold 0)"
mkdir -p figures
$PY -m cardiomegaly.explain.gradcam_paper --out figures/fig_gradcam.pdf
