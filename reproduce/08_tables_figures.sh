#!/bin/sh
# Table 2 and Figures 1, 2, 4 from results/ (CPU, seconds). Figure 3 (Grad-CAM) comes from 06_vhs_gradcam.sh.
. "$(dirname "$(readlink -f "$0")")/common.sh"
step "Table 2";          $PY scripts/make_table2.py
step "Figures 1, 2, 4";  $PY scripts/make_figures.py
