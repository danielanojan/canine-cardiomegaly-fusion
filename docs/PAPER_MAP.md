# Where each result in the paper comes from

All numbers refer to the final 2,147-study set and are read from `results/` (written by
`reproduce/07_final_set.sh`). The training step that produced the underlying predictions is given in brackets.

## Section 3 (Data)
| item | source |
|---|---|
| 2,147 studies, 1,933 dogs, grade counts, 424 positives (19.7%) | `splits_current.csv` (`reproduce/00_data.sh`) |
| 16 metadata fields | `cardiomegaly/data/meta_features.py` |
| augmentation (no horizontal flips) | `build_transforms` in `cardiomegaly/training/train.py` (base = `light`, tuned = `strong`) |

## Table 1 (baselines)
| item | source |
|---|---|
| Base AUC per view and mean | `results/fusion_cv.json` → `single: *`, `late_score: mean` [01] |
| Tuned AUC, Se, Sp, MCC at the validation Youden threshold | `results/oppoint_stats.json` → `tuned` [04] |
| Mean of views 0.872 [0.852, 0.891], +0.014 (P = 0.005) vs base | `results/seedcheck.json` → `runs/pl/b0hp/...` [04] |
| Three seeds 0.870 ± 0.002 | `results/seedcheck.json` → `summary.jpeg` [04] |
| Metadata only 0.732 | `results/clinical_b0_strong_ema.json` [05] |
| Automated VHS 0.663 (2,055 studies) / CTR 0.771 | `results/vhs_ctr.txt` [06] |

## Section 6.2 and Table 2 (view fusion)
| item | source |
|---|---|
| Fusion-level pilot (fold 0) | `results/fusion_level_pilot_fold0.json` [02]; fold 0 never contained the removed study |
| Table 2 | `python scripts/make_table2.py` from `fusion_cv.json`, `mutual_cv.json`, `next3.json`, `rsf.json`, `tmc.json`, `final_set_extra.json` [01, 03] |
| TMC +0.003 (P = 0.55) | `results/tmc.json` → `fusion.tmc_separate` |
| Equal weights optimal (0.8719 vs 0.8718), oracle 0.975, 43 of 424 missed (38 mild) | `results/ceiling_check.json` [04] |

## Section 6.3 and Table 3 (metadata)
| item | source |
|---|---|
| Level 1, 48 configurations, Holm | `results/catfusion_l1.json` [05] |
| Referral-history gain +0.008, cardiac-flag prevalence | `results/clinical_b0_strong_ema.json` [05] |
| Table 3 (Level 2), blanked metadata | `results/metal2.json` [05] |

## Section 6.4 and Figures 2–3 (contribution)
| item | source |
|---|---|
| Permutation-importance shares (0.33/0.37/0.31; joint DV 0.00–0.24) | `results/view_ablation.json` [03, GPU inference in 07] |
| Most-attended view = most correct view in 33–39% | `results/attention_summary.json` [03] |
| DV attention across four seeds (0.04–0.63), Figure 2b | `results/attention_hp.json` → `seed_check` (fold 0) [03] |
| Figure 2 | `python scripts/make_figures.py` |
| Figure 3 (Grad-CAM) | `python -m cardiomegaly.explain.gradcam_paper` [06] |

## Section 6.5 and Figure 4 (mechanism)
| item | source |
|---|---|
| View-logit correlations, averaging gains, single-view accuracy | `results/diversity_stats.json` (`scripts/diversity_stats.py`) [01, 03, 04, 05] |
| Figure 4 | `python scripts/make_figures.py` |

## Figure 1
Schematic, drawn by `scripts/make_figures.py` (no data).
