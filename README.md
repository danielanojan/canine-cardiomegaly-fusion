# When Averaging Is Enough: Multi-View and Clinical-Metadata Fusion for Cardiomegaly Detection in Canine Thoracic Radiographs

Code to reproduce every number, table and figure of the MIDL 2027 paper (under review).

We compare 15 learned view-fusion strategies and 52 ways of adding clinical metadata against the simplest
option, the **mean of three independently trained per-view EfficientNet-B0 probabilities**, on 2,147 canine
three-view thoracic radiographic studies (dorsoventral DV, left lateral LL, right lateral RL). All
methods share the same backbone, dog-level 5-fold cross-validation, validation-only model selection and
dog-level paired bootstrap tests.

| Result (pooled out-of-fold test set, n = 2,147) | AUC |
|---|---|
| Best single view (tuned) | 0.837 |
| **Mean of the three views (tuned recipe, paper model)** | **0.872** [0.852, 0.891] |
| Best learned view fusion (TMC, separate views; base recipe, reference 0.858) | 0.861 (+0.003, n.s.) |
| Every jointly trained fusion model (base recipe) | 0.817–0.856 (5 of 8 significantly worse) |
| Best metadata configuration (linear, referral history) | 0.880 (+0.008, n.s. after Holm) |
| Automated VHS / CTR (Mekonnen et al., 2025) | 0.663 / 0.771 |

## Repository layout

| path | contents |
|---|---|
| `cardiomegaly/` | Python package: `data/` (labels, splits, metadata), `training/` (per-view, joint, fusion, metadata models), `fusion/` (score-level fusion, metadata fusion), `evaluation/` (pooling, bootstrap, permutation importance), `analysis/` (per-experiment analyses), `explain/` (Grad-CAM) |
| `queues/` | resumable multi-GPU queue scripts, one per experiment batch (finished runs are skipped, OOM-retry) |
| `reproduce/` | numbered steps `00`–`08` that re-run the paper end to end, plus verification tools |
| `scripts/` | final-set evaluation helpers, Table 2 and figure builders |
| `results/` | the result files behind the paper's numbers (aggregate metrics only, no patient data) |
| `vhs_baseline/` | automated VHS/CTR baseline (third-party models, separate environment) |
| `docs/PAPER_MAP.md` | where every table, figure and number in the paper comes from |

## Setup

```bash
conda env create -f environment.yml && conda activate cardiomegaly-fusion   # Python 3.9, PyTorch 2.8, CUDA 12.8
# or: pip install -r requirements.txt
pip install -e .            # optional; the reproduce/ scripts set PYTHONPATH themselves
```

All commands run from the repository root. One B0 run at 224 px takes about 10–15 min on an RTX 4090.

## Data

The radiographs, labels and clinical records belong to UCD Veterinary Hospital and contain owner and patient
identifiers, so they are not included. They are available from the authors on reasonable request, subject to
approval. The code expects, in the repository root (or via environment variables):

| what | default | variable |
|---|---|---|
| radiographs, one JPEG per view, named `<study>_THORAXDV.jpg`, `..._THORAXLEFTLAT.jpg`, `..._THORAXRIGHTLAT.jpg` | `Veterinarysample5/` | `CARDIO_IMAGES` |
| label sheet (CSV: `UVH ID`, `Cardiomegaly Grade`, `Breed`, `File Root`, one column per view) | see `cardiomegaly/paths.py` | `CARDIO_LABELS_SRC` |
| clinical records (pre-imaging fields, referral history) | `Thorax_db.xlsx` | `THORAX_DB` |

## Reproducing the paper

| step | script | what it produces | paper |
|---|---|---|---|
| 0 | `reproduce/00_data.sh` | labels, both split versions, metadata mapping | Section 3 |
| 1 | `reproduce/01_base_per_view.sh` | base-recipe per-view models, joint concatenation | Table 1 (Base), Table 2 |
| 2 | `reproduce/02_fusion_level_pilot.sh` | one-fold pilot of early / intermediate / late fusion | Section 6.2 |
| 3 | `reproduce/03_view_fusion.sh` | the 15 view-fusion strategies, attention seed check | Table 2, Figure 2 |
| 4 | `reproduce/04_tuned_b0.sh` | 195-run sweep, paper model, ceiling analysis, seeds | Table 1 (Tuned), Section 6.2 |
| 5 | `reproduce/05_metadata.sh` | Level 1 (48) and Level 2 (4 + control) metadata fusion | Section 6.3, Table 3 |
| 6 | `reproduce/06_vhs_gradcam.sh` | VHS/CTR baseline, Grad-CAM | Table 1, Figure 3 |
| 7 | `reproduce/07_final_set.sh` | all numbers on the final 2,147-study set → `results/` | everything |
| 8 | `reproduce/08_tables_figures.sh` | Table 2 and Figures 1, 2, 4 from `results/` | Table 2, Figures 1, 2, 4 |

Set `DEV=cuda:N` for single-GPU steps and `GPUS="0 1"` for the queues (one GPU: `DEV=cuda:0 GPUS=0`).
Every training script skips runs whose metrics file exists, so any step can be re-launched after a crash.
Steps 1–5 train several hundred models; steps 7–8 need only the stored predictions and take minutes.

**Why step 7 exists.** One study (UVH 167245) was removed after its grade was found to conflict between two
label sources. The models of steps 1–4 had already been trained on the 2,148-study split. Rather than retrain,
step 7 removes the study from a copy of their stored predictions and re-runs the analyses, so every number in
the paper refers to the same 2,147 studies. Steps 1–4 therefore use the 2,148-study split for training
(`use_split old` in `reproduce/common.sh`), and the Level 2 metadata models were trained on the 2,147-study split.

**What reproduces exactly.** Data preparation and splits are byte-identical. Everything computed from stored
predictions (pooling, fusion rules, stacking, bootstrap CIs, P values, Holm correction, metadata fusion) is
deterministic: `python reproduce/verify_analyses.py` re-runs the analyses in a copy of the repository and
compares every number with the stored result files. GPU training is reproducible within seed noise (cuDNN and
mixed precision are non-deterministic): three seeds of the paper recipe give 0.872 / 0.870 / 0.867, and
`bash reproduce/verify_paper_model.sh` retrains the paper model from scratch and compares it with the original.

## Citation

See `CITATION.cff` (the paper is under review at MIDL 2027).

## License

MIT (see `LICENSE`). The VHS/CTR baseline uses third-party code and weights under their own licenses
(`vhs_baseline/README.md`).
