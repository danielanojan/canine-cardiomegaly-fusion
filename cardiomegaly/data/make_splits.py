"""Assign every study to one of 5 cross-validation folds, split by PATIENT.

Some patients have up to 6 studies over the years; all studies (and all views)
of a patient land in the same fold, so no model is ever tested on a dog it has
seen in training. Folds are stratified by the patient's worst grade on file.

Protocol downstream (train.py): test = --fold, val = (fold+1) % 5, train = rest.
Fold 0 is the canonical holdout used outside cross-validation.

Output: splits.csv with one row per study (uvh_id, patient, grade, cv_fold).

Exclusions (applied AFTER fold assignment, so every other study keeps its fold):
  UVH 167245 -- dropped 2026-11-27 (grade conflict with Thorax_db: ours Moderate, DB Severe).
Results produced before 2026-11-27 used the split WITH this study (2,148 studies);
regenerate that version with  python -m cardiomegaly.data.make_splits --no-exclude.
"""
import argparse
import re

import pandas as pd
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_FOLDS = 5
EXCLUDE_UVH = [167245]
GRADE_ORDER = ["No cardiomegaly", "Mild cardiomegaly",
               "Moderate cardiomegaly", "Severe cardiomegaly"]


def patient_key(filename: str) -> str:
    m = re.match(r"(.+)_CR_\d{4}-\d{2}-\d{2}_", filename)
    return m.group(1) if m else filename


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exclude", action="store_true",
                    help="keep EXCLUDE_UVH (reproduces the pre-2026-11-27 split)")
    ap.add_argument("--out", default="splits.csv")
    args = ap.parse_args()
    df = pd.read_csv("labels_per_image.csv")
    df["patient"] = df["filename"].map(patient_key)

    studies = (df.groupby("uvh_id")
                 .agg(patient=("patient", "first"), grade=("grade", "first"))
                 .reset_index())

    rank = {g: i for i, g in enumerate(GRADE_ORDER)}
    patients = (studies.assign(grank=studies["grade"].map(rank))
                       .groupby("patient")["grank"].max()
                       .reset_index(name="worst_grank"))

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    patients["cv_fold"] = -1
    for fold, (_, idx) in enumerate(skf.split(patients, patients["worst_grank"])):
        patients.loc[idx, "cv_fold"] = fold

    out = studies.merge(patients[["patient", "cv_fold"]], on="patient")
    if not args.no_exclude:
        out = out[~out["uvh_id"].isin(EXCLUDE_UVH)]
    out.to_csv(args.out, index=False)

    print(f"{len(out)} studies, {len(patients)} patients -> {N_FOLDS} folds")
    tab = out.pivot_table(index="cv_fold", columns="grade", values="uvh_id",
                          aggfunc="count", fill_value=0)[GRADE_ORDER]
    tab["total"] = tab.sum(axis=1)
    print(tab.to_string())


if __name__ == "__main__":
    main()
