"""5-fold CV for every multi-view combination: DV+LeftLat, DV+RightLat,
LeftLat+RightLat, DV+LeftLat+RightLat.

Two approaches per combination, mirroring the 3-view analysis in cv_summary.py:
  mean_*   post-hoc mean of the per-view probabilities (no training)
  joint_*  jointly trained model (train_joint.py, concat fusion; run_cv_2view.sh)
Joint results are included only for combos whose test preds exist in all five
folds, so this can be rerun while run_cv_2view.sh is still going.

Usage: python -m cardiomegaly.evaluation.cv_combos                     -> runs/pl/cv_combos.json
       python -m cardiomegaly.evaluation.cv_combos --suffix _convnext  -> runs/pl/cv_combos_convnext.json
--suffix selects another backbone's run dirs (runs/pl/fold{f}{suffix}); its
joint models come from run_cv_joint.sh.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cardiomegaly.evaluation.cv_summary import FOLDS, VIEWS, boot_ci

SUFFIX = ""


def pooled_preds(pred_file):
    frames = []
    for f in FOLDS:
        p = pd.read_csv(os.path.join(f"runs/pl/fold{f}{SUFFIX}", pred_file))
        p["fold"] = f
        frames.append(p)
    return pd.concat(frames, ignore_index=True)

COMBOS = [["DV", "LeftLat"], ["DV", "RightLat"], ["LeftLat", "RightLat"],
          ["DV", "LeftLat", "RightLat"]]
SHORT = {"DV": "DV", "LeftLat": "L", "RightLat": "R"}


def cname(views):
    return "+".join(SHORT[v] for v in views)


def main():
    global SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="",
                    help="run-dir suffix, e.g. _convnext (default: baseline B0)")
    SUFFIX = ap.parse_args().suffix
    tbl = pooled_preds("ensemble_test_preds.csv")
    assert tbl["uvh_id"].is_unique, "a study appears in more than one test fold"
    approaches = {v: tbl[f"prob_{v}"].values for v in VIEWS}
    for views in COMBOS:
        approaches[f"mean_{cname(views)}"] = tbl[[f"prob_{v}" for v in views]].mean(axis=1).values
        tag = "joint_" + "-".join(views)
        if all(os.path.exists(f"runs/pl/fold{f}{SUFFIX}/test_preds_{tag}.csv") for f in FOLDS):
            j = pooled_preds(f"test_preds_{tag}.csv")[["uvh_id", "prob"]]
            approaches[f"joint_{cname(views)}"] = tbl[["uvh_id"]].merge(
                j, on="uvh_id", how="left")["prob"].values
        else:
            print(f"(joint {cname(views)}: not all 5 folds done yet -- skipped)")
    labels = tbl["label_int"].values
    print(f"pooled out-of-fold studies: {len(tbl)}  positives: {labels.sum()} "
          f"({labels.mean():.1%})")

    summary = {"n": int(len(tbl)), "approaches": {}, "paired": {}}
    print(f"\n{'approach':14s} {'per-fold AUC mean+/-sd':>24s} {'pooled AUC [95% CI]':>26s}")
    for name, probs in approaches.items():
        assert not np.isnan(probs).any(), f"{name}: missing predictions"
        fold_aucs = [roc_auc_score(labels[tbl["fold"] == f], probs[tbl["fold"] == f])
                     for f in FOLDS]
        _, lo, hi = boot_ci(lambda i: roc_auc_score(labels[i], probs[i]), labels)
        pooled = roc_auc_score(labels, probs)
        print(f"{name:14s} {np.mean(fold_aucs):>13.4f} +/- {np.std(fold_aucs):.4f} "
              f"{pooled:>12.4f} [{lo:.4f}, {hi:.4f}]")
        summary["approaches"][name] = {
            "fold_aucs": [float(a) for a in fold_aucs],
            "pooled_auc": float(pooled), "pooled_ci95": [float(lo), float(hi)]}

    # Each combo vs its best member view, joint vs mean, and 3-view vs 2-view means.
    pairs = []
    for views in COMBOS:
        c = cname(views)
        best = max(views, key=lambda v: summary["approaches"][v]["pooled_auc"])
        pairs.append((f"mean_{c}", best))
        if f"joint_{c}" in approaches:
            pairs.append((f"joint_{c}", f"mean_{c}"))
    pairs += [("mean_DV+L+R", f"mean_{cname(v)}") for v in COMBOS[:3]]

    print("\npaired pooled comparisons (bootstrap deltas):")
    for a, b in pairs:
        pa, pb = approaches[a], approaches[b]
        d, lo, hi = boot_ci(lambda i: roc_auc_score(labels[i], pa[i])
                            - roc_auc_score(labels[i], pb[i]), labels)
        sig = "  <-- excludes 0" if (lo > 0 or hi < 0) else ""
        print(f"  {a} - {b}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}")
        summary["paired"][f"{a}_minus_{b}"] = {"delta": float(d), "ci95": [float(lo), float(hi)]}

    summary["suffix"] = SUFFIX
    out = f"runs/pl/cv_combos{SUFFIX}.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
