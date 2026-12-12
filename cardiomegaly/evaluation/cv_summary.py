"""Step 4 — aggregate the 5-fold cross-validation.

Each study is in the test fold exactly once, so concatenating the five test
folds gives one out-of-fold prediction per study across all 2,148 complete
studies. Reports per-fold AUCs (mean +/- sd) and pooled out-of-fold AUCs with
bootstrap CIs, plus paired pooled comparisons between approaches.

Usage: python -m cardiomegaly.evaluation.cv_summary
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

VIEWS = ["DV", "LeftLat", "RightLat"]
JOINT = "joint_DV-LeftLat-RightLat"
FOLDS = range(5)
N_BOOT = 2000
SEED = 42


def pooled_preds(pred_file):
    frames = []
    for f in FOLDS:
        p = pd.read_csv(os.path.join(f"runs/pl/fold{f}", pred_file))
        p["fold"] = f
        frames.append(p)
    return pd.concat(frames, ignore_index=True)


def boot_ci(fn, labels, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(labels)
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(set(labels[idx])) < 2:
            continue
        vals.append(fn(idx))
    return np.mean(vals), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def main():
    # Out-of-fold study-level table: per-view probs + ensemble mean prob.
    ens = pooled_preds("ensemble_test_preds.csv")
    assert ens["uvh_id"].is_unique, "a study appears in more than one test fold"
    joint = pooled_preds(f"test_preds_{JOINT}.csv").rename(
        columns={"prob": "prob_joint3"})
    tbl = ens.merge(joint[["uvh_id", "prob_joint3"]], on="uvh_id", how="inner")
    labels = tbl["label_int"].values
    print(f"pooled out-of-fold studies: {len(tbl)}  "
          f"positives: {labels.sum()} ({labels.mean():.1%})")

    approaches = {v: tbl[f"prob_{v}"].values for v in VIEWS}
    approaches["ensemble_mean"] = tbl["prob_mean"].values
    approaches["joint3"] = tbl["prob_joint3"].values

    summary = {"n": int(len(tbl)), "approaches": {}}
    print(f"\n{'approach':15s} {'per-fold AUC mean+/-sd':>24s} {'pooled AUC [95% CI]':>26s}")
    for name, probs in approaches.items():
        fold_aucs = [roc_auc_score(labels[tbl["fold"] == f], probs[tbl["fold"] == f])
                     for f in FOLDS]
        _, lo, hi = boot_ci(lambda i: roc_auc_score(labels[i], probs[i]), labels)
        pooled = roc_auc_score(labels, probs)
        print(f"{name:15s} {np.mean(fold_aucs):>13.4f} +/- {np.std(fold_aucs):.4f} "
              f"{pooled:>12.4f} [{lo:.4f}, {hi:.4f}]")
        summary["approaches"][name] = {
            "fold_aucs": [float(a) for a in fold_aucs],
            "pooled_auc": float(pooled), "pooled_ci95": [float(lo), float(hi)]}

    print("\npaired pooled comparisons (bootstrap deltas):")
    pairs = [("ensemble_mean", "RightLat"), ("ensemble_mean", "LeftLat"),
             ("ensemble_mean", "DV"), ("joint3", "ensemble_mean")]
    summary["paired"] = {}
    for a, b in pairs:
        pa, pb = approaches[a], approaches[b]
        d, lo, hi = boot_ci(lambda i: roc_auc_score(labels[i], pa[i])
                            - roc_auc_score(labels[i], pb[i]), labels)
        sig = "  <-- excludes 0" if (lo > 0 or hi < 0) else ""
        print(f"  {a} - {b}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}")
        summary["paired"][f"{a}_minus_{b}"] = {
            "delta": float(d), "ci95": [float(lo), float(hi)]}

    # Grade breakdown for the pooled ensemble.
    print("\npooled ensemble by grade (AUC vs normals):")
    neg = labels == 0
    summary["ensemble_by_grade_auc"] = {}
    for gname, mask in [("mild", tbl["grade"] == "Mild cardiomegaly"),
                        ("modsev", tbl["grade"].isin(["Moderate cardiomegaly",
                                                      "Severe cardiomegaly"]))]:
        m = neg | mask.values
        auc = roc_auc_score(labels[m], approaches["ensemble_mean"][m])
        print(f"  {gname}: {auc:.4f}  (n_pos={int(mask.sum())})")
        summary["ensemble_by_grade_auc"][gname] = float(auc)

    tbl.to_csv("runs/pl/oof_predictions.csv", index=False)
    with open("runs/pl/cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nsaved -> runs/pl/cv_summary.json, runs/pl/oof_predictions.csv")


if __name__ == "__main__":
    main()
