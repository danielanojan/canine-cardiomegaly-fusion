"""Step 2 — combine the three per-view models after prediction.

Works on a patient-level fold directory produced by train.py, where all views
share the same study-level test set. Two combination rules:
  - mean probability across views (threshold chosen on val, Youden)
  - majority vote, each view voting at its own val-selected threshold

Reports test AUC with bootstrap CI, paired deltas vs each single view, and
operating-point metrics. Saves <dir>/ensemble.json and ensemble_test_preds.csv.

Usage: python -m cardiomegaly.fusion.ensemble --dir runs/pl/fold0
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cardiomegaly.training.train import grade_breakdown, summarize, youden_threshold

VIEWS = ["DV", "LeftLat", "RightLat"]
N_BOOT = 2000
SEED = 42


def load_aligned(dirpath, split):
    """One row per study with a prob column per view; only complete studies."""
    frames = []
    for v in VIEWS:
        p = pd.read_csv(os.path.join(dirpath, f"{split}_preds_{v}.csv"))
        frames.append(p.rename(columns={"prob": f"prob_{v}"})
                       [["uvh_id", "grade", "label_int", f"prob_{v}"]])
    m = frames[0]
    for f in frames[1:]:
        m = m.merge(f, on=["uvh_id", "grade", "label_int"], how="inner")
    return m


def bootstrap_ci(fn, labels, seed=SEED, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    n = len(labels)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(set(labels[idx])) < 2:
            continue
        vals.append(fn(idx))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals


def with_pv(metrics):
    c = metrics["confusion"]
    metrics["ppv"] = c["tp"] / max(c["tp"] + c["fp"], 1)
    metrics["npv"] = c["tn"] / max(c["tn"] + c["fn"], 1)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/pl/fold0")
    args = ap.parse_args()

    val = load_aligned(args.dir, "val")
    test = load_aligned(args.dir, "test")
    prob_cols = [f"prob_{v}" for v in VIEWS]
    print(f"complete-view studies: val={len(val)}  test={len(test)}  "
          f"test prevalence={test['label_int'].mean():.3f}")

    labels = test["label_int"].values
    val_labels = val["label_int"].values

    # --- Mean probability -------------------------------------------------
    val_mean = val[prob_cols].mean(axis=1).values
    test_mean = test[prob_cols].mean(axis=1).values
    thr = youden_threshold(val_mean, val_labels)
    mean_metrics = with_pv(summarize(test_mean, labels, thr))
    lo, hi, _ = bootstrap_ci(lambda i: roc_auc_score(labels[i], test_mean[i]), labels)
    mean_metrics["auc_ci95"] = [lo, hi]
    mean_metrics["by_grade"] = grade_breakdown(test_mean, labels,
                                               test["grade"].values, thr)
    print(f"\nmean-prob ensemble: AUC={mean_metrics['auc']:.4f} "
          f"[{lo:.4f}, {hi:.4f}]  thr={thr:.3f}  "
          f"sens={mean_metrics['sensitivity']:.3f} spec={mean_metrics['specificity']:.3f} "
          f"ppv={mean_metrics['ppv']:.3f} npv={mean_metrics['npv']:.3f}")

    # --- Paired deltas vs each single view --------------------------------
    singles = {}
    for v in VIEWS:
        pv = test[f"prob_{v}"].values
        auc_v = roc_auc_score(labels, pv)
        d_lo, d_hi, dvals = bootstrap_ci(
            lambda i: roc_auc_score(labels[i], test_mean[i])
            - roc_auc_score(labels[i], pv[i]), labels)
        sig = "  <-- excludes 0" if (d_lo > 0 or d_hi < 0) else ""
        print(f"  vs {v:9s} (AUC {auc_v:.4f}): delta={np.mean(dvals):+.4f} "
              f"[{d_lo:+.4f}, {d_hi:+.4f}]{sig}")
        singles[v] = {"auc": float(auc_v),
                      "delta_mean_minus_view": float(np.mean(dvals)),
                      "delta_ci95": [d_lo, d_hi]}

    # --- Majority vote ----------------------------------------------------
    view_thr = {}
    for v in VIEWS:
        with open(os.path.join(args.dir, f"metrics_{v}.json")) as f:
            view_thr[v] = json.load(f)["threshold_youden_val"]
    votes_test = sum((test[f"prob_{v}"].values >= view_thr[v]).astype(int)
                     for v in VIEWS)
    vote_pred = (votes_test >= 2).astype(int)
    tp = int(((vote_pred == 1) & (labels == 1)).sum())
    fp = int(((vote_pred == 1) & (labels == 0)).sum())
    fn = int(((vote_pred == 0) & (labels == 1)).sum())
    tn = int(((vote_pred == 0) & (labels == 0)).sum())
    vote_metrics = with_pv({
        "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
        "acc": (tp + tn) / len(labels),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "view_thresholds": view_thr})
    print(f"majority vote (2 of 3): sens={vote_metrics['sensitivity']:.3f} "
          f"spec={vote_metrics['specificity']:.3f} ppv={vote_metrics['ppv']:.3f} "
          f"npv={vote_metrics['npv']:.3f}")

    out = test[["uvh_id", "grade", "label_int"] + prob_cols].copy()
    out["prob_mean"] = test_mean
    out["votes"] = votes_test
    out.to_csv(os.path.join(args.dir, "ensemble_test_preds.csv"), index=False)
    with open(os.path.join(args.dir, "ensemble.json"), "w") as f:
        json.dump({"n_test": len(test), "threshold_youden_val": float(thr),
                   "mean_prob": mean_metrics, "vs_single_views": singles,
                   "majority_vote": vote_metrics}, f, indent=2)
    print(f"saved -> {args.dir}/ensemble.json")


if __name__ == "__main__":
    main()
