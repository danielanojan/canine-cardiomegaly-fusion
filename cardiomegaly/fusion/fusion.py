"""Compare late-fusion strategies for combining the three per-view models.

All rules operate on the saved per-view probabilities (val_preds_*, test_preds_*
in a fold directory). Any parameters — weights, a stacker, a threshold — are fit
on validation only; the test set is scored once. Reports test AUC with bootstrap
CI and a paired bootstrap delta against the plain mean baseline.

Strategies:
  mean        arithmetic mean of the three probabilities  (current baseline)
  max         max probability across views  (a positive on any view pulls up)
  logit_mean  mean in log-odds space, back to prob  (down-weights confident 0/1)
  wmean_auc   mean weighted by each view's validation AUC
  noisy_or    1 - prod(1 - p)  (independent-evidence OR rule)
  stack_lr    logistic regression on the 3 probs, fit on val  (learned weights)
  vote        majority vote, each view at its own val Youden threshold (op-point only)

Usage: python -m cardiomegaly.fusion.fusion --dir runs/pl/fold0
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from cardiomegaly.fusion.ensemble import VIEWS, load_aligned, with_pv
from cardiomegaly.training.train import summarize, youden_threshold

N_BOOT = 2000
SEED = 42
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def build_fusers(val, test, val_labels):
    """Return {name: (val_score, test_score)} for every probability-style rule."""
    vp = val[[f"prob_{v}" for v in VIEWS]].values
    tp = test[[f"prob_{v}" for v in VIEWS]].values
    out = {}

    out["mean"] = (vp.mean(1), tp.mean(1))
    out["max"] = (vp.max(1), tp.max(1))
    out["logit_mean"] = (logit(vp).mean(1), logit(tp).mean(1))
    out["noisy_or"] = (1 - np.prod(1 - vp, axis=1), 1 - np.prod(1 - tp, axis=1))

    w = np.array([roc_auc_score(val_labels, vp[:, i]) for i in range(len(VIEWS))])
    w = w / w.sum()
    out["wmean_auc"] = (vp @ w, tp @ w)

    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(logit(vp), val_labels)
    out["stack_lr"] = (lr.predict_proba(logit(vp))[:, 1],
                       lr.predict_proba(logit(tp))[:, 1])
    return out


def boot(fn, labels, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(labels)
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(set(labels[idx])) < 2:
            continue
        vals.append(fn(idx))
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/pl/fold0")
    args = ap.parse_args()

    val = load_aligned(args.dir, "val")
    test = load_aligned(args.dir, "test")
    val_labels = val["label_int"].values
    labels = test["label_int"].values
    print(f"{args.dir}: val={len(val)} test={len(test)} "
          f"test prevalence={labels.mean():.3f}\n")

    fusers = build_fusers(val, test, val_labels)
    base_test = fusers["mean"][1]

    results = {}
    print(f"{'strategy':11s} {'test AUC':>8s} {'95% CI':>18s} "
          f"{'d vs mean':>18s}  {'sens':>5s} {'spec':>5s} {'ppv':>5s} {'npv':>5s}")
    for name, (vscore, tscore) in fusers.items():
        auc = roc_auc_score(labels, tscore)
        _, lo, hi = boot(lambda i: roc_auc_score(labels[i], tscore[i]), labels)
        thr = youden_threshold(vscore, val_labels)
        m = with_pv(summarize(tscore, labels, thr))
        if name == "mean":
            dstr = "      —"
            delta = None
        else:
            dm, dlo, dhi = boot(
                lambda i: roc_auc_score(labels[i], tscore[i])
                - roc_auc_score(labels[i], base_test[i]), labels)
            sig = "*" if (dlo > 0 or dhi < 0) else " "
            dstr = f"{dm:+.3f}[{dlo:+.3f},{dhi:+.3f}]{sig}"
            delta = {"delta": dm, "ci95": [dlo, dhi]}
        print(f"{name:11s} {auc:8.4f} [{lo:.3f}, {hi:.3f}] {dstr:>18s}  "
              f"{m['sensitivity']:.3f} {m['specificity']:.3f} "
              f"{m['ppv']:.3f} {m['npv']:.3f}")
        results[name] = {"test_auc": float(auc), "ci95": [lo, hi],
                         "threshold_val": float(thr), "delta_vs_mean": delta,
                         "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                         "ppv": m["ppv"], "npv": m["npv"]}

    # Majority vote (operating point only — no continuous score / AUC).
    view_thr = {}
    for v in VIEWS:
        with open(os.path.join(args.dir, f"metrics_{v}.json")) as f:
            view_thr[v] = json.load(f)["threshold_youden_val"]
    votes = sum((test[f"prob_{v}"].values >= view_thr[v]).astype(int) for v in VIEWS)
    pred = (votes >= 2).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum()); fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum()); tn = int(((pred == 0) & (labels == 0)).sum())
    vote = with_pv({"sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
                    "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}})
    print(f"{'vote':11s} {'   —':>8s} {'':>18s} {'':>18s}  "
          f"{vote['sensitivity']:.3f} {vote['specificity']:.3f} "
          f"{vote['ppv']:.3f} {vote['npv']:.3f}")
    results["vote"] = {"test_auc": None, **{k: vote[k] for k in
                       ("sensitivity", "specificity", "ppv", "npv")}}

    with open(os.path.join(args.dir, "fusion.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved -> {args.dir}/fusion.json")


if __name__ == "__main__":
    main()
