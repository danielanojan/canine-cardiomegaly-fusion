"""Pool the cross-view mutual-distillation runs (train_mutual.py), B0, 5 folds.

For each lambda: pooled test AUC of every single view and of the mean of the
three views, with paired bootstrap deltas vs (a) the B0 baseline (separately
trained per-view models, runs/pl/fold{f}) and (b) the lambda=0 control (same
code, no distillation). Lambda is SELECTED on the mean val AUC (fold mean of
the val-split AUC of the 3-view mean); test is only reported.

Usage: python -m cardiomegaly.evaluation.compare_mutual -> runs/pl/mutual_cv.json
"""
import glob
import json
import re

import numpy as np
from sklearn.metrics import roc_auc_score

from cardiomegaly.evaluation.cv_summary import FOLDS, boot_ci
from cardiomegaly.fusion.ensemble import VIEWS, load_aligned


def pooled(suffix):
    val_aucs, tests = [], []
    for f in FOLDS:
        d = f"runs/pl/fold{f}{suffix}"
        val, test = load_aligned(d, "val"), load_aligned(d, "test")
        cols = [f"prob_{v}" for v in VIEWS]
        val_aucs.append(roc_auc_score(val["label_int"], val[cols].mean(1)))
        tests.append(test[["uvh_id", "label_int"] + cols])
    import pandas as pd
    t = pd.concat(tests).sort_values("uvh_id").reset_index(drop=True)
    t["prob_mean"] = t[[f"prob_{v}" for v in VIEWS]].mean(1)
    return float(np.mean(val_aucs)), t


def delta(lab, a, b):
    d, lo, hi = boot_ci(lambda i: roc_auc_score(lab[i], a[i]) - roc_auc_score(lab[i], b[i]), lab)
    return {"delta": float(d), "ci95": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}


def main():
    lams = sorted({re.search(r"_mutual(.+)$", p).group(1)
                   for p in glob.glob("runs/pl/fold0_mutual*")}, key=float)
    lams = [l for l in lams if all(glob.glob(f"runs/pl/fold{f}_mutual{l}/test_preds_*.csv")
                                   for f in FOLDS)]
    _, base = pooled("")
    lab = base["label_int"].values
    res = {"n": int(len(lab)), "baseline_mean_auc": float(roc_auc_score(lab, base["prob_mean"])),
           "lambdas": {}}
    ctrl = pooled("_mutual0")[1] if "0" in lams else None
    cols = [f"prob_{v}" for v in VIEWS] + ["prob_mean"]
    print(f"B0 baseline mean-of-views pooled AUC {res['baseline_mean_auc']:.4f}  (n={len(lab)})")
    for l in lams:
        vauc, t = pooled(f"_mutual{l}")
        assert (t["uvh_id"].values == base["uvh_id"].values).all()
        r = {"val_auc_mean_fold_mean": vauc}
        for c in cols:
            r[c] = {"pooled_auc": float(roc_auc_score(lab, t[c])),
                    "vs_baseline": delta(lab, t[c].values, base[c].values)}
            if ctrl is not None and l != "0":
                r[c]["vs_lam0"] = delta(lab, t[c].values, ctrl[c].values)
        res["lambdas"][l] = r
        line = "  ".join(f"{c[5:]} {r[c]['pooled_auc']:.4f}" for c in cols)
        d = r["prob_mean"]["vs_baseline"]
        print(f"lam={l:4s} val {vauc:.4f} | {line} | mean vs B0 {d['delta']:+.4f} "
              f"[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]{'*' if d['significant'] else ''}")
    distill = [l for l in lams if l != "0"]
    if distill:
        res["selected_lambda_by_val"] = max(distill, key=lambda l: res["lambdas"][l]["val_auc_mean_fold_mean"])
        print(f"lambda selected on val: {res['selected_lambda_by_val']}")
    json.dump(res, open("runs/pl/mutual_cv.json", "w"), indent=2)
    print("saved -> runs/pl/mutual_cv.json  (* = paired CI excludes 0)")


if __name__ == "__main__":
    main()
