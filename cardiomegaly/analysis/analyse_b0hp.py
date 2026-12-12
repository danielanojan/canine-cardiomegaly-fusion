"""B0 own-hyperparameter sweep (2026-11-06): LR x WD grid, then EMA / strong aug on the
val-best cell. All 5 folds, 3 per-view B0 models per config, combined by the plain mean
of view probabilities (the paper's model).

Selection = mean over folds of the val AUC of the 3-view mean (test never used).
Test = pooled 5-fold mean-of-views AUC, dog-level paired bootstrap vs the original
B0 baseline (runs/pl/fold{f}, 0.857).

Usage:
  python -m cardiomegaly.analysis.analyse_b0hp --select-stage-a   # prints "<lr> <wd>" of the val-best stage-A cell
  python -m cardiomegaly.analysis.analyse_b0hp                    # full table -> runs/pl/b0hp/b0hp.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cardiomegaly.evaluation.cv_summary import FOLDS
from cardiomegaly.evaluation.dog_level_stats import boot, clusters, summarise
from cardiomegaly.fusion.ensemble import VIEWS
from cardiomegaly.training.train import GRADE_MILD, GRADE_NORMAL

ROOT = "runs/pl/b0hp"
LRS = ["3e-5", "1e-4", "3e-4"]
WDS = ["1e-4", "1e-2", "5e-2"]
STAGE_B = ["ema0.99", "ema0.997", "strong", "strong_ema0.997"]
N_BOOT = 5000


def stage_a():
    return [f"lr{lr}_wd{wd}" for lr in LRS for wd in WDS]


def cfg_dir(cfg, f):
    return f"runs/pl/fold{f}" if cfg == "baseline" else f"{ROOT}/{cfg}/fold{f}"


def complete(cfg):
    return all(os.path.exists(f"{cfg_dir(cfg, f)}/metrics_{v}.json") for f in FOLDS for v in VIEWS)


def load(cfg, split):
    rows = []
    for f in FOLDS:
        m = None
        for v in VIEWS:
            p = pd.read_csv(f"{cfg_dir(cfg, f)}/{split}_preds_{v}.csv")[
                ["uvh_id", "label_int", "grade", "prob"]].rename(columns={"prob": v})
            m = p if m is None else m.merge(p, on=["uvh_id", "label_int", "grade"])
        m["fold"] = f
        rows.append(m)
    t = pd.concat(rows, ignore_index=True)
    t["mean"] = t[VIEWS].mean(1)
    return t


def val_score(cfg):
    v = load(cfg, "val")
    per_fold = [roc_auc_score(g["label_int"], g["mean"]) for _, g in v.groupby("fold")]
    per_view = {k: float(np.mean([roc_auc_score(g["label_int"], g[k]) for _, g in v.groupby("fold")]))
                for k in VIEWS}
    return float(np.mean(per_fold)), per_view


def best_stage_a():
    cells = [c for c in stage_a() if complete(c)]
    return max(cells, key=lambda c: val_score(c)[0]) if cells else None


def epochs(cfg):
    return float(np.median([json.load(open(f"{cfg_dir(cfg, f)}/metrics_{v}.json"))["best_epoch"]
                            for f in FOLDS for v in VIEWS]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-stage-a", action="store_true")
    a = ap.parse_args()
    if a.select_stage_a:
        b = best_stage_a()
        lr, wd = b[2:].split("_wd")
        print(lr, wd)
        return

    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    base = load("baseline", "test").merge(sp, on="uvh_id")
    best_a = best_stage_a()
    cfgs = ["baseline"] + stage_a() + ([f"{best_a}_{s}" for s in STAGE_B] if best_a else [])
    res, rows = {}, []
    for c in cfgs:
        if not complete(c):
            rows.append(f"{c:28s}  incomplete")
            continue
        vs, vv = val_score(c)
        t = load(c, "test").merge(base[["uvh_id", "mean", "patient"]].rename(columns={"mean": "base"}),
                                  on="uvh_id")
        y, p, pb = t["label_int"].values, t["mean"].values, t["base"].values
        g = clusters(t["uvh_id"], t["patient"])
        auc = roc_auc_score(y, p)
        ci = summarise(auc, boot(lambda i: roc_auc_score(y[i], p[i]), len(y), g, n_boot=N_BOOT, y=y))
        d = summarise(auc - roc_auc_score(y, pb),
                      boot(lambda i: roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], pb[i]),
                           len(y), g, n_boot=N_BOOT, y=y))
        mild = t["grade"].isin([GRADE_MILD, GRADE_NORMAL]).values
        res[c] = {"val_mean_auc": vs, "val_per_view": vv,
                  "test_view_auc": {k: float(roc_auc_score(y, t[k])) for k in VIEWS},
                  "test_mean_auc": ci, "delta_vs_baseline": d,
                  "test_mild_vs_normal": float(roc_auc_score(y[mild], p[mild])),
                  "median_best_epoch": epochs(c), "n_test": int(len(y))}
        rows.append(f"{c:28s} val {vs:.4f}  test {auc:.4f} [{ci['ci95'][0]:.3f},{ci['ci95'][1]:.3f}]  "
                    f"d {d['estimate']:+.4f} p={d['p_boot']:.3f}  mild {res[c]['test_mild_vs_normal']:.3f}  "
                    f"views " + "/".join(f"{res[c]['test_view_auc'][k]:.3f}" for k in VIEWS)
                    + f"  ep {res[c]['median_best_epoch']:.0f}")
    done = [c for c in res if c != "baseline"]
    sel = max(done, key=lambda c: res[c]["val_mean_auc"]) if done else None
    out = {"selected_on_val": sel, "best_stage_a": best_a, "configs": res,
           "note": "selection = mean over folds of val AUC of the 3-view mean; "
                   "lr1e-4_wd1e-4 = re-run of the baseline settings (run-to-run noise)"}
    json.dump(out, open(f"{ROOT}/b0hp.json", "w"), indent=2)
    print("\n".join(rows))
    print(f"\nbest stage A (val): {best_a}\nselected overall (val): {sel}")
    if sel:
        r = res[sel]
        print(f"  -> test {r['test_mean_auc']['estimate']:.4f}  vs baseline "
              f"{r['delta_vs_baseline']['estimate']:+.4f} p={r['delta_vs_baseline']['p_boot']:.3f}")


if __name__ == "__main__":
    main()
