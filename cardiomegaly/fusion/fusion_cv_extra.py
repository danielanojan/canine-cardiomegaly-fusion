"""Extra score-level view-fusion strategies, 5-fold pooled, one backbone.

Complements fusion_cv.py (which covers early / mid / late-feature models and the
basic score rules in fusion.build_fusers). Same protocol: every parameter is fit
on each fold's validation split, test is only read; pooled test AUC + bootstrap
CI and a PAIRED delta vs the plain mean of the three view probabilities.

New strategies (all combine the three views of ONE backbone):
  platt_mean        each view Platt-calibrated on val, then mean of probabilities
  platt_logit_mean  each view Platt-calibrated on val, then mean of log-odds
  platt_max         each view Platt-calibrated on val, then max
  platt_noisy_or    each view Platt-calibrated on val, then noisy-OR
  rank_mean         each view mapped to its val percentile (ECDF), then mean
  stack_lr_cv       stacking LR on view logits, C chosen by inner 5-fold CV on val
  stack_lr_inter    stacking LR on view logits + pairwise products
  stack_gbm         shallow gradient boosting on view logits (depth 2)
Reference rows: mean, stack_lr (as in fusion.py).

The platt_* rows test whether stack_lr's gain is per-fold recalibration: if a
calibrated mean matches stack_lr, the gain is calibration, not better ranking.
Per-fold test AUC (mean over folds) is printed too -- it is insensitive to
calibration drift between folds, unlike the pooled AUC.

Usage: python -m cardiomegaly.fusion.fusion_cv_extra --suffix _convnexts -> runs/pl/fusion_cv_extra_convnexts.json
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import PolynomialFeatures

from cardiomegaly.evaluation.cv_summary import FOLDS, boot_ci
from cardiomegaly.fusion.ensemble import VIEWS, load_aligned
from cardiomegaly.fusion.fusion import build_fusers, logit

BASELINE = "mean"


def platt(v_logit, labels):
    lr = LogisticRegression(max_iter=1000, C=1e6)
    lr.fit(v_logit.reshape(-1, 1), labels)
    return lambda x: lr.predict_proba(x.reshape(-1, 1))[:, 1]


def extra_fusers(vp, tp, vl):
    """{name: (val_score, test_score)}; vp/tp = (n, 3) view probabilities."""
    vz, tz = logit(vp), logit(tp)
    out = {}

    cal = [platt(vz[:, i], vl) for i in range(len(VIEWS))]
    vc = np.column_stack([c(vz[:, i]) for i, c in enumerate(cal)])
    tc = np.column_stack([c(tz[:, i]) for i, c in enumerate(cal)])
    out["platt_mean"] = (vc.mean(1), tc.mean(1))
    out["platt_logit_mean"] = (logit(vc).mean(1), logit(tc).mean(1))
    out["platt_max"] = (vc.max(1), tc.max(1))
    out["platt_noisy_or"] = (1 - np.prod(1 - vc, 1), 1 - np.prod(1 - tc, 1))

    def ecdf(ref, x):
        s = np.sort(ref)
        return np.searchsorted(s, x, side="right") / len(s)
    vr = np.column_stack([ecdf(vp[:, i], vp[:, i]) for i in range(len(VIEWS))])
    tr = np.column_stack([ecdf(vp[:, i], tp[:, i]) for i in range(len(VIEWS))])
    out["rank_mean"] = (vr.mean(1), tr.mean(1))

    lrcv = LogisticRegressionCV(Cs=np.logspace(-3, 3, 13), cv=5, scoring="roc_auc",
                                max_iter=2000)
    lrcv.fit(vz, vl)
    out["stack_lr_cv"] = (lrcv.predict_proba(vz)[:, 1], lrcv.predict_proba(tz)[:, 1])

    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    vi, ti = poly.fit_transform(vz), poly.transform(tz)
    lri = LogisticRegression(max_iter=2000, C=1.0)
    lri.fit(vi, vl)
    out["stack_lr_inter"] = (lri.predict_proba(vi)[:, 1], lri.predict_proba(ti)[:, 1])

    gbm = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05,
                                     subsample=0.8, random_state=42)
    gbm.fit(vz, vl)
    out["stack_gbm"] = (gbm.predict_proba(vz)[:, 1], gbm.predict_proba(tz)[:, 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", required=True, help="run-dir suffix, e.g. _convnexts")
    args = ap.parse_args()

    preds, val_aucs, fold_aucs, labels_all = {}, {}, {}, []
    for f in FOLDS:
        d = f"runs/pl/fold{f}{args.suffix}"
        val, test = load_aligned(d, "val"), load_aligned(d, "test")
        vl, tl = val["label_int"].values, test["label_int"].values
        labels_all.append(tl)
        vp = val[[f"prob_{v}" for v in VIEWS]].values
        tp = test[[f"prob_{v}" for v in VIEWS]].values
        rules = {k: v for k, v in build_fusers(val, test, vl).items()
                 if k in ("mean", "stack_lr")}
        rules.update(extra_fusers(vp, tp, vl))
        for name, (vs, ts) in rules.items():
            preds.setdefault(name, []).append(ts)
            val_aucs.setdefault(name, []).append(roc_auc_score(vl, vs))
            fold_aucs.setdefault(name, []).append(roc_auc_score(tl, ts))

    labels = np.concatenate(labels_all)
    pooled = {n: np.concatenate(p) for n, p in preds.items()}
    base = pooled[BASELINE]
    print(f"\n{args.suffix}: pooled n={len(labels)}  positives={labels.sum()}")
    print(f"{'strategy':18s} {'val AUC':>7s} {'per-fold test':>14s} "
          f"{'pooled test AUC [95% CI]':>27s} {'delta vs mean':>28s}")
    out = {"suffix": args.suffix, "n": int(len(labels)), "baseline": BASELINE,
           "strategies": {}}
    for n, pr in pooled.items():
        auc = roc_auc_score(labels, pr)
        _, lo, hi = boot_ci(lambda i: roc_auc_score(labels[i], pr[i]), labels)
        rec = {"pooled_auc": float(auc), "ci95": [float(lo), float(hi)],
               "val_auc_fold_mean": float(np.mean(val_aucs[n])),
               "test_auc_fold_mean": float(np.mean(fold_aucs[n])),
               "test_auc_fold_sd": float(np.std(fold_aucs[n]))}
        ds = "(reference)"
        if n != BASELINE:
            dm, dlo, dhi = boot_ci(lambda i: roc_auc_score(labels[i], pr[i])
                                   - roc_auc_score(labels[i], base[i]), labels)
            sig = bool(dlo > 0 or dhi < 0)
            rec["delta_vs_mean"] = {"delta": float(dm), "ci95": [float(dlo), float(dhi)],
                                    "significant": sig}
            ds = f"{dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]{'*' if sig else ' '}"
        print(f"{n:18s} {rec['val_auc_fold_mean']:7.4f} "
              f"{rec['test_auc_fold_mean']:7.4f}+/-{rec['test_auc_fold_sd']:.3f} "
              f"{auc:9.4f} [{lo:.4f}, {hi:.4f}] {ds:>28s}")
        out["strategies"][n] = rec

    path = f"runs/pl/fusion_cv_extra{args.suffix}.json"
    json.dump(out, open(path, "w"), indent=2)
    print(f"\n* = paired CI excludes 0.  saved -> {path}")


if __name__ == "__main__":
    main()
