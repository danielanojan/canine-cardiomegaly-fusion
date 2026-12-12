"""Final-model evaluation: significance vs other backbones, calibration, operating points.

Final model = ConvNeXt-S, one model per view; each view Platt-calibrated on the
fold's val split, then the mean of the calibrated log-odds, sigmoid -> probability
(`platt_logit_mean` in fusion_cv_extra.py). Every parameter (Platt fits,
thresholds) is fit on val; test is only read. Out-of-fold over the 5 folds.

1. Paired bootstrap delta in pooled test AUC, ConvNeXt-S vs every other backbone
   given the same calibrated fusion (studies aligned by uvh_id), plus a two-sided
   bootstrap p-value and the mean per-fold paired delta.
2. Calibration of the pooled out-of-fold probability: Brier, ECE (10 equal-count
   bins), calibration-in-the-large, calibration intercept / slope; reliability plot.
3. Operating points, threshold chosen on each fold's val then applied to its test:
   Youden, sensitivity >= 0.90 (rule-out), specificity >= 0.90 (rule-in), and a
   fixed 0.5. Pooled sens / spec / PPV / NPV with bootstrap CIs.

Usage: python -m cardiomegaly.evaluation.eval_best_model -> runs/pl/best_model_eval.json, best_model_oof.csv,
       best_model_calibration.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from cardiomegaly.evaluation.cv_summary import FOLDS, N_BOOT, SEED
from cardiomegaly.fusion.ensemble import VIEWS, load_aligned
from cardiomegaly.fusion.fusion import logit
from cardiomegaly.fusion.fusion_cv_extra import platt
from cardiomegaly.training.train import youden_threshold

BEST = "_convnexts"
BACKBONES = {"": "EfficientNet-B0 (baseline)", "_effnetb3": "EfficientNet-B3",
             "_convnext": "ConvNeXt-Tiny", "_effnetv2s": "EfficientNetV2-S",
             "_densenet121": "DenseNet121", "_swint": "Swin-T", "_resnet50": "ResNet50"}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def calibrated_fusion(suffix):
    """Out-of-fold table: uvh_id, fold, label, prob (test) and per-fold val tables."""
    rows, vals = [], {}
    for f in FOLDS:
        d = f"runs/pl/fold{f}{suffix}"
        val, test = load_aligned(d, "val"), load_aligned(d, "test")
        vl = val["label_int"].values
        vz = logit(val[[f"prob_{v}" for v in VIEWS]].values)
        tz = logit(test[[f"prob_{v}" for v in VIEWS]].values)
        cal = [platt(vz[:, i], vl) for i in range(len(VIEWS))]
        vp = sigmoid(np.mean([logit(c(vz[:, i])) for i, c in enumerate(cal)], 0))
        tp = sigmoid(np.mean([logit(c(tz[:, i])) for i, c in enumerate(cal)], 0))
        vals[f] = (vp, vl)
        rows.append(pd.DataFrame({"uvh_id": test["uvh_id"].values, "fold": f,
                                  "label": test["label_int"].values, "prob": tp}))
    return pd.concat(rows, ignore_index=True), vals


def boot(fn, n, labels, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if len(set(labels[i])) < 2:
            continue
        out.append(fn(i))
    return np.array(out)


def compare(best, other):
    m = best.merge(other[["uvh_id", "prob"]], on="uvh_id", suffixes=("", "_o"))
    y, a, b = m["label"].values, m["prob"].values, m["prob_o"].values
    d = roc_auc_score(y, a) - roc_auc_score(y, b)
    bs = boot(lambda i: roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]), len(y), y)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    pf = [roc_auc_score(g["label"], g["prob"]) - roc_auc_score(g["label"], g["prob_o"])
          for _, g in m.groupby("fold")]
    return {"n": int(len(y)), "auc_best": float(roc_auc_score(y, a)),
            "auc_other": float(roc_auc_score(y, b)), "delta": float(d),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "p_boot": float(p), "per_fold_deltas": [float(x) for x in pf],
            "folds_best_wins": int(sum(x > 0 for x in pf))}


def calibration(y, p, n_bins=10):
    z = logit(p)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y)
    # intercept with slope fixed at 1 (offset model) = calibration-in-the-large on
    # the logit scale; 1-D Newton on the Bernoulli log-likelihood
    a = 0.0
    for _ in range(50):
        q = sigmoid(z + a)
        a += (y - q).sum() / (q * (1 - q)).sum()
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    bins = [{"mean_pred": float(p[idx == k].mean()), "obs_rate": float(y[idx == k].mean()),
             "n": int((idx == k).sum())} for k in range(n_bins) if (idx == k).any()]
    ece = sum(b["n"] * abs(b["mean_pred"] - b["obs_rate"]) for b in bins) / len(y)
    return {"brier": float(brier_score_loss(y, p)),
            "brier_null": float(brier_score_loss(y, np.full(len(y), y.mean()))),
            "ece_10bin": float(ece), "mean_pred": float(p.mean()), "obs_rate": float(y.mean()),
            "cal_intercept": float(a), "cal_slope": float(slope.coef_[0, 0]),
            "bins": bins}


def thresholds_on_val(p, y):
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    # sens >= 0.90: highest t with at most 10% of val positives below it
    t_sens = pos[int(np.floor(0.10 * len(pos)))]
    # spec >= 0.90: lowest t with at least 90% of val negatives below it
    t_spec = neg[min(int(np.ceil(0.90 * len(neg))), len(neg) - 1)] + 1e-9
    return {"youden": youden_threshold(p, y), "sens90": float(t_sens),
            "spec90": float(t_spec), "fixed_0.5": 0.5}


def op_metrics(y, pred):
    tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
    tn, fp = int(((pred == 0) & (y == 0)).sum()), int(((pred == 1) & (y == 0)).sum())
    r = lambda a, b: a / (a + b) if a + b else float("nan")
    return {"sensitivity": r(tp, fn), "specificity": r(tn, fp), "ppv": r(tp, fp),
            "npv": r(tn, fn), "accuracy": (tp + tn) / len(y),
            "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp}}


def main():
    best, best_val = calibrated_fusion(BEST)
    y, p = best["label"].values, best["prob"].values
    out = {"model": "ConvNeXt-S per-view, Platt per view on val, mean of calibrated logits",
           "n": int(len(y)), "positives": int(y.sum()),
           "pooled_auc": float(roc_auc_score(y, p)),
           "per_fold_auc": [float(roc_auc_score(g["label"], g["prob"]))
                            for _, g in best.groupby("fold")]}

    print(f"Final model: n={len(y)} pos={y.sum()}  pooled AUC {out['pooled_auc']:.4f}  "
          f"per-fold {np.round(out['per_fold_auc'], 3)}")
    print("\n1. ConvNeXt-S vs other backbones (all with the same calibrated fusion), paired bootstrap")
    out["comparisons"] = {}
    for suf, name in BACKBONES.items():
        c = compare(best, calibrated_fusion(suf)[0])
        out["comparisons"][name] = c
        print(f"  vs {name:27s} {c['auc_best']:.4f} vs {c['auc_other']:.4f}  "
              f"delta {c['delta']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]  "
              f"p={c['p_boot']:.3f}  folds won {c['folds_best_wins']}/5")

    cal = calibration(y, p)
    out["calibration"] = cal
    print(f"\n2. Calibration (pooled OOF): Brier {cal['brier']:.4f} (null {cal['brier_null']:.4f})  "
          f"ECE {cal['ece_10bin']:.4f}  mean pred {cal['mean_pred']:.3f} vs observed "
          f"{cal['obs_rate']:.3f}  intercept {cal['cal_intercept']:+.3f}  slope {cal['cal_slope']:.3f}")
    for b in cal["bins"]:
        print(f"     bin n={b['n']:4d}  pred {b['mean_pred']:.3f}  observed {b['obs_rate']:.3f}")

    print("\n3. Operating points (threshold picked on each fold's val, applied to its test; pooled)")
    out["operating_points"] = {}
    for rule in ["youden", "sens90", "spec90", "fixed_0.5"]:
        pred = np.zeros(len(y), int)
        ths = []
        for f in FOLDS:
            t = thresholds_on_val(*best_val[f])[rule]
            ths.append(t)
            m = best["fold"].values == f
            pred[m] = (p[m] >= t).astype(int)
        res = op_metrics(y, pred)
        bs = boot(lambda i: [op_metrics(y[i], pred[i])[k] for k in
                             ("sensitivity", "specificity", "ppv", "npv")], len(y), y)
        res["ci95"] = {k: [float(np.nanpercentile(bs[:, j], 2.5)),
                           float(np.nanpercentile(bs[:, j], 97.5))]
                       for j, k in enumerate(("sensitivity", "specificity", "ppv", "npv"))}
        res["thresholds_per_fold"] = [float(t) for t in ths]
        out["operating_points"][rule] = res
        ci = res["ci95"]
        print(f"  {rule:9s} thr {np.round(ths, 3)}\n"
              f"            sens {res['sensitivity']:.3f} [{ci['sensitivity'][0]:.3f},{ci['sensitivity'][1]:.3f}]"
              f"  spec {res['specificity']:.3f} [{ci['specificity'][0]:.3f},{ci['specificity'][1]:.3f}]"
              f"  PPV {res['ppv']:.3f} [{ci['ppv'][0]:.3f},{ci['ppv'][1]:.3f}]"
              f"  NPV {res['npv']:.3f} [{ci['npv'][0]:.3f},{ci['npv'][1]:.3f}]  {res['confusion']}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    mp = [b["mean_pred"] for b in cal["bins"]]
    ob = [b["obs_rate"] for b in cal["bins"]]
    ax[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax[0].plot(mp, ob, "o-", color="#1f6feb")
    ax[0].set(xlabel="Predicted probability (bin mean)", ylabel="Observed fraction positive",
              title=f"Reliability (10 equal-count bins)\nBrier {cal['brier']:.3f}, "
                    f"ECE {cal['ece_10bin']:.3f}, slope {cal['cal_slope']:.2f}",
              xlim=(0, 1), ylim=(0, 1))
    ax[1].hist([p[y == 0], p[y == 1]], bins=30, label=["negative", "positive (mild+)"],
               color=["#8b949e", "#d1242f"], stacked=True)
    ax[1].set(xlabel="Predicted probability", ylabel="Studies", title="Out-of-fold predictions")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig("runs/pl/best_model_calibration.png", dpi=150)

    json.dump(out, open("runs/pl/best_model_eval.json", "w"), indent=2)
    best.to_csv("runs/pl/best_model_oof.csv", index=False)
    print("\nsaved -> runs/pl/best_model_eval.json, best_model_oof.csv, best_model_calibration.png")


if __name__ == "__main__":
    main()
