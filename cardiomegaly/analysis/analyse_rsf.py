"""Results of run_rsf_queue.sh (2026-11-06): reliability-supervised fusion (RSF) of the 3 B0
views, 5 folds, pooled test n=2148.

Variants (train_rsf.py; heads trained on out-of-fold per-view logits, applied to the
standard per-view B0 models): stack_oof, rsf_logit, rsf_img (main), rsf_img_noaux.
Selected on mean val AUC (each run's val_auc_at_selection). Test only to report: pooled
AUC, dog-level bootstrap CI, paired deltas vs B0 mean of views (prob mean, 0.857), the B0
logit mean (RSF's starting point, s=0) and the joint concat model.

Reliability: does the predicted per-view unreliability r_v track the true per-view loss
(BCE of the B0 view on test)?  Reported next to the trivial baseline of the view's own
expected loss H(p_v) (binary entropy): r is only useful if it knows more than the
probability does. Also: lowest-r view == lowest-loss view (chance 1/3; tied weights are
NOT used for this, unlike train_rsf.py's printed "top=lowest-loss", which with all
weights at 1/3 is just argmax tie-breaking), learned temperature effect (mean |w - 1/3|),
and the per-fold best epochs (1 = the head never moved from the logit mean).

Usage: python -m cardiomegaly.analysis.analyse_rsf
  -> $ATTN_OUT (default runs/attention_analysis)/rsf.json
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cardiomegaly.evaluation.cv_summary import FOLDS
from cardiomegaly.evaluation.dog_level_stats import boot, clusters, load_b0, summarise
from cardiomegaly.fusion.ensemble import VIEWS

OUT = os.environ.get("ATTN_OUT", "runs/attention_analysis")
TAGV = "DV-LeftLat-RightLat"
N_BOOT = 5000
VARIANTS = ["stack_oof", "rsf_logit", "rsf_img", "rsf_img_noaux"]


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def ent(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def spearman(a, b):
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def med_ep(e):
    e = [x for x in (e if isinstance(e, list) else [e]) if x is not None]
    return int(np.median(e)) if e else None


def main():
    b0 = load_b0("test").merge(pd.read_csv("splits.csv")[["uvh_id", "patient"]], on="uvh_id")
    y = b0["label_int"].values
    groups = clusters(b0["uvh_id"], b0["patient"])
    P = np.stack([b0[f"p_{v}"].values for v in VIEWS], 1)
    Z = logit(P)
    refs = {"mean_of_views": b0["p_mean"].values,
            "logit_mean": 1 / (1 + np.exp(-Z.mean(1))),
            "joint_concat": b0[[c for c in b0.columns if c.startswith("p_joint")][0]].values}
    bv = load_b0("val")
    ref_val = {"mean_of_views": float(np.mean([roc_auc_score(g["label_int"], g["p_mean"])
                                               for _, g in bv.groupby("fold")]))}
    loss = np.logaddexp(0, Z) - y[:, None] * Z   # true per-view BCE (train_rsf.view_loss)
    H = ent(P)

    def ci(p):
        return summarise(roc_auc_score(y, p), boot(lambda i: roc_auc_score(y[i], p[i]),
                                                   len(y), groups, n_boot=N_BOOT, y=y))

    def delta(p, r):
        return summarise(roc_auc_score(y, p) - roc_auc_score(y, r),
                         boot(lambda i: roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], r[i]),
                              len(y), groups, n_boot=N_BOOT, y=y))

    fmt = lambda d: f"{d['estimate']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] p={d['p_boot']:.3f}"
    res = {"reference_test_auc": {k: float(roc_auc_score(y, r)) for k, r in refs.items()},
           "reference_val_auc_mean": ref_val}
    print("reference test: " + "  ".join(f"{k} {v:.3f}" for k, v in res["reference_test_auc"].items())
          + f"   (mean of views val {ref_val['mean_of_views']:.3f})")

    res["variants"] = {}
    probs = {}
    for name in VARIANTS:
        tag = f"rsf-{name}_{TAGV}"
        sel, eps, frames = [], [], []
        for f in FOLDS:
            d = f"runs/pl/rsf/fold{f}"
            m = json.load(open(f"{d}/metrics_{tag}.json"))
            sel.append(m["val_auc_at_selection"])
            eps.append(m["best_epochs"])
            frames.append(pd.read_csv(f"{d}/test_preds_{tag}.csv"))
        t = b0[["uvh_id"]].merge(pd.concat(frames, ignore_index=True), on="uvh_id", how="left")
        assert t["prob"].notna().all(), name
        probs[name] = t["prob"].values
        v = {"val_sel_auc_mean": float(np.mean(sel)), "val_sel_auc_per_fold": sel,
             "best_epochs_per_fold": eps, "test": ci(probs[name])}
        for k, r in refs.items():
            v[f"vs_{k}"] = delta(probs[name], r)
        if "w_DV" in t:
            W = t[[f"w_{x}" for x in VIEWS]].values
            R = t[[f"r_{x}" for x in VIEWS]].values
            v["weight_mean"] = dict(zip(VIEWS, W.mean(0).round(4).tolist()))
            v["mean_abs_w_minus_third"] = float(np.abs(W - 1 / 3).mean())
            v["reliability"] = {x: {"spearman_r_loss": spearman(R[:, i], loss[:, i]),
                                    "spearman_entropy_loss": spearman(H[:, i], loss[:, i]),
                                    "spearman_r_entropy": spearman(R[:, i], H[:, i])}
                                for i, x in enumerate(VIEWS)}
            v["lowest_r_is_lowest_loss_view"] = float((R.argmin(1) == loss.argmin(1)).mean())
        res["variants"][name] = v
    res["lowest_entropy_is_lowest_loss_view"] = float((H.argmin(1) == loss.argmin(1)).mean())

    sel = max(VARIANTS, key=lambda k: res["variants"][k]["val_sel_auc_mean"])
    res["selected"] = sel
    for name, v in res["variants"].items():
        a = v["test"]
        print(f"\n{name}{'   <- selected (val)' if name == sel else ''}")
        print(f"  val(sel) {v['val_sel_auc_mean']:.3f}  test {a['estimate']:.3f} [{a['ci95'][0]:.3f},{a['ci95'][1]:.3f}]"
              f"  best epochs/fold {[med_ep(e) for e in v['best_epochs_per_fold']]}")
        print("  " + "  ".join(f"vs {k} {fmt(v[f'vs_{k}'])}" for k in refs))
        if "weight_mean" in v:
            print(f"  w " + "/".join(f"{x:.3f}" for x in v["weight_mean"].values())
                  + f"  mean|w-1/3| {v['mean_abs_w_minus_third']:.4f}"
                  + f"  lowest-r = lowest-loss {v['lowest_r_is_lowest_loss_view']:.2f}"
                  + f" (lowest-entropy {res['lowest_entropy_is_lowest_loss_view']:.2f})")
            for x, d in v["reliability"].items():
                print(f"    {x:8s} rho(r,loss) {d['spearman_r_loss']:+.2f}  rho(H,loss) {d['spearman_entropy_loss']:+.2f}"
                      f"  rho(r,H) {d['spearman_r_entropy']:+.2f}")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/rsf.json", "w"), indent=2)
    print(f"\nsaved -> {OUT}/rsf.json")


if __name__ == "__main__":
    main()
