"""Results of run_next3_queue.sh (2026-11-06), B0, 5 folds, pooled test n=2148.

  (1) mv     train_mv.py variants (per-view init / aux loss / residual xattn)
  (2) vdrop  view dropout p 0.2 / 0.4 for gated attention + bottleneck
             (p = 0 = the default runs in runs/pl/fold{f})
  (3) gmu    trained gate / GMU over frozen per-view models, fit on train or val

Within each family the variant is SELECTED ON VAL (mean over folds of the val AUC
the run used for its own model selection; for the val-fit GMU heads that is the
dog-grouped inner-CV AUC inside val). Test is only read to report: pooled AUC with
dog-level bootstrap CI, paired delta vs the B0 mean of views (0.857) and vs the
B0 joint concat model. All variants are listed too, marked as not selected.

View weights: mean share per view (attention / gate), and for the gated heads
whether the per-study weight follows view reliability (top-weighted view ==
view whose single model is most correct for that study; chance 1/3).

Usage: python -m cardiomegaly.analysis.analyse_next3
  -> $ATTN_OUT (default runs/attention_analysis)/next3.json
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

FAMILIES = {
    "mv": {f"mv-{v}": ("runs/pl/fold{f}", f"joint_mv-{v}_{TAGV}", None)
           for v in ["perview-xattn-aux0.5", "perview-late-aux0.5", "perview-late-aux0",
                     "imagenet-xattn-aux0.5", "imagenet-late-aux0.5",
                     "perview-xattn_ms-aux0.5", "imagenet-xattn_ms-aux0.5"]},
    "vdrop_gated": {f"gated p={p}": (d, f"joint_attention_{TAGV}", "attn")
                    for p, d in [(0, "runs/pl/fold{f}"), (0.2, "runs/pl/vdrop/p0.2/fold{f}"),
                                 (0.4, "runs/pl/vdrop/p0.4/fold{f}")]},
    "vdrop_bottleneck": {f"bottleneck p={p}": (d, f"joint_bottleneck_{TAGV}", "attn")
                         for p, d in [(0, "runs/pl/fold{f}"),
                                      (0.2, "runs/pl/vdrop/p0.2/fold{f}"),
                                      (0.4, "runs/pl/vdrop/p0.4/fold{f}")]},
    "gmu": {f"{h}-{fit}": ("runs/pl/gmu/fold{f}", f"joint_gmu-{h}-{fit}_{TAGV}", "gate")
            for h in ("gate", "gmu") for fit in ("train", "val")},
}


def load(d, tag, wkind):
    """-> (val_auc_sel per fold, test frame with prob [+ w_{view}]) or None."""
    sel, frames = [], []
    for f in FOLDS:
        dd = d.format(f=f)
        mf, pf = f"{dd}/metrics_{tag}.json", f"{dd}/test_preds_{tag}.csv"
        if not (os.path.exists(mf) and os.path.exists(pf)):
            return None
        sel.append(json.load(open(mf))["val_auc_at_selection"])
        p = pd.read_csv(pf)[["uvh_id", "prob"] + ([f"gate_{v}" for v in VIEWS]
                                                  if wkind == "gate" else [])]
        if wkind == "gate":
            p = p.rename(columns={f"gate_{v}": f"w_{v}" for v in VIEWS})
        if wkind == "attn":
            a = pd.read_csv(f"{dd}/test_attn_{tag}.csv")[["uvh_id"] + [f"attn_{v}" for v in VIEWS]]
            p = p.merge(a.rename(columns={f"attn_{v}": f"w_{v}" for v in VIEWS}), on="uvh_id")
        frames.append(p)
    return float(np.mean(sel)), pd.concat(frames, ignore_index=True)


def main():
    b0 = load_b0("test").merge(pd.read_csv("splits.csv")[["uvh_id", "patient"]], on="uvh_id")
    y = b0["label_int"].values
    groups = clusters(b0["uvh_id"], b0["patient"])
    refs = {"mean_of_views": b0["p_mean"].values,
            "joint_concat": b0[[c for c in b0.columns if c.startswith("p_joint")][0]].values}
    # per-view correctness for the reliability check: |y - p_view|
    err = np.stack([np.abs(y - b0[f"p_{v}"].values) for v in VIEWS], 1)
    best_view = err.argmin(1)

    def ci(p):
        return summarise(roc_auc_score(y, p), boot(lambda i: roc_auc_score(y[i], p[i]),
                                                   len(y), groups, n_boot=N_BOOT, y=y))

    def delta(p, r):
        return summarise(roc_auc_score(y, p) - roc_auc_score(y, r),
                         boot(lambda i: roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], r[i]),
                              len(y), groups, n_boot=N_BOOT, y=y))

    fmt = lambda d: f"{d['estimate']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] p={d['p_boot']:.3f}"
    res = {"reference_test_auc": {k: float(roc_auc_score(y, r)) for k, r in refs.items()}}
    print("reference: " + "  ".join(f"{k} {v:.3f}" for k, v in res["reference_test_auc"].items()))
    for fam, variants in FAMILIES.items():
        rec = {"variants": {}}
        probs = {}
        for name, (d, tag, wkind) in variants.items():
            r = load(d, tag, wkind)
            if r is None:
                rec["variants"][name] = {"complete": False}
                continue
            sel, t = r
            t = b0[["uvh_id"]].merge(t, on="uvh_id", how="left")
            assert t["prob"].notna().all(), name
            probs[name] = t["prob"].values
            v = {"complete": True, "val_sel_auc_mean": sel,
                 "pooled_test_auc": float(roc_auc_score(y, probs[name]))}
            if wkind:
                w = t[[f"w_{x}" for x in VIEWS]].values
                w = w / w.sum(1, keepdims=True)
                v["view_weight_mean"] = dict(zip(VIEWS, w.mean(0).round(4).tolist()))
                v["top_weight_is_most_correct_view"] = float((w.argmax(1) == best_view).mean())
            rec["variants"][name] = v
        done = {k: v for k, v in rec["variants"].items() if v.get("complete")}
        print(f"\n== {fam}")
        if not done:
            res[fam] = rec
            continue
        sel = max(done, key=lambda k: done[k]["val_sel_auc_mean"])
        rec["selected"] = sel
        rec["selected_auc"] = ci(probs[sel])
        for k, r in refs.items():
            rec[f"selected_vs_{k}"] = delta(probs[sel], r)
        for name in done:  # every variant vs mean of views (descriptive)
            done[name]["vs_mean_of_views"] = delta(probs[name], refs["mean_of_views"])
        for name, v in done.items():
            w = v.get("view_weight_mean")
            print(f"  {name:24s} val(sel) {v['val_sel_auc_mean']:.3f}  test {v['pooled_test_auc']:.3f}"
                  f"  vs mean {fmt(v['vs_mean_of_views'])}"
                  + (f"  w " + "/".join(f"{x:.2f}" for x in w.values())
                     + f" top=best {v['top_weight_is_most_correct_view']:.2f}" if w else "")
                  + ("   <- selected (val)" if name == sel else ""))
        a = rec["selected_auc"]
        print(f"  SELECTED {sel}: test {a['estimate']:.3f} [{a['ci95'][0]:.3f},{a['ci95'][1]:.3f}]"
              f"  vs mean of views {fmt(rec['selected_vs_mean_of_views'])}"
              f"  vs joint concat {fmt(rec['selected_vs_joint_concat'])}")
        res[fam] = rec
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/next3.json", "w"), indent=2)
    print(f"\nsaved -> {OUT}/next3.json")


if __name__ == "__main__":
    main()
