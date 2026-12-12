"""Seed check + HP sweep for the B0 attention fusions (run_attn_hp_queue.sh).

Seed check (fold 0, seeds 42 = main run, 1, 2, 3): test/val AUC and mean per-view
attention per seed; across-seed SD of the attention shares; per-study agreement of
the attention between seeds (Pearson of the DV and LeftLat shares). If the shares
move with the seed alone, they are not a stable property of the data.

HP sweep (all 5 folds): configs default (runs/pl/fold{f}) / lr_lo / lr_hi / reg.
Per method the config is SELECTED ON MEAN VAL AUC over the 5 folds; test is only
read to report the chosen one: pooled test AUC (dog-level CI) and paired deltas vs
the default config and vs the B0 mean of views. Attention shares per config.

Usage: python -m cardiomegaly.analysis.analyse_attention_hp
       -> $ATTN_OUT (default runs/attention_analysis)/attention_hp.json
"""
import itertools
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
METHODS = {"attention": "Gated", "xview": "Cross-view", "cls_tf": "CLS transformer",
           "bottleneck": "Bottleneck"}
CONFIGS = {"default": "runs/pl/fold{f}", "lr_lo": "runs/pl/hp/lr_lo/fold{f}",
           "lr_hi": "runs/pl/hp/lr_hi/fold{f}", "reg": "runs/pl/hp/reg/fold{f}"}
CFG_DESC = {"default": "backbone LR 1e-4, default head",
            "lr_lo": "backbone LR 5e-5", "lr_hi": "backbone LR 2e-4",
            "reg": "attn dropout 0.3, half-size head"}
SEEDS = {42: "runs/pl/fold0", 1: "runs/pl/seeds/s1/fold0",
         2: "runs/pl/seeds/s2/fold0", 3: "runs/pl/seeds/s3/fold0"}
N_BOOT = 5000


def load_run(d, m):
    mf = os.path.join(d, f"metrics_joint_{m}_{TAGV}.json")
    af = os.path.join(d, f"test_attn_joint_{m}_{TAGV}.csv")
    if not (os.path.exists(mf) and os.path.exists(af)):
        return None, None
    return json.load(open(mf)), pd.read_csv(af)


def shares(a):
    w = a[[f"attn_{v}" for v in VIEWS]].values
    return w / w.sum(1, keepdims=True)


def seed_check():
    out = {}
    print("SEED CHECK (fold 0): test AUC, val AUC, mean attention DV/LeftLat/RightLat")
    for m, name in METHODS.items():
        runs = {s: load_run(d, m) for s, d in SEEDS.items()}
        runs = {s: r for s, r in runs.items() if r[0] is not None}
        rec = {"seeds": {}}
        for s, (meta, a) in runs.items():
            w = shares(a)
            rec["seeds"][s] = {"test_auc": meta["test"]["auc"],
                               "val_auc": meta["val_auc_at_selection"],
                               "best_epoch": meta["best_epoch"],
                               "attention": dict(zip(VIEWS, w.mean(0).round(4).tolist()))}
        if len(runs) > 1:
            W = np.stack([[rec["seeds"][s]["attention"][v] for v in VIEWS] for s in runs])
            rec["attention_sd_across_seeds"] = dict(zip(VIEWS, W.std(0, ddof=1).round(4).tolist()))
            rec["attention_range_across_seeds"] = dict(zip(VIEWS, (W.max(0) - W.min(0)).round(4).tolist()))
            aucs = [rec["seeds"][s]["test_auc"] for s in runs]
            rec["test_auc_sd_across_seeds"] = float(np.std(aucs, ddof=1))
            corr = {}
            for v in ("DV", "LeftLat"):
                cs = []
                for s1, s2 in itertools.combinations(runs, 2):
                    a1 = runs[s1][1].set_index("uvh_id")[f"attn_{v}"]
                    a2 = runs[s2][1].set_index("uvh_id")[f"attn_{v}"].reindex(a1.index)
                    cs.append(float(np.corrcoef(a1, a2)[0, 1]))
                corr[v] = {"mean": float(np.mean(cs)), "min": float(np.min(cs)),
                           "max": float(np.max(cs))}
            rec["per_study_corr_between_seeds"] = corr
        out[m] = rec
        print(f"\n{name}")
        for s, r in rec["seeds"].items():
            print(f"  seed {s:2d}: test {r['test_auc']:.3f}  val {r['val_auc']:.3f}  "
                  f"ep {r['best_epoch']:2d}  attn " + "/".join(f"{x:.2f}" for x in r["attention"].values()))
        if "attention_sd_across_seeds" in rec:
            print("  across seeds: attn SD " + "/".join(f"{x:.3f}" for x in rec["attention_sd_across_seeds"].values())
                  + "  range " + "/".join(f"{x:.2f}" for x in rec["attention_range_across_seeds"].values())
                  + f"  test-AUC SD {rec['test_auc_sd_across_seeds']:.3f}")
            print("  per-study attention corr between seeds: " + "  ".join(
                f"{v} mean {c['mean']:+.2f} [{c['min']:+.2f},{c['max']:+.2f}]"
                for v, c in rec["per_study_corr_between_seeds"].items()))
    return out


def hp_sweep():
    b0 = load_b0("test")
    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    b0 = b0.merge(sp, on="uvh_id")
    y = b0["label_int"].values
    groups = clusters(b0["uvh_id"], b0["patient"])
    base = b0["p_mean"].values
    out = {}
    print("\n\nHP SWEEP (5 folds; config chosen per method on mean VAL AUC)")
    for m, name in METHODS.items():
        rec = {"configs": {}}
        probs = {}
        for c, pat in CONFIGS.items():
            metas, frames = [], []
            for f in FOLDS:
                meta, a = load_run(pat.format(f=f), m)
                if meta is None:
                    break
                metas.append(meta)
                frames.append(a)
            if len(metas) != len(FOLDS):
                rec["configs"][c] = {"complete": False}
                continue
            a = b0[["uvh_id"]].merge(pd.concat(frames), on="uvh_id", how="left")
            assert a["prob"].notna().all()
            probs[c] = a["prob"].values
            rec["configs"][c] = {
                "complete": True, "desc": CFG_DESC[c],
                "val_auc_mean": float(np.mean([x["val_auc_at_selection"] for x in metas])),
                "pooled_test_auc": float(roc_auc_score(y, probs[c])),
                "attention": dict(zip(VIEWS, shares(a).mean(0).round(4).tolist()))}
        done = {c: r for c, r in rec["configs"].items() if r.get("complete")}
        if not done:
            out[m] = rec
            continue
        sel = max(done, key=lambda c: done[c]["val_auc_mean"])
        rec["selected"] = sel
        p = probs[sel]
        rec["selected_ci95"] = summarise(
            roc_auc_score(y, p), boot(lambda i: roc_auc_score(y[i], p[i]), len(y), groups,
                                      n_boot=N_BOOT, y=y))["ci95"]
        for ref, r in [("vs_default", probs.get("default")), ("vs_mean_of_views", base)]:
            if r is None or (ref == "vs_default" and sel == "default"):
                continue
            rec[ref] = summarise(roc_auc_score(y, p) - roc_auc_score(y, r),
                                 boot(lambda i: roc_auc_score(y[i], p[i])
                                      - roc_auc_score(y[i], r[i]), len(y), groups,
                                      n_boot=N_BOOT, y=y))
        out[m] = rec
        print(f"\n{name}")
        for c, r in rec["configs"].items():
            if not r.get("complete"):
                print(f"  {c:8s} (incomplete)")
                continue
            mark = "  <- selected (val)" if c == sel else ""
            print(f"  {c:8s} val {r['val_auc_mean']:.3f}  test {r['pooled_test_auc']:.3f}  attn "
                  + "/".join(f"{x:.2f}" for x in r["attention"].values()) + mark)
        f = lambda d: f"{d['estimate']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] p={d['p_boot']:.3f}"
        print(f"  selected {sel}: test {done[sel]['pooled_test_auc']:.3f} "
              f"[{rec['selected_ci95'][0]:.3f},{rec['selected_ci95'][1]:.3f}]"
              + (f"  vs default {f(rec['vs_default'])}" if "vs_default" in rec else "")
              + f"  vs mean of views {f(rec['vs_mean_of_views'])}")
    return out


def main():
    res = {"seed_check": seed_check(), "hp_sweep": hp_sweep()}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/attention_hp.json", "w"), indent=2, default=str)
    print(f"\nsaved -> {OUT}/attention_hp.json")


if __name__ == "__main__":
    main()
