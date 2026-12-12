"""Analyse Level 2 (end-to-end metadata injection, train_meta.py) -> runs/pl/metal2/metal2.json.

Per fusion: mean of the 3 per-view probabilities, pooled over the 5 test folds, vs
  (a) the 'none' control trained by the same script in the same queue (matched noise), and
  (b) the tuned paper B0 (runs/pl/b0hp/lr3e-4_wd1e-2_strong_ema0.997, train.py).
Also: metadata-blanked test AUC (same model, metadata set to unknown), per-view AUCs, val AUC, dog-level
paired bootstrap, Holm over the 4 fusion-vs-control contrasts. Works on partial results (complete fusions only).
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cardiomegaly.analysis.analyse_subgroups import holm
from cardiomegaly.evaluation.dog_level_stats import boot, clusters, summarise

ROOT = "runs/pl/metal2"
REF = "runs/pl/b0hp/lr3e-4_wd1e-2_strong_ema0.997"
FUS = ["none", "concat", "film", "xattn", "offset"]
VIEWS = ["DV", "LeftLat", "RightLat"]
N_BOOT = 2000


def load(d, split, tag=""):
    fr = []
    for f in range(5):
        s = None
        for v in VIEWS:
            p = pd.read_csv(f"{d}/fold{f}/{split}_preds_{tag}{v}.csv")[["uvh_id", "label_int", "prob"]] \
                .rename(columns={"prob": v})
            s = p if s is None else s.merge(p, on=["uvh_id", "label_int"])
        s["fold"] = f
        fr.append(s)
    out = pd.concat(fr)
    out["mean"] = out[VIEWS].mean(1)
    return out


def complete(d, tag=""):
    return all(os.path.exists(f"{d}/fold{f}/test_preds_{tag}{v}.csv") for f in range(5) for v in VIEWS)


def main():
    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    arms = {"paper_b0": REF}
    arms.update({fu: f"{ROOT}/{fu}" for fu in FUS if complete(f"{ROOT}/{fu}")})
    T, res = None, {"arms": list(arms), "test": {}, "val_auc": {}, "per_view_test_auc": {}, "contrasts": {},
                    "meta_blanked": {}, "best_epoch_median": {}}
    for a, d in arms.items():
        te, va = load(d, "test"), load(d, "val")
        res["val_auc"][a] = float(np.mean([roc_auc_score(g.label_int, g["mean"]) for _, g in va.groupby("fold")]))
        res["per_view_test_auc"][a] = {v: float(roc_auc_score(te.label_int, te[v])) for v in VIEWS}
        col = te[["uvh_id", "label_int", "mean"]].rename(columns={"mean": a})
        T = col if T is None else T.merge(col, on=["uvh_id", "label_int"])
        if a != "paper_b0" and a != "none" and complete(d, "blank_"):
            b = load(d, "test", "blank_")[["uvh_id", "mean"]].rename(columns={"mean": a + "_blank"})
            T = T.merge(b, on="uvh_id")
        if a != "paper_b0":
            eps = [json.load(open(f"{d}/fold{f}/metrics_{v}.json"))["best_epoch"] for f in range(5) for v in VIEWS]
            res["best_epoch_median"][a] = float(np.median(eps))
    T = T.merge(sp, on="uvh_id")
    y, g = T["label_int"].values, clusters(T["uvh_id"], T["patient"])
    res["n_test"], res["n_pos"] = len(T), int(y.sum())
    auc = lambda c: (lambda i: roc_auc_score(y[i], T[c].values[i]))
    for a in arms:
        res["test"][a] = summarise(roc_auc_score(y, T[a]), boot(auc(a), len(y), g, n_boot=N_BOOT, y=y))
        if a + "_blank" in T:
            res["meta_blanked"][a] = summarise(roc_auc_score(y, T[a + "_blank"]),
                                               boot(auc(a + "_blank"), len(y), g, n_boot=N_BOOT, y=y))
    diff = lambda c1, c0: (lambda i: roc_auc_score(y[i], T[c1].values[i]) - roc_auc_score(y[i], T[c0].values[i]))
    pairs = [(a, "none") for a in arms if a not in ("none", "paper_b0") and "none" in arms]
    pairs += [(a, "paper_b0") for a in arms if a != "paper_b0"]
    pairs += [(a, a + "_blank") for a in arms if a + "_blank" in T]
    for a1, a0 in pairs:
        res["contrasts"][f"{a1} - {a0}"] = summarise(roc_auc_score(y, T[a1]) - roc_auc_score(y, T[a0]),
                                                     boot(diff(a1, a0), len(y), g, n_boot=N_BOOT, y=y))
    fam = [k for k in res["contrasts"] if k.endswith("- none")]
    for k, ph in zip(fam, holm([res["contrasts"][k]["p_boot"] for k in fam])):
        res["contrasts"][k]["p_holm"] = float(ph)
    cand = [a for a in arms if a not in ("paper_b0", "none")]
    if cand:
        res["val_selected"] = max(cand, key=lambda a: res["val_auc"][a])
    json.dump(res, open(f"{ROOT}/metal2.json", "w"), indent=2)
    T.to_csv(f"{ROOT}/metal2_test_preds.csv", index=False)

    print(f"== Level 2 metadata injection (n={len(T)}, pos={int(y.sum())}); complete arms: {list(arms)}")
    for a in arms:
        r = res["test"][a]
        pv = res["per_view_test_auc"][a]
        bl = res["meta_blanked"].get(a)
        print(f"  {a:9s} val {res['val_auc'][a]:.4f} test {r['estimate']:.4f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]"
              f"  views {pv['DV']:.3f}/{pv['LeftLat']:.3f}/{pv['RightLat']:.3f}"
              + (f"  meta-blanked {bl['estimate']:.4f}" if bl else "")
              + (f"  best ep {res['best_epoch_median'][a]:.0f}" if a in res["best_epoch_median"] else ""))
    for k, r in res["contrasts"].items():
        print(f"  {k:26s} {r['estimate']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] p={r['p_boot']:.3f}"
              + (f" holm={r['p_holm']:.3f}" if "p_holm" in r else ""))
    if "val_selected" in res:
        print("  val-selected fusion:", res["val_selected"])


if __name__ == "__main__":
    main()
