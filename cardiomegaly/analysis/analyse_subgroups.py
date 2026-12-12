"""Breed subgroup analysis of the paper model (mean of 3 per-view EfficientNet-B0 probs),
for two B0 configs: the original baseline and the val-selected HP-sweep config.

Pooled 5-fold out-of-fold TEST predictions. Per subgroup:
  n studies / dogs / positives, prevalence, share of positives that are mild,
  AUC [dog-level bootstrap 95% CI],
  AUC difference vs the REST of the cohort (dog-level bootstrap, Holm-adjusted within
  each grouping dimension),
  sensitivity / specificity at the per-fold val-Youden threshold (test never used),
  AUC difference new - baseline within the subgroup (paired, dog-level).
AUCs are only reported when a subgroup has >= MIN_CLASS positives and negatives.

Breed groups come from runs/subgroups/breed_map.csv (make_breed_map.py; hand-editable).
Outputs runs/subgroups/subgroups.{json,csv}.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from cardiomegaly.analysis.analyse_b0hp import load
from cardiomegaly.evaluation.dog_level_stats import boot, clusters, summarise
from cardiomegaly.paths import LABELS_SRC

MODELS = {"baseline": "baseline", "b0_strong_ema": "lr3e-4_wd1e-2_strong_ema0.997"}
N_BOOT = 2000
MIN_CLASS = 8
TOP_BREED_MIN_POS = 8
OUT = "runs/subgroups/subgroups"


def youden_thr(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return thr[np.argmax(tpr - fpr)]


def predictions(cfg):
    val, test = load(cfg, "val"), load(cfg, "test")
    test["thr"] = test["fold"].map({f: youden_thr(g["label_int"], g["mean"]) for f, g in val.groupby("fold")})
    test["call"] = (test["mean"] >= test["thr"]).astype(int)
    return test[["uvh_id", "label_int", "grade", "mean", "call"]]


def holm(ps):
    ps = np.asarray(ps, float)
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


def auc_ok(y):
    return (y == 1).sum() >= MIN_CLASS and (y == 0).sum() >= MIN_CLASS


def main():
    bm = pd.read_csv("runs/subgroups/breed_map.csv")
    lab = pd.read_csv(LABELS_SRC)[["UVH ID", "Breed"]].rename(columns={"UVH ID": "uvh_id", "Breed": "raw_breed"})
    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]

    preds = {m: predictions(c) for m, c in MODELS.items()}
    t = preds["baseline"].rename(columns={"mean": "p_baseline", "call": "c_baseline"})
    for m in list(MODELS)[1:]:
        t = t.merge(preds[m][["uvh_id", "mean", "call"]].rename(columns={"mean": f"p_{m}", "call": f"c_{m}"}),
                    on="uvh_id")
    t = t.merge(sp, on="uvh_id").merge(lab, on="uvh_id").merge(bm, on="raw_breed", how="left")
    assert t["clean_breed"].notna().all(), "breed missing from breed_map.csv"
    t["size4"] = t["size"]
    t["size3"] = t["size"].replace({"large": "large_giant", "giant": "large_giant"})
    t["breed_type"] = np.where(t["crossbreed"], "crossbreed", "purebred")
    pos = t.groupby("clean_breed")["label_int"].agg(["sum", "size"])
    top = pos[(pos["sum"] >= TOP_BREED_MIN_POS) & (pos["size"] - pos["sum"] >= MIN_CLASS)].index
    t["top_breed"] = np.where(t["clean_breed"].isin(top), t["clean_breed"], "(other breeds)")
    t.to_csv(f"{OUT}_per_study.csv", index=False)

    y_all = t["label_int"].values
    groups_all = clusters(t["uvh_id"], t["patient"])
    dims = ["breed_type", "size3", "size4", "risk_group", "top_breed"]
    res, table = {"overall": {}}, []

    for m in MODELS:
        p = t[f"p_{m}"].values
        res["overall"][m] = summarise(roc_auc_score(y_all, p),
                                      boot(lambda i: roc_auc_score(y_all[i], p[i]), len(t), groups_all,
                                           n_boot=N_BOOT, y=y_all))

    for dim in dims:
        res[dim] = {}
        for lvl, g in t.groupby(dim):
            y = g["label_int"].values
            r = {"n": len(g), "n_dogs": int(g["patient"].nunique()), "n_pos": int(y.sum()),
                 "prevalence": float(y.mean()),
                 "mild_share_of_pos": float((g.loc[g.label_int == 1, "grade"] == "Mild cardiomegaly").mean())
                 if y.sum() else None}
            if auc_ok(y):
                gi = clusters(g["uvh_id"], g["patient"])
                rest = t[t[dim] != lvl]
                yr, ri = rest["label_int"].values, clusters(rest["uvh_id"], rest["patient"])
                rng = np.random.default_rng(0)
                for m in MODELS:
                    p, pr = g[f"p_{m}"].values, rest[f"p_{m}"].values
                    auc = roc_auc_score(y, p)
                    ci = summarise(auc, boot(lambda i: roc_auc_score(y[i], p[i]), len(g), gi, n_boot=N_BOOT, y=y))
                    # vs rest: independent dog-level bootstraps of the two disjoint sets
                    b1 = boot(lambda i: roc_auc_score(y[i], p[i]), len(g), gi, n_boot=N_BOOT, y=y, seed=1)
                    b2 = boot(lambda i: roc_auc_score(yr[i], pr[i]), len(rest), ri, n_boot=N_BOOT, y=yr, seed=2)
                    k = min(len(b1), len(b2))
                    d = summarise(auc - roc_auc_score(yr, pr), b1[:k] - b2[:k])
                    c = g[f"c_{m}"].values
                    r[m] = {"auc": ci, "delta_vs_rest": d,
                            "sens": float(c[y == 1].mean()), "spec": float(1 - c[y == 0].mean())}
                for m in list(MODELS)[1:]:
                    p1, p0 = g[f"p_{m}"].values, g["p_baseline"].values
                    r[f"{m}_minus_baseline"] = summarise(
                        roc_auc_score(y, p1) - roc_auc_score(y, p0),
                        boot(lambda i: roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]),
                             len(g), gi, n_boot=N_BOOT, y=y))
            res[dim][lvl] = r
        for m in MODELS:  # Holm within dimension
            lv = [l for l in res[dim] if m in res[dim][l]]
            for l, ph in zip(lv, holm([res[dim][l][m]["delta_vs_rest"]["p_boot"] for l in lv])):
                res[dim][l][m]["delta_vs_rest"]["p_holm"] = float(ph)
        for lvl, r in res[dim].items():
            row = {k: r[k] for k in ["n", "n_dogs", "n_pos", "prevalence", "mild_share_of_pos"]}
            row.update(dimension=dim, level=lvl)
            for m in MODELS:
                if m in r:
                    a, d = r[m]["auc"], r[m]["delta_vs_rest"]
                    row.update({f"{m}_auc": a["estimate"], f"{m}_lo": a["ci95"][0], f"{m}_hi": a["ci95"][1],
                                f"{m}_d_rest": d["estimate"], f"{m}_p_holm": d["p_holm"],
                                f"{m}_sens": r[m]["sens"], f"{m}_spec": r[m]["spec"]})
            for m in list(MODELS)[1:]:
                if f"{m}_minus_baseline" in r:
                    row.update({f"{m}_vs_base": r[f"{m}_minus_baseline"]["estimate"],
                                f"{m}_vs_base_p": r[f"{m}_minus_baseline"]["p_boot"]})
            table.append(row)

    res["config"] = {"models": MODELS, "n_boot": N_BOOT, "min_class": MIN_CLASS,
                     "threshold": "per-fold Youden on val mean-of-views prob",
                     "breed_map": "runs/subgroups/breed_map.csv"}
    json.dump(res, open(f"{OUT}.json", "w"), indent=2, default=float)
    tab = pd.DataFrame(table)
    tab.to_csv(f"{OUT}.csv", index=False)

    print("overall:", {m: round(v["estimate"], 4) for m, v in res["overall"].items()})
    for dim in dims:
        print(f"\n== {dim}")
        for _, r in tab[tab.dimension == dim].iterrows():
            s = f"  {str(r.level):32s} n {r.n:4d} pos {r.n_pos:3d} ({r.prevalence:4.0%}, mild {r.mild_share_of_pos or 0:3.0%})"
            for m in MODELS:
                if not pd.isna(r.get(f"{m}_auc", np.nan)):
                    s += (f" | {m[:8]} {r[f'{m}_auc']:.3f} [{r[f'{m}_lo']:.2f},{r[f'{m}_hi']:.2f}] "
                          f"vsRest {r[f'{m}_d_rest']:+.3f} pH {r[f'{m}_p_holm']:.2f} "
                          f"Se {r[f'{m}_sens']:.2f} Sp {r[f'{m}_spec']:.2f}")
            for m in list(MODELS)[1:]:
                if not pd.isna(r.get(f"{m}_vs_base", np.nan)):
                    s += f" | new-base {r[f'{m}_vs_base']:+.3f} p {r[f'{m}_vs_base_p']:.3f}"
            print(s)


if __name__ == "__main__":
    main()
