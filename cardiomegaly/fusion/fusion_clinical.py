"""Clinical-metadata fusion experiments on the tuned B0 (2026-11-27).

Question: do pre-imaging clinical fields from Thorax_db (age, sex, neuter, body size / weight,
referral history) add anything to the image model's 3 per-view logits?

Leakage rules: XR report, echo report, letters' findings, path/bact are NOT used (post-imaging /
contain the label). From the letters only the body weight (a measurement) is taken.

Same protocol as fusion_autoint.py: train on honest OOF per-view logits of the outer fold's 3 train
folds, C / GBM HP picked on mean val AUC over folds, val/test inputs = the full per-view models'
logits, pooled test, dog-level paired bootstrap.

Arms:
  mean          plain mean of view probabilities (paper model)
  lr_img        LR on 3 logits (control)
  clin_only     LR on all clinical features, no image (how much does context alone predict?)
  img+demo      + age, sex, neutered
  img+size      + breed size class + body weight (text-extracted, breed-median imputed) + flag
  img+hist      + referral-history keyword flags
  img+tfidf     + TF-IDF history score (nested: train score by inner 5-fold CV)
  img+all       all of the above
  gbm_all       HistGradientBoosting on everything (interactions)
Plus: mean-of-views performance per referral-history group.

Usage: python -m cardiomegaly.fusion.fusion_clinical   (CPU only, ~minutes)
"""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from cardiomegaly.evaluation.dog_level_stats import boot, clusters, summarise
from cardiomegaly.fusion.ensemble import VIEWS
from cardiomegaly.fusion.fusion_autoint import load_fold
from cardiomegaly.analysis.analyse_subgroups import youden_thr
from cardiomegaly.paths import LABELS_SRC

OUT = "runs/pl/clinical"
MODEL = "b0_strong_ema"
N_BOOT = 2000
CS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0]
GBM_GRID = [dict(max_depth=d, learning_rate=lr, max_iter=it, l2_regularization=1.0, min_samples_leaf=40)
            for d in (2, 3) for lr in (0.03, 0.1) for it in (100, 300)]

HIST_FLAGS = {
    "h_cardiac": r"murmur|heart|cardi|arrhythm|\bchf\b|\bdcm\b|\bmvd\b|mitral|valv",
    "h_resp": r"cough|dyspn|breath|respir|tachyp|pleural|pneumon|lung",
    "h_collapse": r"collaps|syncop|faint|exercise intol|weak",
    "h_neoplasia": r"mass|tumou?r|neoplas|lymphoma|restag|metast|carcinoma|sarcoma|staging|\bmct\b",
    "h_gi": r"vomit|regurg|oesoph|esoph|diarr|megaoes",
    "h_ortho": r"lame|cruciate|fracture|\btplo\b|limb|spinal|ivdd",
    "h_recheck": r"recheck|re-check|reassess|follow|revisit|monitor",
}
LEAK_HIST = r"cardiomegal|enlarged heart|cardiac enlarg"


def extract_weight(text):
    if not isinstance(text, str):
        return np.nan
    t = text.lower()
    m = re.search(r"(?:weigh\w*|\bbw\b|body ?weight|bwt)[^\d]{0,20}(\d+(?:\.\d+)?)\s?kgs?\b", t)
    if m is None:
        m = re.search(r"(?<![/\d.])(\d+(?:\.\d+)?)\s?kgs?\b(?!\s*/)", t)
    if m is None:
        return np.nan
    w = float(m.group(1))
    return w if 0.5 <= w <= 100 else np.nan


def build_meta():
    m = pd.read_csv("runs/meta/our_studies_meta.csv", dtype={"uvh_id": str})
    sp = pd.read_csv("splits.csv", dtype={"uvh_id": str})
    m = m[m.uvh_id.isin(sp.uvh_id)].copy()
    bm = pd.read_csv("runs/subgroups/breed_map.csv")
    lab = pd.read_csv(LABELS_SRC, dtype={"UVH ID": str})[["UVH ID", "Breed"]] \
        .rename(columns={"UVH ID": "uvh_id", "Breed": "raw_breed"})
    m = m.merge(lab.merge(bm, on="raw_breed")[["uvh_id", "size", "clean_breed", "risk_group", "crossbreed"]], on="uvh_id", how="left")
    m["size3"] = m["size"].replace({"large": "large_giant", "giant": "large_giant"}).fillna("unknown")
    w_h = m["History"].map(extract_weight)
    w_l = m["Letter 1"].map(extract_weight)
    m["weight_kg"] = w_h.fillna(w_l)
    m["weight_src"] = np.where(w_h.notna(), "history", np.where(w_l.notna(), "letter", "none"))
    h = m["History"].fillna("").str.lower()
    for k, rx in HIST_FLAGS.items():
        m[k] = h.str.contains(rx, regex=True).astype(float)
    m["h_missing"] = m["History"].isna().astype(float)
    m["h_mentions_cardiomegaly"] = h.str.contains(LEAK_HIST, regex=True)
    m["hist_text"] = m["History"].fillna("")
    m["uvh_id"] = m["uvh_id"].astype(int)
    keep = ["uvh_id", "Age", "Sex", "Neutered", "size3", "clean_breed", "risk_group", "crossbreed", "weight_kg", "weight_src",
            "hist_text", "h_missing", "h_mentions_cardiomegaly"] + list(HIST_FLAGS)
    return m[keep]


def add_features(D):
    """Train-fitted transforms (imputation, scaling, TF-IDF) -> numeric design blocks per split."""
    tr = D["train"]
    age_med = tr["Age"].median()
    # breed-median weight (train studies with a weight), fallback size-class median, then global
    wtr = tr.dropna(subset=["weight_kg"])
    br_med = wtr.groupby("clean_breed")["weight_kg"].median()
    br_n = wtr.groupby("clean_breed")["weight_kg"].size()
    br_med = br_med[br_n >= 3]
    sz_med = wtr.groupby("size3")["weight_kg"].median()
    g_med = wtr["weight_kg"].median()
    # TF-IDF history score, nested for train
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    Xt = vec.fit_transform(tr["hist_text"])
    tf_lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
    inner = StratifiedKFold(5, shuffle=True, random_state=0)
    tr_score = cross_val_predict(tf_lr, Xt, tr["label_int"], cv=inner, method="decision_function")
    tf_lr.fit(Xt, tr["label_int"])
    blocks = {}
    for k, d in D.items():
        b = {}
        b["img"] = d[VIEWS].values
        age = d["Age"].fillna(age_med).values
        b["demo"] = np.column_stack([age, d["Age"].isna(), d["Sex"].eq("Female"), d["Sex"].isna(),
                                     d["Neutered"].eq("Yes"), d["Neutered"].isna()]).astype(float)
        w = d["weight_kg"].copy()
        w = w.fillna(d["clean_breed"].map(br_med)).fillna(d["size3"].map(sz_med)).fillna(g_med)
        b["size"] = np.column_stack([np.log(w.values), d["weight_kg"].notna()] +
                                    [d["size3"].eq(s) for s in ("toy_small", "medium", "large_giant")]).astype(float)
        b["hist"] = d[list(HIST_FLAGS) + ["h_missing"]].values.astype(float)
        b["tfidf"] = (tr_score if k == "train" else tf_lr.decision_function(vec.transform(d["hist_text"])))[:, None]
        blocks[k] = b
    # standardise continuous columns on train stats
    for name in blocks["train"]:
        mu = blocks["train"][name].mean(0)
        sd = blocks["train"][name].std(0) + 1e-8
        for k in blocks:
            blocks[k][name] = (blocks[k][name] - mu) / sd
    return blocks


ARMS = {
    "lr_img": ["img"],
    "clin_only": ["demo", "size", "hist", "tfidf"],
    "img+demo": ["img", "demo"],
    "img+size": ["img", "size"],
    "img+hist": ["img", "hist"],
    "img+tfidf": ["img", "tfidf"],
    "img+all": ["img", "demo", "size", "hist", "tfidf"],
}


def X(blocks, split, names):
    return np.column_stack([blocks[split][n] for n in names])


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = build_meta()
    folds = {}
    for f in range(5):
        D, _ = load_fold(MODEL, f, meta)
        folds[f] = (D, add_features(D))
    preds, val_auc, chosen = {}, {}, {}

    def collect(arm, fit_pred):
        ps, vs = [], []
        for f, (D, B) in folds.items():
            pv, pt = fit_pred(D, B)
            vs.append(roc_auc_score(D["val"]["label_int"], pv))
            t = D["test"][["uvh_id", "label_int"]].copy()
            t["p"] = pt
            ps.append(t)
        return pd.concat(ps), float(np.mean(vs))

    for arm, names in ARMS.items():
        best = None
        for C in CS:
            def fp(D, B, C=C):
                lr = LogisticRegression(C=C, max_iter=5000).fit(X(B, "train", names), D["train"]["label_int"])
                return lr.predict_proba(X(B, "val", names))[:, 1], lr.predict_proba(X(B, "test", names))[:, 1]
            p, v = collect(arm, fp)
            if best is None or v > best[1]:
                best = (p, v, C)
        preds[arm], val_auc[arm], chosen[arm] = best[0], best[1], {"C": best[2]}
        print(f"{arm:10s} C={best[2]:<6} val {best[1]:.4f}", flush=True)

    best = None
    for hp in GBM_GRID:
        def fp(D, B, hp=hp):
            names = ARMS["img+all"]
            g = HistGradientBoostingClassifier(random_state=0, **hp).fit(X(B, "train", names), D["train"]["label_int"])
            return g.predict_proba(X(B, "val", names))[:, 1], g.predict_proba(X(B, "test", names))[:, 1]
        p, v = collect("gbm_all", fp)
        if best is None or v > best[1]:
            best = (p, v, hp)
    preds["gbm_all"], val_auc["gbm_all"], chosen["gbm_all"] = best
    print(f"gbm_all    {best[2]} val {best[1]:.4f}", flush=True)

    def fp_mean(D, B):
        s = lambda d: (1 / (1 + np.exp(-d[VIEWS]))).mean(1).values
        return s(D["val"]), s(D["test"])
    preds["mean"], val_auc["mean"] = collect("mean", fp_mean)

    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    T = preds["mean"].rename(columns={"p": "mean"}).merge(sp, on="uvh_id")
    for k in preds:
        if k != "mean":
            T = T.merge(preds[k][["uvh_id", "p"]].rename(columns={"p": k}), on="uvh_id")
    T = T.merge(meta, on="uvh_id")
    y, g = T["label_int"].values, clusters(T["uvh_id"], T["patient"])
    arms = ["mean"] + list(ARMS) + ["gbm_all"]
    res = {"model": MODEL, "n_test": len(T), "n_pos": int(y.sum()), "val_auc": val_auc, "chosen": chosen,
           "feature_coverage": {
               "age": int(meta.Age.notna().sum()), "sex": int(meta.Sex.notna().sum()),
               "neutered": int(meta.Neutered.notna().sum()),
               "weight_from_history": int((meta.weight_src == "history").sum()),
               "weight_from_letter": int((meta.weight_src == "letter").sum()),
               "history_present": int((meta.h_missing == 0).sum()),
               **{k: int(meta[k].sum()) for k in HIST_FLAGS},
               "history_mentions_cardiomegaly": int(meta.h_mentions_cardiomegaly.sum())},
           "test": {}, "contrasts": {}, "history_groups": {}}
    for k in arms:
        p = T[k].values
        res["test"][k] = summarise(roc_auc_score(y, p), boot(lambda i: roc_auc_score(y[i], p[i]), len(y), g, n_boot=N_BOOT, y=y))
    for a1 in arms[1:]:
        for a0 in ["mean", "lr_img"]:
            if a1 == a0 or (a1 == "clin_only" and a0 == "lr_img"):
                continue
            p1, p0 = T[a1].values, T[a0].values
            res["contrasts"][f"{a1} - {a0}"] = summarise(
                roc_auc_score(y, p1) - roc_auc_score(y, p0),
                boot(lambda i: roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]), len(y), g, n_boot=N_BOOT, y=y))

    # mean-of-views per referral-history group (global threshold = val Youden per fold, pooled)
    thr = {}
    for f, (D, _) in folds.items():
        thr[f] = youden_thr(D["val"]["label_int"].values, (1 / (1 + np.exp(-D["val"][VIEWS]))).mean(1).values)
    fold_of = pd.read_csv("splits.csv").set_index("uvh_id")["cv_fold"]
    T["call"] = T["mean"] >= T["uvh_id"].map(fold_of).map(thr)
    grp = {"cardiac": T.h_cardiac == 1, "respiratory": T.h_resp == 1, "collapse/weak": T.h_collapse == 1,
           "neoplasia/staging": T.h_neoplasia == 1, "GI": T.h_gi == 1, "ortho/neuro": T.h_ortho == 1,
           "no history": T.h_missing == 1}
    grp["other"] = ~pd.concat(list(grp.values()), axis=1).any(axis=1)
    for name, mask in grp.items():
        s = T[mask]
        yy = s.label_int.values
        r = {"n": int(len(s)), "pos": int(yy.sum()), "prevalence": float(yy.mean()) if len(s) else None,
             "sens": float(s.call[yy == 1].mean()) if yy.sum() else None,
             "spec": float(1 - s.call[yy == 0].mean()) if (yy == 0).sum() else None}
        if 5 <= yy.sum() <= len(yy) - 5:
            r["auc"] = float(roc_auc_score(yy, s["mean"]))
        res["history_groups"][name] = r

    json.dump(res, open(f"{OUT}/clinical_{MODEL}.json", "w"), indent=2, default=str)
    T.drop(columns=["hist_text"]).to_csv(f"{OUT}/clinical_{MODEL}_test_preds.csv", index=False)
    print(f"\n== {MODEL} (n test {len(T)}, pos {int(y.sum())})")
    print("coverage", res["feature_coverage"])
    for k in arms:
        r = res["test"][k]
        print(f"  {k:10s} val {val_auc[k]:.4f}  test {r['estimate']:.4f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]")
    for k, r in res["contrasts"].items():
        print(f"  {k:22s} {r['estimate']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] p={r['p_boot']:.3f}")
    print("history groups (mean of views):")
    for k, r in res["history_groups"].items():
        print(f"  {k:18s} n={r['n']:4d} pos={r['pos']:3d} prev={r['prevalence']:.2f} "
              f"Se={r['sens'] if r['sens'] is None else round(r['sens'], 2)} "
              f"Sp={r['spec'] if r['spec'] is None else round(r['spec'], 2)} AUC={round(r.get('auc', float('nan')), 3)}")


if __name__ == "__main__":
    main()
