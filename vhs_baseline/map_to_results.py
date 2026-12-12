"""Map the automated VHS / CTR baseline (run_vhs_ctr.py) onto the study labels and our B0 results.

Per study:
  VHS   = mean of the lateral views that segmented (both -> mean of 2; one -> that one; none -> missing)
  CTR   = from the DV view (separate measurement, not VHS)
  calls = VHS > 10.7 and CTR >= 0.667 (thresholds from the authors' code), 'auto' = VHS call if VHS exists,
          else CTR call; plus a fair VHS threshold chosen per fold on our validation fold (Youden), like B0.
B0     = mean of the 3 view probabilities, OOF test predictions; call at the per-fold validation-Youden
         threshold. Two recipes: tuned (lr3e-4 wd1e-2 strong aug + EMA; candidate paper model) and original.

Outputs (out/): vhs_vs_b0.xlsx (per-study sheet + summaries), vhs_vs_b0_summary.json; printed report.
Run with the project python: python map_to_results.py
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
VHS_T, CTR_T = 10.7, 2 / 3
B0 = {"b0_tuned": os.path.join(ROOT, "runs/pl/b0hp/lr3e-4_wd1e-2_strong_ema0.997"),
      "b0_original": os.path.join(ROOT, "runs/pl")}
VIEWS = ["DV", "LeftLat", "RightLat"]
N_BOOT = 2000


def youden(y, s):
    fpr, tpr, th = roc_curve(y, s)
    return th[np.argmax(tpr - fpr)]


def b0_preds(root):
    out = []
    for f in range(5):
        d = {}
        for split in ("val", "test"):
            m = None
            for v in VIEWS:
                x = pd.read_csv(f"{root}/fold{f}/{split}_preds_{v}.csv")[["uvh_id", "label_int", "prob"]]
                x = x.rename(columns={"prob": v})
                m = x if m is None else m.merge(x[["uvh_id", v]], on="uvh_id")
            m["p"] = m[VIEWS].mean(1)
            d[split] = m
        t = d["test"][["uvh_id", "p"]].copy()
        t["thr"] = youden(d["val"].label_int, d["val"].p)
        t["call"] = (t.p >= t.thr).astype(int)
        out.append(t)
    return pd.concat(out)


def metrics(y, call):
    y, call = np.asarray(y), np.asarray(call)
    tp, tn = ((call == 1) & (y == 1)).sum(), ((call == 0) & (y == 0)).sum()
    fp, fn = ((call == 1) & (y == 0)).sum(), ((call == 0) & (y == 1)).sum()
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {"n": int(len(y)), "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
            "sensitivity": round(se, 3), "specificity": round(sp, 3),
            "balanced_acc": round((se + sp) / 2, 3), "accuracy": round((tp + tn) / len(y), 3),
            "PPV": round(tp / max(tp + fp, 1), 3), "NPV": round(tn / max(tn + fn, 1), 3)}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return round((po - pe) / (1 - pe), 3), round(po, 3)


def dog_boot_auc_diff(d, s1, s2, seed=0):
    """Paired dog-level bootstrap of AUC(s1) - AUC(s2)."""
    rng = np.random.RandomState(seed)
    groups = [g.index.values for _, g in d.groupby("patient")]
    y, a, b = d.label_int.values, d[s1].values, d[s2].values
    pos = {k: i for i, k in enumerate(d.index)}
    groups = [np.array([pos[i] for i in g]) for g in groups]
    obs = roc_auc_score(y, a) - roc_auc_score(y, b)
    diffs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.randint(0, len(groups), len(groups))])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": round(obs, 4), "ci95": [round(float(np.percentile(diffs, 2.5)), 4),
                                           round(float(np.percentile(diffs, 97.5)), 4)], "p": round(float(p), 4)}


def auc_ci(d, s, seed=0):
    rng = np.random.RandomState(seed)
    groups = [g for g in d.groupby("patient").indices.values()]
    y, x = d.label_int.values, d[s].values
    bs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.randint(0, len(groups), len(groups))])
        if y[idx].min() != y[idx].max():
            bs.append(roc_auc_score(y[idx], x[idx]))
    return [round(roc_auc_score(y, x), 4), round(float(np.percentile(bs, 2.5)), 4),
            round(float(np.percentile(bs, 97.5)), 4)]


def main():
    img = pd.read_csv(os.path.join(OUT, "vhs_ctr_per_image.csv"))
    lab = pd.read_csv(os.path.join(ROOT, "labels_per_image.csv"))
    sp = pd.read_csv(os.path.join(ROOT, "splits.csv"))
    studies = lab.groupby("uvh_id").agg(label_int=("label_int", "first"), breed=("breed", "first")).reset_index()
    studies = studies.merge(sp[["uvh_id", "patient", "grade", "cv_fold"]], on="uvh_id")

    # ---- per-study VHS / CTR
    lat = img[img.view != "DV"].pivot(index="uvh_id", columns="view", values=["vhs", "ok", "error"])
    s = pd.DataFrame(index=lat.index)
    for v in ("LeftLat", "RightLat"):
        s[f"vhs_{v}"] = pd.to_numeric(lat[("vhs", v)], errors="coerce")
        s[f"error_{v}"] = lat[("error", v)].fillna("")
    s["vhs_n_views"] = s[["vhs_LeftLat", "vhs_RightLat"]].notna().sum(1)
    s["vhs_views_used"] = np.select(
        [s.vhs_n_views == 2, s.vhs_LeftLat.notna(), s.vhs_RightLat.notna()],
        ["both laterals", "LeftLat only", "RightLat only"], "none")
    s["vhs"] = s[["vhs_LeftLat", "vhs_RightLat"]].mean(1)
    dv = img[img.view == "DV"].set_index("uvh_id")
    s = s.join(dv[["ctr", "error"]].rename(columns={"error": "error_DV"}), how="outer").reset_index()
    d = studies.merge(s, on="uvh_id", how="left")
    d["vhs_call_10.7"] = np.where(d.vhs.notna(), (d.vhs > VHS_T).astype(float), np.nan)
    d["ctr_call_0.667"] = np.where(d.ctr.notna(), (d.ctr >= CTR_T).astype(float), np.nan)
    d["auto_call"] = d["vhs_call_10.7"].fillna(d["ctr_call_0.667"])
    d["auto_source"] = np.where(d.vhs.notna(), "VHS", np.where(d.ctr.notna(), "CTR (no VHS)", "none"))

    # fair VHS threshold: Youden on our validation fold ((f+1) % 5), like the B0 calls
    d["vhs_thr_val"] = np.nan
    for f in range(5):
        v = d[(d.cv_fold == (f + 1) % 5) & d.vhs.notna()]
        d.loc[d.cv_fold == f, "vhs_thr_val"] = youden(v.label_int, v.vhs)
    d["vhs_call_valthr"] = np.where(d.vhs.notna(), (d.vhs >= d.vhs_thr_val).astype(float), np.nan)

    # ---- our B0 results
    for name, root in B0.items():
        p = b0_preds(root).rename(columns={"p": f"{name}_prob", "thr": f"{name}_thr", "call": f"{name}_call"})
        d = d.merge(p, on="uvh_id", how="left")
    d = d[d.b0_tuned_prob.notna()].reset_index(drop=True)  # the 2,148 studies with all three views

    # ---- summaries
    rep = {"n_studies": len(d), "thresholds": {"vhs": VHS_T, "ctr": round(CTR_T, 3)}}
    rep["segmentation"] = {
        "LeftLat_ok": round(d.vhs_LeftLat.notna().mean(), 3), "RightLat_ok": round(d.vhs_RightLat.notna().mean(), 3),
        "DV_ok": round(d.ctr.notna().mean(), 3), "vhs_views_used": d.vhs_views_used.value_counts().to_dict(),
        "vhs_available_by_label": d.groupby("label_int").vhs.apply(lambda x: round(x.notna().mean(), 3)).to_dict()}
    rows = []
    calls = {"VHS > 10.7 (authors)": "vhs_call_10.7", "VHS, val-chosen threshold": "vhs_call_valthr",
             "CTR >= 0.667 (authors)": "ctr_call_0.667", "Auto (VHS, else CTR)": "auto_call",
             "B0 tuned (val-Youden)": "b0_tuned_call", "B0 original (val-Youden)": "b0_original_call"}
    for subset, mask in [("all studies with that score", None), ("studies with VHS", d.vhs.notna())]:
        for nm, c in calls.items():
            m = d[c].notna() if mask is None else (mask & d[c].notna())
            r = metrics(d.loc[m, "label_int"], d.loc[m, c].astype(int))
            rows.append({"subset": subset, "method": nm, **r})
    met = pd.DataFrame(rows)

    aucs = {}
    v = d[d.vhs.notna()].copy()
    c = d[d.ctr.notna()].copy()
    aucs["on studies with VHS (n=%d)" % len(v)] = {
        "VHS": auc_ci(v, "vhs"), "B0 tuned": auc_ci(v, "b0_tuned_prob"), "B0 original": auc_ci(v, "b0_original_prob"),
        "B0 tuned - VHS": dog_boot_auc_diff(v, "b0_tuned_prob", "vhs"),
        "B0 original - VHS": dog_boot_auc_diff(v, "b0_original_prob", "vhs")}
    aucs["on studies with CTR (n=%d)" % len(c)] = {
        "CTR": auc_ci(c, "ctr"), "B0 tuned": auc_ci(c, "b0_tuned_prob"),
        "B0 tuned - CTR": dog_boot_auc_diff(c, "b0_tuned_prob", "ctr")}
    aucs["all studies"] = {"B0 tuned": auc_ci(d, "b0_tuned_prob"), "B0 original": auc_ci(d, "b0_original_prob")}
    for k in ("vhs_LeftLat", "vhs_RightLat"):
        x = d[d[k].notna()]
        aucs[f"{k} alone (n={len(x)})"] = {"AUC [95% CI]": auc_ci(x, k)}
    rep["auc"] = aucs

    agree = {}
    for nm, c1 in [("VHS>10.7 vs B0 tuned", "vhs_call_10.7"), ("VHS val-thr vs B0 tuned", "vhs_call_valthr"),
                   ("CTR vs B0 tuned", "ctr_call_0.667")]:
        m = d[c1].notna()
        k, po = kappa(d.loc[m, c1], d.loc[m, "b0_tuned_call"])
        agree[nm] = {"n": int(m.sum()), "agreement": po, "kappa": k,
                     "table": pd.crosstab(d.loc[m, c1].astype(int), d.loc[m, "b0_tuned_call"]).to_dict()}
    rep["agreement_with_b0"] = agree
    m = d.vhs.notna()
    rep["spearman_vhs_vs_b0_tuned"] = round(d.loc[m, ["vhs", "b0_tuned_prob"]].corr("spearman").iloc[0, 1], 3)

    gorder = ["No cardiomegaly", "Mild cardiomegaly", "Moderate cardiomegaly", "Severe cardiomegaly"]
    bg = []
    for g in gorder:
        x = d[d.grade == g]
        r = {"grade": g, "n": len(x), "VHS available": round(x.vhs.notna().mean(), 3),
             "median VHS": round(x.vhs.median(), 2), "median CTR": round(x.ctr.median(), 3)}
        for nm, c1 in calls.items():
            xx = x[x[c1].notna()]
            r[f"% called positive: {nm}"] = round(xx[c1].mean(), 3) if len(xx) else np.nan
        bg.append(r)
    by_grade = pd.DataFrame(bg)

    # disagreement detail
    m = d.vhs.notna()
    dis = pd.crosstab([d.loc[m, "grade"]], [d.loc[m, "vhs_call_10.7"].map({0: "VHS neg", 1: "VHS pos"}),
                                            d.loc[m, "b0_tuned_call"].map({0: "B0 neg", 1: "B0 pos"})])

    # ---- write
    cols = ["uvh_id", "patient", "cv_fold", "breed", "grade", "label_int",
            "vhs_LeftLat", "vhs_RightLat", "vhs_views_used", "vhs", "vhs_call_10.7", "vhs_thr_val", "vhs_call_valthr",
            "ctr", "ctr_call_0.667", "auto_source", "auto_call",
            "b0_tuned_prob", "b0_tuned_thr", "b0_tuned_call", "b0_original_prob", "b0_original_thr", "b0_original_call",
            "error_LeftLat", "error_RightLat", "error_DV"]
    per = d[cols].copy()
    per["vhs_agrees_b0_tuned"] = np.where(per["vhs_call_10.7"].notna(),
                                          (per["vhs_call_10.7"] == per.b0_tuned_call).astype(float), np.nan)
    per["overlay_LeftLat"] = "overlays/LeftLat/" + np.where(per.vhs_LeftLat.notna(), "", "FAILED_") + \
        per.uvh_id.astype(str) + "_LeftLat.jpg"
    per["overlay_RightLat"] = "overlays/RightLat/" + np.where(per.vhs_RightLat.notna(), "", "FAILED_") + \
        per.uvh_id.astype(str) + "_RightLat.jpg"
    per["overlay_DV"] = "overlays/DV/" + np.where(per.ctr.notna(), "", "FAILED_") + per.uvh_id.astype(str) + "_DV.jpg"
    xl = os.path.join(OUT, "vhs_vs_b0.xlsx")
    with pd.ExcelWriter(xl) as w:
        per.to_excel(w, sheet_name="per_study", index=False)
        met.to_excel(w, sheet_name="calls_vs_truth", index=False)
        pd.DataFrame([{"comparison": k, "metric": kk, "value": json.dumps(vv)} for k, v in aucs.items()
                      for kk, vv in v.items()]).to_excel(w, sheet_name="auc", index=False)
        by_grade.to_excel(w, sheet_name="by_grade", index=False)
        dis.to_excel(w, sheet_name="vhs_vs_b0_by_grade")
        pd.DataFrame([{"comparison": k, **{kk: (json.dumps(vv) if isinstance(vv, dict) else vv)
                                           for kk, vv in v.items()}} for k, v in agree.items()]).to_excel(w, sheet_name="agreement", index=False)
    rep["calls_vs_truth"] = met.to_dict("records")
    json.dump(rep, open(os.path.join(OUT, "vhs_vs_b0_summary.json"), "w"), indent=1, default=str)

    pd.set_option("display.width", 220)
    print(json.dumps({k: rep[k] for k in ("n_studies", "segmentation", "auc", "spearman_vhs_vs_b0_tuned")},
                     indent=1, default=str))
    print(met.to_string(index=False))
    print(by_grade.to_string(index=False))
    print(dis)
    print({k: {kk: vv for kk, vv in v.items() if kk != "table"} for k, v in agree.items()})
    print("wrote", xl)


if __name__ == "__main__":
    main()
