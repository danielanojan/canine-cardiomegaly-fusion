"""Results of the TMC part of run_tmcms_queue.sh (2026-11-06), B0, 5 folds, pooled test n=2148.

Trusted Multi-View Classification (Han et al.), evidential B0 per view:
  tmc_separate  3 separately trained evidential per-view models, Dempster-Shafer
                combined offline (reduced DS rule, same as train_tmc.ds_combine)
  edl_mean      same per-view models, plain mean of their probabilities (descriptive)
  tmc_joint     original joint TMC (3 branches + fused loss), fused output
Selection between tmc_separate and tmc_joint on mean val AUC (separate: AUC of the DS
fusion on val; joint: its own val_auc_at_selection). Test only to report: pooled AUC,
dog-level bootstrap CI, paired deltas vs B0 mean of views (0.857) and B0 joint concat.

Key question: does the per-view evidential uncertainty u track per-view error
(learned attention did not)?  Per view, pooled test:
  * Spearman(u_v, |y - p_v|), next to the trivial baseline Spearman(H(p_v), |y - p_v|)
    (H = binary entropy of the same model's probability; u is only interesting if it
    beats what the probability itself already says);
  * AUROC of u_v (and of H(p_v)) for detecting a wrong call (|y - p_v| > 0.5);
  * lowest-u view == most-correct view (chance 1/3), vs lowest-entropy view;
  * cross-model: does evidential u_v flag the STANDARD B0 view's errors?
Fused u: selective prediction (AUC on the 80 % / 50 % most certain studies), vs B0
mean of views retained by its own entropy; mean fused u by grade.

Usage: python -m cardiomegaly.analysis.analyse_tmc
  -> $ATTN_OUT (default runs/attention_analysis)/tmc.json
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
K = 2


def ds_combine(alphas):
    """numpy port of train_tmc.ds_combine; alphas list of (N, K)."""
    def opinion(a):
        s = a.sum(-1, keepdims=True)
        return (a - 1) / s, K / s
    b, u = opinion(alphas[0])
    for a in alphas[1:]:
        b2, u2 = opinion(a)
        bb = b[:, :, None] * b2[:, None, :]
        conflict = bb.sum((1, 2)) - np.trace(bb, axis1=1, axis2=2)
        scale = 1 / (1 - conflict)[:, None]
        b = scale * (b * b2 + b * u2 + b2 * u)
        u = scale * (u * u2)
    return b * (K / u) + 1


def ent(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def load_split(split):
    """-> (frame with separate per-view + joint columns, per-fold val-sel dict)."""
    rows, sel = [], {"tmc_separate": [], "tmc_joint": [], "edl_mean": []}
    for f in FOLDS:
        d = f"runs/pl/tmc/fold{f}"
        m = None
        for v in VIEWS:
            p = pd.read_csv(f"{d}/{split}_preds_tmc_{v}.csv")
            p = p[["uvh_id", "grade", "label_int", f"prob_{v}", f"u_{v}", f"e0_{v}", f"e1_{v}"]]
            m = p if m is None else m.merge(p, on=["uvh_id", "grade", "label_int"])
        j = pd.read_csv(f"{d}/{split}_preds_tmc_joint_{TAGV}.csv")
        j = j[["uvh_id", "prob", "u"] + [f"{c}_{v}" for v in VIEWS for c in ("prob", "u")]]
        j.columns = ["uvh_id"] + [f"j_{c}" for c in j.columns[1:]]
        m = m.merge(j, on="uvh_id")
        alphas = [m[[f"e0_{v}", f"e1_{v}"]].values + 1 for v in VIEWS]
        a = ds_combine(alphas)
        m["sep_prob"], m["sep_u"] = a[:, 1] / a.sum(1), K / a.sum(1)
        m["edl_mean"] = m[[f"prob_{v}" for v in VIEWS]].mean(1)
        m["fold"] = f
        rows.append(m)
        if split == "val":
            y = m["label_int"].values
            sel["tmc_separate"].append(roc_auc_score(y, m["sep_prob"]))
            sel["edl_mean"].append(roc_auc_score(y, m["edl_mean"]))
            sel["tmc_joint"].append(json.load(open(
                f"{d}/metrics_tmc_joint_{TAGV}.json"))["val_auc_at_selection"])
    return pd.concat(rows, ignore_index=True), {k: float(np.mean(v)) for k, v in sel.items() if v}


def spearman(a, b):
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def auroc_wrong(score, err):
    wrong = err > 0.5
    return float(roc_auc_score(wrong, score)) if 0 < wrong.sum() < len(wrong) else None


def main():
    b0 = load_b0("test").merge(pd.read_csv("splits.csv")[["uvh_id", "patient"]], on="uvh_id")
    t, _ = load_split("test")
    _, sel = load_split("val")
    t = b0.merge(t.drop(columns=["label_int"]), on="uvh_id", how="left", suffixes=("", "_tmc"))
    assert t["sep_prob"].notna().all() and len(t) == len(b0)
    y = t["label_int"].values
    groups = clusters(t["uvh_id"], t["patient"])
    refs = {"mean_of_views": t["p_mean"].values,
            "joint_concat": t[[c for c in t.columns if c.startswith("p_joint")][0]].values}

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

    # ---- AUC of every output
    outs = {"tmc_separate": t["sep_prob"].values, "edl_mean": t["edl_mean"].values,
            "tmc_joint": t["j_prob"].values}
    single = {f"edl_{v}": t[f"prob_{v}"].values for v in VIEWS}
    single.update({f"joint_branch_{v}": t[f"j_prob_{v}"].values for v in VIEWS})
    single.update({f"b0_{v}": t[f"p_{v}"].values for v in VIEWS})
    res["single_view_test_auc"] = {k: float(roc_auc_score(y, p)) for k, p in single.items()}
    print("single views: " + "  ".join(f"{k} {v:.3f}" for k, v in res["single_view_test_auc"].items()))
    res["fusion"] = {}
    for k, p in outs.items():
        r = {"val_sel_auc_mean": sel[k], "test": ci(p),
             "vs_mean_of_views": delta(p, refs["mean_of_views"]),
             "vs_joint_concat": delta(p, refs["joint_concat"])}
        res["fusion"][k] = r
        a = r["test"]
        print(f"  {k:13s} val {sel[k]:.3f}  test {a['estimate']:.3f} [{a['ci95'][0]:.3f},{a['ci95'][1]:.3f}]"
              f"  vs mean {fmt(r['vs_mean_of_views'])}  vs concat {fmt(r['vs_joint_concat'])}")
    chosen = max(["tmc_separate", "tmc_joint"], key=lambda k: sel[k])
    res["selected"] = chosen
    print(f"  SELECTED (val, separate vs joint): {chosen}")
    res["tmc_separate_vs_edl_mean"] = delta(outs["tmc_separate"], outs["edl_mean"])
    print(f"  DS combine vs plain mean of the same evidential views: {fmt(res['tmc_separate_vs_edl_mean'])}")

    # ---- does u track per-view error?
    rel = {}
    for src, pcol, ucol in [("separate", "prob_{v}", "u_{v}"), ("joint_branch", "j_prob_{v}", "j_u_{v}")]:
        P = np.stack([t[pcol.format(v=v)].values for v in VIEWS], 1)
        U = np.stack([t[ucol.format(v=v)].values for v in VIEWS], 1)
        E = np.abs(y[:, None] - P)
        H = ent(P)
        rr = {"per_view": {}}
        for i, v in enumerate(VIEWS):
            rr["per_view"][v] = {
                "spearman_u_err": spearman(U[:, i], E[:, i]),
                "spearman_entropy_err": spearman(H[:, i], E[:, i]),
                "auroc_u_wrong": auroc_wrong(U[:, i], E[:, i]),
                "auroc_entropy_wrong": auroc_wrong(H[:, i], E[:, i]),
                "spearman_u_entropy": spearman(U[:, i], H[:, i]),
                "mean_u": float(U[:, i].mean())}
        best = E.argmin(1)
        rr["lowest_u_is_most_correct_view"] = float((U.argmin(1) == best).mean())
        rr["lowest_entropy_is_most_correct_view"] = float((H.argmin(1) == best).mean())
        if src == "separate":  # cross-model: evidential u vs standard B0 view errors
            Eb = np.abs(y[:, None] - np.stack([t[f"p_{v}"].values for v in VIEWS], 1))
            Hb = ent(np.stack([t[f"p_{v}"].values for v in VIEWS], 1))
            rr["cross_model_b0"] = {v: {"spearman_u_b0err": spearman(U[:, i], Eb[:, i]),
                                        "spearman_b0entropy_b0err": spearman(Hb[:, i], Eb[:, i])}
                                    for i, v in enumerate(VIEWS)}
            rr["lowest_u_is_most_correct_b0_view"] = float((U.argmin(1) == Eb.argmin(1)).mean())
        rel[src] = rr
        print(f"\n== u vs per-view error ({src})")
        for v, d in rr["per_view"].items():
            print(f"  {v:8s} rho(u,err) {d['spearman_u_err']:+.2f} (entropy {d['spearman_entropy_err']:+.2f})"
                  f"  AUROC wrong: u {d['auroc_u_wrong']:.3f} entropy {d['auroc_entropy_wrong']:.3f}"
                  f"  rho(u,H) {d['spearman_u_entropy']:+.2f}  mean u {d['mean_u']:.3f}")
        print(f"  lowest-u view = most-correct {rr['lowest_u_is_most_correct_view']:.2f}"
              f"  (lowest-entropy {rr['lowest_entropy_is_most_correct_view']:.2f}, chance 0.33)")
        if src == "separate":
            for v, d in rr["cross_model_b0"].items():
                print(f"  cross-model {v:8s} rho(u_edl, B0 err) {d['spearman_u_b0err']:+.2f}"
                      f"  (B0 own entropy {d['spearman_b0entropy_b0err']:+.2f})")
            print(f"  lowest-u view = most-correct B0 view {rr['lowest_u_is_most_correct_b0_view']:.2f}")
    res["uncertainty_vs_error"] = rel

    # ---- fused u: selective prediction + by grade
    sp = {}
    cands = {"tmc_separate (by fused u)": (outs["tmc_separate"], t["sep_u"].values),
             "tmc_joint (by fused u)": (outs["tmc_joint"], t["j_u"].values),
             "b0_mean_of_views (by entropy)": (refs["mean_of_views"], ent(refs["mean_of_views"]))}
    print("\n== selective prediction (keep most certain studies)")
    for k, (p, u) in cands.items():
        sp[k] = {}
        for cov in (1.0, 0.8, 0.5):
            keep = u <= np.quantile(u, cov)
            sp[k][f"cov{cov}"] = {"auc": float(roc_auc_score(y[keep], p[keep])),
                                  "pos_rate": float(y[keep].mean())}
        print(f"  {k:32s} " + "  ".join(f"cov {c[3:]} AUC {d['auc']:.3f} (pos {d['pos_rate']:.2f})"
                                         for c, d in sp[k].items()))
    res["selective_prediction"] = sp
    g = t.groupby("grade")[["sep_u", "j_u"]].mean()
    res["fused_u_by_grade"] = g.round(4).to_dict()
    print("\nmean fused u by grade:\n" + g.round(3).to_string())

    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/tmc.json", "w"), indent=2)
    print(f"\nsaved -> {OUT}/tmc.json")


if __name__ == "__main__":
    main()
