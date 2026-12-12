"""Dog-level (patient-clustered) paired bootstrap for the headline 5-fold comparisons.

The earlier CIs (cv_summary.py, cv_combos.py, fusion_cv*.py) resample STUDIES. 162 of
1,935 dogs contribute 2-6 studies, so studies are not independent; the correct unit is
the dog. This script resamples dogs (all of a dog's studies enter or leave together),
10,000 resamples, and reports both the study-level and the dog-level interval, plus a
two-sided bootstrap p-value, for:
  EfficientNet-B0 (Aug 5-fold table): 3-view mean AUC; mean - each single view;
    joint 3-view - mean; 3-view mean - each 2-view mean;
  final model (ConvNeXt-S, per-view Platt + logit mean): AUC; minus calibrated B0;
  operating points of the B0 3-view mean and of the final model: sensitivity /
    specificity, threshold chosen on each fold's val (Youden) and applied to its test.
Also re-runs the original study-level bootstrap with 5 seeds to show the Monte-Carlo
wobble in the third decimal of the CI limits.

Usage: python -m cardiomegaly.evaluation.dog_level_stats -> runs/pl/dog_level_stats.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cardiomegaly.evaluation.cv_summary import FOLDS
from cardiomegaly.fusion.ensemble import VIEWS
from cardiomegaly.training.train import youden_threshold

N_BOOT = 10000
SEED = 42
JOINT = "joint_DV-LeftLat-RightLat"


def load_b0(split):
    rows = []
    for f in FOLDS:
        d = f"runs/pl/fold{f}"
        m = None
        for v in VIEWS + [JOINT]:
            p = pd.read_csv(f"{d}/{split}_preds_{v}.csv")[["uvh_id", "label_int", "prob"]]
            p = p.rename(columns={"prob": f"p_{v}"})
            m = p if m is None else m.merge(p, on=["uvh_id", "label_int"])
        m["fold"] = f
        rows.append(m)
    t = pd.concat(rows, ignore_index=True)
    t["p_mean"] = t[[f"p_{v}" for v in VIEWS]].mean(1)
    for name, vs in {"DV+L": ["DV", "LeftLat"], "DV+R": ["DV", "RightLat"],
                     "L+R": ["LeftLat", "RightLat"]}.items():
        t[f"p_{name}"] = t[[f"p_{v}" for v in vs]].mean(1)
    return t


def clusters(ids, patients):
    """List of index arrays, one per dog."""
    g = pd.Series(np.arange(len(ids))).groupby(patients.values)
    return [np.asarray(ix) for ix in g.indices.values()]


def boot(stat, n, groups=None, seed=SEED, n_boot=N_BOOT, y=None):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        if groups is None:
            i = rng.integers(0, n, n)
        else:
            i = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        if y is not None and len(np.unique(y[i])) < 2:
            continue
        out.append(stat(i))
    return np.asarray(out)


def summarise(est, bs):
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return {"estimate": float(est), "ci95": [float(lo), float(hi)], "p_boot": float(p)}


def fmt(r, pct=False):
    k = 100 if pct else 1
    d = 1 if pct else 3
    p = "<0.0001" if r["p_boot"] == 0 else f"{r['p_boot']:.4f}"
    return (f"{r['estimate'] * k:+.{d}f} [{r['ci95'][0] * k:+.{d}f}, {r['ci95'][1] * k:+.{d}f}]"
            f"  p={p}")


def main():
    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    t = load_b0("test").merge(sp, on="uvh_id")
    v = load_b0("val")
    y = t["label_int"].values
    groups = clusters(t["uvh_id"], t["patient"])
    print(f"B0 OOF: {len(t)} studies, {len(groups)} dogs, "
          f"{sum(len(g) > 1 for g in groups)} with >1 study, {y.sum()} positive")

    auc = lambda col: (lambda i: roc_auc_score(y[i], t[col].values[i]))
    diff = lambda a, b: (lambda i: roc_auc_score(y[i], t[a].values[i])
                         - roc_auc_score(y[i], t[b].values[i]))
    tests = {
        "B0 3-view mean AUC": auc("p_mean"),
        "mean - DV": diff("p_mean", "p_DV"),
        "mean - LeftLat": diff("p_mean", "p_LeftLat"),
        "mean - RightLat": diff("p_mean", "p_RightLat"),
        "joint 3-view - mean": diff(f"p_{JOINT}", "p_mean"),
        "mean - mean(DV+L)": diff("p_mean", "p_DV+L"),
        "mean - mean(DV+R)": diff("p_mean", "p_DV+R"),
        "mean - mean(L+R)": diff("p_mean", "p_L+R"),
    }
    out = {"n_studies": int(len(t)), "n_dogs": len(groups), "n_boot": N_BOOT,
           "seed": SEED, "comparisons": {}}
    print(f"\n{'comparison':22s} {'study-level [95% CI]':>40s}   {'dog-level [95% CI]':>40s}")
    for name, fn in tests.items():
        est = fn(np.arange(len(y)))
        st = summarise(est, boot(fn, len(y), y=y))
        dg = summarise(est, boot(fn, len(y), groups, y=y))
        if name.endswith("AUC"):
            st["p_boot"] = dg["p_boot"] = float("nan")
        out["comparisons"][name] = {"study_level": st, "dog_level": dg}
        print(f"{name:22s} {fmt(st):>40s}   {fmt(dg):>40s}")

    # Monte-Carlo wobble of the ORIGINAL study-level bootstrap (2,000 resamples)
    print("\nOriginal study-level bootstrap (2,000 resamples) under 5 seeds:")
    wob = {}
    for name in ["B0 3-view mean AUC", "mean - LeftLat"]:
        lims = []
        for s in range(40, 45):
            bs = boot(tests[name], len(y), seed=s, n_boot=2000, y=y)
            lims.append([float(x) for x in np.percentile(bs, [2.5, 97.5])])
        wob[name] = lims
        print(f"  {name:22s} " + "  ".join(f"[{a:.4f}, {b:.4f}]" for a, b in lims))
    out["mc_wobble_study_level_2000"] = wob

    # operating points: per-fold val Youden threshold applied to that fold's test
    def op(test_df, val_df, col):
        pred = np.zeros(len(test_df), int)
        ths = []
        for f in FOLDS:
            vm = val_df["fold"] == f
            th = youden_threshold(val_df.loc[vm, col].values, val_df.loc[vm, "label_int"].values)
            ths.append(th)
            tm = (test_df["fold"] == f).values
            pred[tm] = (test_df.loc[tm, col].values >= th).astype(int)
        return pred, ths

    def sens_spec(yy, pred, grp):
        se = lambda i: pred[i][yy[i] == 1].mean()
        sp_ = lambda i: 1 - pred[i][yy[i] == 0].mean()
        res = {}
        for k, fn in [("sensitivity", se), ("specificity", sp_)]:
            est = fn(np.arange(len(yy)))
            res[k] = {"estimate": float(est),
                      "ci95_study": [float(x) for x in np.percentile(
                          boot(fn, len(yy), y=yy), [2.5, 97.5])],
                      "ci95_dog": [float(x) for x in np.percentile(
                          boot(fn, len(yy), grp, y=yy), [2.5, 97.5])]}
        return res

    print("\nOperating points (threshold = val Youden per fold):")
    out["operating_points"] = {}
    pred, ths = op(t, v, "p_mean")
    r = sens_spec(y, pred, groups)
    r["thresholds"] = [float(x) for x in ths]
    out["operating_points"]["B0 3-view mean"] = r
    for c in ["p_DV", "p_LeftLat", "p_RightLat"]:
        pc, _ = op(t, v, c)
        out["operating_points"][f"B0 {c[2:]}"] = {
            "sensitivity": float(pc[y == 1].mean()), "specificity": float(1 - pc[y == 0].mean())}

    fm = pd.read_csv("runs/pl/best_model_oof.csv").merge(sp, on="uvh_id")
    E = json.load(open("runs/pl/best_model_eval.json"))
    yo = E["operating_points"]["youden"]
    out["operating_points"]["final model (ConvNeXt-S)"] = {
        "sensitivity": yo["sensitivity"], "specificity": yo["specificity"]}
    for k, val in out["operating_points"].items():
        s_, p_ = val["sensitivity"], val["specificity"]
        s_ = s_["estimate"] if isinstance(s_, dict) else s_
        p_ = p_["estimate"] if isinstance(p_, dict) else p_
        print(f"  {k:28s} sens {s_:.3f}  spec {p_:.3f}")
    b = out["operating_points"]["B0 3-view mean"]
    print("  B0 mean, dog-level CI: sens [%.3f, %.3f]  spec [%.3f, %.3f]"
          % (*b["sensitivity"]["ci95_dog"], *b["specificity"]["ci95_dog"]))

    # final model vs calibrated B0, dog-level
    from cardiomegaly.evaluation.eval_best_model import calibrated_fusion
    b0c, _ = calibrated_fusion("")
    m = fm.merge(b0c[["uvh_id", "prob"]], on="uvh_id", suffixes=("", "_b0"))
    ym = m["label"].values
    gm = clusters(m["uvh_id"], m["patient"])
    fa = lambda i: roc_auc_score(ym[i], m["prob"].values[i])
    fd = lambda i: fa(i) - roc_auc_score(ym[i], m["prob_b0"].values[i])
    out["final_model"] = {
        "auc": {"study_level": summarise(fa(np.arange(len(ym))), boot(fa, len(ym), y=ym)),
                "dog_level": summarise(fa(np.arange(len(ym))), boot(fa, len(ym), gm, y=ym))},
        "minus_calibrated_B0": {
            "study_level": summarise(fd(np.arange(len(ym))), boot(fd, len(ym), y=ym)),
            "dog_level": summarise(fd(np.arange(len(ym))), boot(fd, len(ym), gm, y=ym))}}
    fmd = out["final_model"]
    print("\nFinal model AUC        study %s   dog %s" % (fmt(fmd["auc"]["study_level"]),
                                                       fmt(fmd["auc"]["dog_level"])))
    print("Final - calibrated B0  study %s   dog %s"
          % (fmt(fmd["minus_calibrated_B0"]["study_level"]),
             fmt(fmd["minus_calibrated_B0"]["dog_level"])))

    json.dump(out, open("runs/pl/dog_level_stats.json", "w"), indent=2)
    print("\nsaved -> runs/pl/dog_level_stats.json")


if __name__ == "__main__":
    main()
