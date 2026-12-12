"""Why the 3-view mean is hard to beat (new B0 ref224). Writes runs/pl/b0hp/ceiling_check.json."""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.optimize import minimize
R = "runs/pl/b0hp/lr3e-4_wd1e-2_strong_ema0.997"
V = ["DV", "LeftLat", "RightLat"]
def load(split, f):
    d = None
    for v in V:
        x = pd.read_csv(f"{R}/fold{f}/{split}_preds_{v}.csv")[["uvh_id", "grade", "label_int", "prob"]]
        x = x.rename(columns={"prob": v})
        d = x if d is None else d.merge(x[["uvh_id", v]], on="uvh_id")
    d["fold"] = f
    return d
te, thr_rows = [], []
for f in range(5):
    va, t = load("val", f), load("test", f)
    for v in V:  # per-view val-Youden threshold
        fpr, tpr, th = roc_curve(va.label_int, va[v]); t[v + "_hit"] = t[v] >= th[np.argmax(tpr - fpr)]
    fpr, tpr, th = roc_curve(va.label_int, va[V].mean(1)); t["mean_hit"] = t[V].mean(1) >= th[np.argmax(tpr - fpr)]
    te.append(t)
d = pd.concat(te); y = d.label_int.values; P = d[V].values
out = {"n": len(d), "pos": int(y.sum())}
out["view_auc"] = {v: roc_auc_score(y, d[v]) for v in V}
out["mean_auc"] = roc_auc_score(y, P.mean(1))
out["oracle_best_view_auc"] = roc_auc_score(y, np.where(y == 1, P.max(1), P.min(1)))
lz = np.log(np.clip(P, 1e-6, 1 - 1e-6) / (1 - np.clip(P, 1e-6, 1 - 1e-6)))
def neg(w):
    w = np.abs(w) / np.abs(w).sum(); return -roc_auc_score(y, (P * w).sum(1))
r = minimize(neg, np.ones(3) / 3, method="Nelder-Mead")
w = np.abs(r.x) / np.abs(r.x).sum()
out["best_fixed_weights_on_test"] = {"weights": dict(zip(V, w.round(3).tolist())), "auc": -r.fun}
hits = d[[v + "_hit" for v in V]].values
pos = y == 1
out["pos_missed_by_all_views"] = int((~hits[pos]).all(1).sum())
out["pos_missed_by_all_frac"] = float((~hits[pos]).all(1).mean())
out["missed_by_all_grades"] = d[pos][(~hits[pos]).all(1)].grade.value_counts().to_dict()
out["pos_caught_by_some_view_missed_by_mean"] = int((hits[pos].any(1) & ~d.mean_hit.values[pos]).sum())
out["views_all_agree_frac"] = float(((hits.all(1)) | (~hits).all(1)).mean())
out["within_class_logit_corr"] = {c: np.corrcoef(lz[y == c].T)[np.triu_indices(3, 1)].round(2).tolist() for c in (0, 1)}
json.dump(out, open("runs/pl/b0hp/ceiling_check.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
