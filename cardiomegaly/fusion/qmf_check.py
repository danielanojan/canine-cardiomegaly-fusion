"""QMF-style check on B0 OOF preds: does per-view confidence predict per-view loss,
and does confidence-gated logit fusion beat the mean? gamma fit on val per fold."""
import os, sys, numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from cardiomegaly.evaluation.cv_summary import FOLDS, boot_ci
from cardiomegaly.fusion.ensemble import VIEWS, load_aligned
from cardiomegaly.fusion.fusion import logit

def platt_z(vz, vl, tz):
    out_v, out_t = [], []
    for i in range(vz.shape[1]):
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(vz[:, [i]], vl)
        out_v.append(lr.decision_function(vz[:, [i]])); out_t.append(lr.decision_function(tz[:, [i]]))
    return np.column_stack(out_v), np.column_stack(out_t)

def gated(z, gamma):
    u = -np.abs(z)                       # uncertainty = small margin
    w = np.exp(-gamma * u); w /= w.sum(1, keepdims=True)
    return (w * z).sum(1)

GAMMAS = np.linspace(0, 2, 21)
P = {"mean": [], "platt_logit_mean": [], "gated_conf": []}; L = []; corr = {v: [] for v in VIEWS}; gs = []
for f in FOLDS:
    d = f"runs/pl/fold{f}"
    val, test = load_aligned(d, "val"), load_aligned(d, "test")
    vl, tl = val.label_int.values, test.label_int.values
    vp = val[[f"prob_{v}" for v in VIEWS]].values; tp = test[[f"prob_{v}" for v in VIEWS]].values
    vz, tz = platt_z(logit(vp), vl, logit(tp))
    # QMF condition: corr(uncertainty, per-view BCE) on test
    for i, v in enumerate(VIEWS):
        p = 1 / (1 + np.exp(-tz[:, i])); bce = -(tl * np.log(p) + (1 - tl) * np.log(1 - p))
        corr[v].append(pearsonr(-np.abs(tz[:, i]), bce)[0])
    g = GAMMAS[np.argmax([roc_auc_score(vl, gated(vz, g)) for g in GAMMAS])]; gs.append(g)
    P["mean"].append(tp.mean(1)); P["platt_logit_mean"].append(tz.mean(1)); P["gated_conf"].append(gated(tz, g))
    L.append(tl)
lab = np.concatenate(L)
print("corr(uncertainty, view loss) per fold:", {v: np.round(c, 2).tolist() for v, c in corr.items()})
print("gamma chosen on val:", gs)
base = np.concatenate(P["mean"])
for k, v in P.items():
    s = np.concatenate(v)
    _, lo, hi = boot_ci(lambda i: roc_auc_score(lab[i], s[i]) - roc_auc_score(lab[i], base[i]), lab)
    print(f"{k:18s} AUC {roc_auc_score(lab, s):.4f}  delta vs mean [{lo:+.4f},{hi:+.4f}]")
