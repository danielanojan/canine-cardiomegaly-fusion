"""Usage: python scripts/oppoint_stats.py <out.json>
Secondary metrics at a validation-selected (Youden) threshold, per fold, pooled over test folds.
Tuned and base B0: single views + mean of views. Dog-level bootstrap CI for AUC already in the draft."""
import json, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, matthews_corrcoef
R = "runs/pl"  # run where runs/ is (repo root or the final-set directory)
V = ["DV", "LeftLat", "RightLat"]
RUNS = {"base": [f"{R}/fold{f}" for f in range(5)],
        "tuned": [f"{R}/b0hp/lr3e-4_wd1e-2_strong_ema0.997/fold{f}" for f in range(5)]}
def load(d, split):
    w = None
    for v in V:
        p = pd.read_csv(f"{d}/{split}_preds_{v}.csv")[["uvh_id", "label_int", "prob"]].rename(columns={"prob": v})
        w = p if w is None else w.merge(p[["uvh_id", v]], on="uvh_id")
    w["Mean"] = w[V].mean(axis=1)
    return w
out = {}
for rec, dirs in RUNS.items():
    res = {k: {"y": [], "p": [], "c": []} for k in V + ["Mean"]}
    for d in dirs:
        va, te = load(d, "val"), load(d, "test")
        for k in res:
            fpr, tpr, thr = roc_curve(va.label_int, va[k])
            t = thr[np.argmax(tpr - fpr)]
            res[k]["y"] += list(te.label_int); res[k]["p"] += list(te[k]); res[k]["c"] += list((te[k] >= t).astype(int))
    out[rec] = {}
    for k, r in res.items():
        y, p, c = map(np.array, (r["y"], r["p"], r["c"]))
        se = c[y == 1].mean(); sp = 1 - c[y == 0].mean()
        out[rec][k] = dict(auc=round(roc_auc_score(y, p), 3), sens=round(se, 3), spec=round(sp, 3),
                           bacc=round((se + sp) / 2, 3), mcc=round(matthews_corrcoef(y, c), 3), n=len(y))
        print(rec, k, out[rec][k])
json.dump(out, open(sys.argv[1], "w"), indent=1)
