"""Usage: python scripts/diversity_stats.py <out.json>
View-error correlation vs AUC for every condition with per-view test predictions.
Within-positive-class pairwise Pearson correlation of view logits (pooled out-of-fold)."""
import json, sys, itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = "runs/pl"  # run where runs/ is (repo root or the final-set directory)
V = ["DV", "LeftLat", "RightLat"]
COND = {
 "base_separate": [f"{R}/fold{f}" for f in range(5)],
 "base_cotrained": [f"{R}/fold{f}_mutual0" for f in range(5)],
 "base_mutual": [f"{R}/fold{f}_mutual1" for f in range(5)],
 "tuned_separate": [f"{R}/b0hp/lr3e-4_wd1e-2_strong_ema0.997/fold{f}" for f in range(5)],
 **{f"meta_{v}": [f"{R}/metal2/{v}/fold{f}" for f in range(5)] for v in ["none", "concat", "offset", "film", "xattn"]},
}
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
out = {}
for name, dirs in COND.items():
    parts = []
    for d in dirs:
        w = None
        for v in V:
            p = pd.read_csv(f"{d}/test_preds_{v}.csv")[["uvh_id", "label_int", "prob"]].rename(columns={"prob": v})
            w = p if w is None else w.merge(p[["uvh_id", v]], on="uvh_id")
        parts.append(w)
    df = pd.concat(parts)
    y = df.label_int.values
    L = {v: logit(df[v].values) for v in V}
    pos = y == 1; neg = ~pos
    cp = np.mean([np.corrcoef(L[a][pos], L[b][pos])[0, 1] for a, b in itertools.combinations(V, 2)])
    cn = np.mean([np.corrcoef(L[a][neg], L[b][neg])[0, 1] for a, b in itertools.combinations(V, 2)])
    single = {v: roc_auc_score(y, df[v]) for v in V}
    out[name] = dict(n=len(df), corr_pos=round(cp, 3), corr_neg=round(cn, 3),
                     single=[round(single[v], 3) for v in V], single_avg=round(np.mean(list(single.values())), 3),
                     mean=round(roc_auc_score(y, df[V].mean(axis=1)), 3))
    print(name, out[name])
json.dump(out, open(sys.argv[1], "w"), indent=1)
