"""Compare two 5-fold per-view run directories (fold{f}/test_preds_{view}.csv):
per-view and mean-of-views pooled test AUC, plus the paired dog-level bootstrap delta.
Usage: python reproduce/compare_runs.py <original_dir> <reproduced_dir>"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

VIEWS = ["DV", "LeftLat", "RightLat"]


def load(d):
    rows = []
    for f in range(5):
        per = []
        for v in VIEWS:
            p = pd.read_csv(os.path.join(d, f"fold{f}", f"test_preds_{v}.csv"))
            pcol = "prob" if "prob" in p else [c for c in p.columns if "prob" in c][0]
            lab = "label" if "label" in p else [c for c in p.columns if c.startswith("label")][0]
            per.append(p[["uvh_id", lab, pcol]].rename(columns={lab: "y", pcol: v}).set_index("uvh_id"))
        m = per[0].join(per[1][["LeftLat"]]).join(per[2][["RightLat"]], how="inner")
        rows.append(m)
    df = pd.concat(rows)
    df["mean"] = df[VIEWS].mean(axis=1)
    return df


a, b = load(sys.argv[1]), load(sys.argv[2])
sp_all = pd.read_csv("splits.csv").set_index("uvh_id")
ids = a.index.intersection(b.index).intersection(sp_all.index)  # studies in the current split
a, b = a.loc[ids], b.loc[ids]
print(f"n studies = {len(ids)} (positives {int(a.y.sum())})")
for c in VIEWS + ["mean"]:
    print(f"{c:9s} original {roc_auc_score(a.y, a[c]):.4f}  reproduced {roc_auc_score(b.y, b[c]):.4f}")
sp = sp_all.loc[ids, "patient"].values
dogs = pd.unique(sp); idx = {d: np.where(sp == d)[0] for d in dogs}
rng = np.random.default_rng(0); ds = []
for _ in range(2000):
    s = np.concatenate([idx[d] for d in rng.choice(dogs, len(dogs))])
    if a.y.values[s].min() == a.y.values[s].max(): continue
    ds.append(roc_auc_score(b.y.values[s], b["mean"].values[s]) - roc_auc_score(a.y.values[s], a["mean"].values[s]))
lo, hi = np.percentile(ds, [2.5, 97.5])
d = roc_auc_score(b.y, b["mean"]) - roc_auc_score(a.y, a["mean"])
print(f"delta (reproduced - original), mean of views: {d:+.4f}  95% dog-level CI [{lo:+.4f}, {hi:+.4f}]")
print("REPRODUCED within seed noise (|delta| <= 0.01)" if abs(d) <= 0.01 else "DIFFERS by more than seed noise")
