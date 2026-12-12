"""Two Table 2 rows not written to a JSON by the analysis scripts, on the final study set:
QMF-style confidence-gated mean (cardiomegaly.fusion.qmf_check) and the val-selected tuned
cross-view attention model (runs/pl/hp/lr_hi). Dog-level paired bootstrap vs the mean of views.
Run inside the final-set directory (see reproduce/07_final_set.sh): python final_set_extra.py <out.json>
"""
import contextlib
import io
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

V = ["DV", "LeftLat", "RightLat"]
R = "runs/pl"
SP = pd.read_csv("splits.csv")[["uvh_id", "patient"]]


def pooled(fmt):
    return pd.concat([pd.read_csv(fmt.format(f=f))[["uvh_id", "label_int", "prob"]] for f in range(5)])


def paired(y, x, ref, dogs, n_boot=2000, seed=42):
    ud = np.unique(dogs); idx = {g: np.where(dogs == g)[0] for g in ud}
    rng = np.random.default_rng(seed); ds = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[g] for g in rng.choice(ud, len(ud))])
        if y[ii].min() == y[ii].max():
            continue
        ds.append(roc_auc_score(y[ii], x[ii]) - roc_auc_score(y[ii], ref[ii]))
    return [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]


mean = None
for v in V:
    p = pooled(R + "/fold{f}/test_preds_" + v + ".csv").rename(columns={"prob": v})
    mean = p if mean is None else mean.merge(p[["uvh_id", v]], on="uvh_id")
mean["ref"] = mean[V].mean(axis=1)
out = {"n": int(len(mean))}

with contextlib.redirect_stdout(io.StringIO()):
    import cardiomegaly.fusion.qmf_check as q  # runs the per-fold QMF fit (no main guard)
order = pd.concat([pd.read_csv(f"{R}/fold{f}/test_preds_DV.csv")[["uvh_id"]] for f in q.FOLDS])["uvh_id"].values
d = pd.DataFrame({"uvh_id": order, "x": np.concatenate(q.P["gated_conf"]), "y": np.concatenate(q.L)})
d = d.merge(mean[["uvh_id", "ref"]], on="uvh_id").merge(SP, on="uvh_id")
y, x, r = d.y.values, d.x.values, d.ref.values
out["qmf_gated_conf"] = {"auc": roc_auc_score(y, x), "delta": roc_auc_score(y, x) - roc_auc_score(y, r),
                         "ci95": paired(y, x, r, d.patient.values)}

q2 = pooled(R + "/hp/lr_hi/fold{f}/test_preds_joint_xview_DV-LeftLat-RightLat.csv").rename(columns={"prob": "x"})
d = mean.merge(q2[["uvh_id", "x"]], on="uvh_id").merge(SP, on="uvh_id")
y, x, r = d.label_int.values, d.x.values, d.ref.values
out["xview_tuned_lr_hi"] = {"auc": roc_auc_score(y, x), "delta": roc_auc_score(y, x) - roc_auc_score(y, r),
                            "ci95": paired(y, x, r, d.patient.values)}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
