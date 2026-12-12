"""Reliability-supervised fusion (RSF) of the three B0 views -- proposal 1, 2026-11-06.

Why: (a) learned attention does not know which view is right for a study (it gets no
signal for that) and (b) fusion heads trained on the training split see over-confident,
in-sample per-view logits. RSF fixes both:
  * training inputs are OUT-OF-FOLD per-view logits (train_view_oof.py), so the head
    sees honest per-view predictions and honest per-view ERRORS on ~1,300 studies;
  * a reliability head is SUPERVISED to predict each view's own error (per-view BCE of
    its OOF prediction) from that view's logit and a view-quality descriptor;
  * fusion = weighted mean of the per-view logits with w = softmax(-s * r_v), s >= 0
    learned and initialised at 0 -> training starts at the plain logit mean, and the
    per-view models (and their diversity) are never retrained.
At val/test time the per-view logits are those of the standard per-view B0 models
(runs/pl/fold{f}/{split}_preds_{view}.csv) -- the same models as the mean of views.

The view-quality descriptor is the embedding of a FROZEN ImageNet B0 (not fine-tuned,
identical for OOF and full models, so it is model-agnostic): positioning, exposure,
collimation, etc. It is cached in runs/pl/rsf/imnet_feats.npz.

Variants (all early-stopped on val AUC, mean of 5 seeds' predictions):
  stack_oof     logistic regression on the 3 OOF logits (classic stacking baseline)
  rsf_logit     reliability from the logit only (z, |z|)
  rsf_img       reliability from logit + frozen image embedding           (main)
  rsf_img_noaux rsf_img without the reliability loss (is supervision what matters?)
Outputs runs/pl/rsf/fold{f}/{val,test}_preds_rsf-{variant}_DV-LeftLat-RightLat.csv
(prob + w_{view} + r_{view}) and metrics json.
Usage: python -m cardiomegaly.training.train_rsf --fold 0 --device cuda:0
"""
from cardiomegaly import provenance  # run provenance stored in metrics JSON
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import models

from cardiomegaly.training.train import build_transforms, grade_breakdown, summarize, youden_threshold
from cardiomegaly.training.train_joint import MultiViewDataset, study_table

VIEWS = ["DV", "LeftLat", "RightLat"]
TAGV = "-".join(VIEWS)
SEEDS = [42, 1, 2, 3, 4]
FEATS = "runs/pl/rsf/imnet_feats.npz"


def imagenet_features(df, device, num_workers):
    if os.path.exists(FEATS):
        z = np.load(FEATS)
        return dict(zip(z["uvh_id"].tolist(), z["x"]))
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1).eval().to(device)
    _, eval_tf = build_transforms(224)
    dl = DataLoader(MultiViewDataset(df, VIEWS, eval_tf), batch_size=48, num_workers=num_workers)
    xs = []
    with torch.no_grad():
        for x, _ in dl:
            b, v = x.shape[:2]
            f = m.avgpool(m.features(x.flatten(0, 1).to(device))).flatten(1)
            xs.append(f.view(b, v, -1).cpu().numpy().astype(np.float16))
    x = np.concatenate(xs)
    os.makedirs(os.path.dirname(FEATS), exist_ok=True)
    np.savez(FEATS, uvh_id=df["uvh_id"].values, x=x)
    return dict(zip(df["uvh_id"].tolist(), x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class RSF(nn.Module):
    def __init__(self, feat_dim, use_img, d=32, dropout=0.3):
        super().__init__()
        self.use_img = use_img
        self.norm = nn.LayerNorm(feat_dim)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, d), nn.GELU())
        self.view_emb = nn.Parameter(torch.zeros(len(VIEWS), d))
        self.rel = nn.Sequential(nn.Linear(d + 2, d), nn.GELU(), nn.Linear(d, 1))
        self.s = nn.Parameter(torch.zeros(1))      # sharpness, softplus-free: clamp >= 0
        self.a = nn.Parameter(torch.ones(1))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, z, g):  # z (B, V) logits, g (B, V, F) frozen image embeddings
        h = self.proj(self.norm(g)) if self.use_img else torch.zeros(
            *z.shape, self.view_emb.shape[1], device=z.device)
        h = h + self.view_emb
        r = self.rel(torch.cat([h, z.unsqueeze(-1), z.abs().unsqueeze(-1)], -1)).squeeze(-1)
        w = torch.softmax(-self.s.clamp(min=0) * r, dim=1)
        return self.a * (w * z).sum(1) + self.b, w, r


def view_loss(z, y):  # per-view BCE of a logit, the reliability target
    return np.logaddexp(0, z) - y[:, None] * z


def fit_rsf(Z, G, y, R, Zv, Gv, yv, device, use_img, aux, seed, epochs=300, patience=30):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    Z, G, Y, R, Zv, Gv = T(Z), T(G), T(y), T(R), T(Zv), T(Gv)
    model = RSF(G.shape[-1], use_img).to(device)
    n_pos = float(y.sum())
    crit = nn.BCEWithLogitsLoss(pos_weight=T([(len(y) - n_pos) / max(n_pos, 1)]))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    rm, rs = R.mean(), R.std()
    best, best_ep, best_state, since = -1.0, 0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        idx = torch.as_tensor(rng.permutation(len(y)), device=device)
        for s in range(0, len(y), 64):
            i = idx[s:s + 64]
            out, _, r = model(Z[i], G[i])
            loss = crit(out, Y[i])
            if aux > 0:
                loss = loss + aux * ((r - (R[i] - rm) / rs) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(yv, model(Zv, Gv)[0].cpu().numpy())
        if auc > best:
            best, best_ep, since = auc, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_ep, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-workers", type=int, default=10)
    args = ap.parse_args()
    provenance.capture(args)
    f, device = args.fold, args.device
    outdir = f"runs/pl/rsf/fold{f}"
    df = study_table("labels_per_image.csv", "splits.csv", VIEWS)
    feats = imagenet_features(df, device, args.num_workers)
    val_fold = (f + 1) % df["cv_fold"].nunique()
    train_folds = [k for k in range(5) if k not in (f, val_fold)]

    # train: OOF logits; val/test: the standard per-view models
    oof = None
    for v in VIEWS:
        p = pd.concat([pd.read_csv(f"{outdir}/oof_{v}_k{k}.csv") for k in train_folds])
        p = p[["uvh_id", "label_int", "logit"]].rename(columns={"logit": v})
        oof = p if oof is None else oof.merge(p, on=["uvh_id", "label_int"])
    sets = {"train": oof}
    for split, sdf in [("val", df[df.cv_fold == val_fold]), ("test", df[df.cv_fold == f])]:
        t = sdf[["uvh_id", "grade", "label_int"]]
        for v in VIEWS:
            p = pd.read_csv(f"runs/pl/fold{f}/{split}_preds_{v}.csv")[["uvh_id", "prob"]]
            t = t.merge(p.assign(**{v: logit(p["prob"].values)})[["uvh_id", v]], on="uvh_id")
        assert len(t) == len(sdf), split
        sets[split] = t.reset_index(drop=True)
    assert len(oof) == (df.cv_fold.isin(train_folds)).sum()
    Z = {s: d[VIEWS].values for s, d in sets.items()}
    G = {s: np.stack([feats[u] for u in d["uvh_id"]]).astype(np.float32) for s, d in sets.items()}
    y = {s: d["label_int"].values for s, d in sets.items()}
    R = view_loss(Z["train"], y["train"])
    print(f"fold {f}: OOF per-view train AUC " + "/".join(
        f"{roc_auc_score(y['train'], Z['train'][:, i]):.3f}" for i in range(3))
        + f"  logit-mean train(OOF) {roc_auc_score(y['train'], Z['train'].mean(1)):.3f} "
        f"val {roc_auc_score(y['val'], Z['val'].mean(1)):.3f} "
        f"test {roc_auc_score(y['test'], Z['test'].mean(1)):.3f}", flush=True)

    results = {}
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(Z["train"], y["train"])
    pv, pt = lr.predict_proba(Z["val"])[:, 1], lr.predict_proba(Z["test"])[:, 1]
    results["stack_oof"] = dict(val=pv, test=pt, sel=roc_auc_score(y["val"], pv), ep=None,
                                wv=None, wt=None, rv=None, rt=None)
    for name, use_img, aux in [("rsf_logit", False, 1.0), ("rsf_img", True, 1.0),
                               ("rsf_img_noaux", True, 0.0)]:
        acc = {k: [] for k in ("val", "test", "wv", "wt", "rv", "rt", "sel", "ep")}
        for seed in SEEDS:
            m, ep, sel = fit_rsf(Z["train"], G["train"], y["train"], R, Z["val"], G["val"],
                                 y["val"], device, use_img, aux, seed)
            with torch.no_grad():
                for s, kp, kw, kr in [("val", "val", "wv", "rv"), ("test", "test", "wt", "rt")]:
                    o, w, r = m(torch.as_tensor(Z[s], dtype=torch.float32, device=device),
                                torch.as_tensor(G[s], dtype=torch.float32, device=device))
                    acc[kp].append(torch.sigmoid(o).cpu().numpy())
                    acc[kw].append(w.cpu().numpy())
                    acc[kr].append(r.cpu().numpy())
            acc["sel"].append(sel)
            acc["ep"].append(ep)
        results[name] = {k: (np.mean(v, 0) if k not in ("ep",) else v) for k, v in acc.items()}
        results[name]["sel"] = float(np.mean(acc["sel"]))

    for name, r in results.items():
        tag = f"rsf-{name}_{TAGV}"
        thr = youden_threshold(r["val"], y["val"])
        test = summarize(r["test"], y["test"], thr)
        test["by_grade"] = grade_breakdown(r["test"], y["test"], sets["test"]["grade"].values, thr)
        rel = {}
        if r["rt"] is not None:  # does predicted unreliability track the real per-view loss?
            true_loss = view_loss(Z["test"], y["test"])
            rel = {"spearman_r_vs_true_view_loss": {
                       v: float(pd.Series(r["rt"][:, i]).corr(pd.Series(true_loss[:, i]), method="spearman"))
                       for i, v in enumerate(VIEWS)},
                   "top_weight_is_lowest_loss_view": float(
                       (r["wt"].argmax(1) == true_loss.argmin(1)).mean()),
                   "test_weight_mean": dict(zip(VIEWS, r["wt"].mean(0).tolist()))}
        for split, p, w, rr in [("val", r["val"], r["wv"], r["rv"]), ("test", r["test"], r["wt"], r["rt"])]:
            out = sets[split][["uvh_id", "grade", "label_int"]].copy()
            out["prob"] = p
            if w is not None:
                for i, v in enumerate(VIEWS):
                    out[f"w_{v}"], out[f"r_{v}"] = w[:, i], rr[:, i]
            out.to_csv(f"{outdir}/{split}_preds_{tag}.csv", index=False)
        json.dump({"provenance": provenance.INFO, "fold": f, "variant": name, "val_auc_at_selection": r["sel"],
                   "best_epochs": r["ep"], "threshold_youden_val": thr, "test": test,
                   "reliability": rel, "seeds": SEEDS},
                  open(f"{outdir}/metrics_{tag}.json", "w"), indent=2)
        print(f"[{tag}] fold {f} val(sel) {r['sel']:.4f}  TEST auc={test['auc']:.4f}"
              + (f"  w " + "/".join(f"{x:.2f}" for x in rel['test_weight_mean'].values())
                 + f"  top=lowest-loss {rel['top_weight_is_lowest_loss_view']:.2f}  rho(r,loss) "
                 + "/".join(f"{x:+.2f}" for x in rel['spearman_r_vs_true_view_loss'].values())
                 if rel else ""), flush=True)


if __name__ == "__main__":
    main()
