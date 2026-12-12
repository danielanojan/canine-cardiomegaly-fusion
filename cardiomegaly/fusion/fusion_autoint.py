"""Breed-aware multi-view fusion with AutoInt (Song et al. 2019), 2026-11-07.

Question: does adding breed information to the fusion of the 3 per-view B0 outputs improve
on the plain mean of views?

Inputs per study: 3 per-view logits (one B0 config, frozen) + breed tokens
(size3, risk_group, crossbreed, clean_breed; breeds with < MIN_BREED training studies -> 'rare').
AutoInt: each field -> d-dim embedding (numeric: value * w + b), L layers of multi-head
self-attention over the field tokens with residual projection, flatten -> logit, plus a
linear skip on the 3 logits (so it starts from a logistic stack).

Training data = honest OOF per-view logits of the outer fold's 3 TRAIN folds (train_view_oof.py:
models that never saw those studies), early stopping on the outer VAL fold, evaluated on TEST.
Val/test inputs = the full per-view models' logits (same as the paper model).
Hyperparameters picked on mean val AUC over folds; 5 seeds averaged.

Arms (same training data):
  mean            plain mean of view probabilities (paper model)
  lr              logistic regression on the 3 logits
  lr_breed        + one-hot size3 / risk_group / crossbreed
  autoint         AutoInt on the 3 logits only (control: attention fusion without breed)
  autoint_breed   AutoInt on 3 logits + 4 breed fields
Dog-level paired bootstrap on pooled test.

Usage: python -m cardiomegaly.fusion.fusion_autoint --model baseline|b0_strong_ema
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from cardiomegaly.analysis.analyse_b0hp import cfg_dir
from cardiomegaly.analysis.analyse_subgroups import MODELS
from cardiomegaly.evaluation.dog_level_stats import boot, clusters, summarise
from cardiomegaly.fusion.ensemble import VIEWS
from cardiomegaly.paths import LABELS_SRC

OOF_ROOT = {"baseline": "runs/pl/rsf", "b0_strong_ema": "runs/pl/oof_b0new"}
CAT = ["size3", "risk_group", "crossbreed", "clean_breed"]
MIN_BREED = 15
SEEDS = range(5)
GRID = [dict(d=d, layers=l, drop=p, wd=w) for d, l, p, w in
        itertools.product([8, 16], [1, 2], [0.1, 0.3], [1e-4, 1e-2])]
EPOCHS, PATIENCE, LR = 400, 40, 3e-3
N_BOOT = 2000
EPS = 1e-6
torch.set_num_threads(4)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class AutoInt(nn.Module):
    def __init__(self, n_num, cards, d, layers, drop, heads=2):
        super().__init__()
        self.num_w = nn.Parameter(torch.randn(n_num, d) * 0.1)
        self.num_b = nn.Parameter(torch.zeros(n_num, d))
        self.embs = nn.ModuleList(nn.Embedding(c, d) for c in cards)
        self.att = nn.ModuleList(nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
                                 for _ in range(layers))
        self.res = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(layers))
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(d * (n_num + len(cards)), 1)
        self.skip = nn.Linear(n_num, 1)
        nn.init.constant_(self.skip.weight, 1.0 / n_num)
        nn.init.zeros_(self.out.weight)
        self.last_attn = None

    def forward(self, xn, xc, keep_attn=False):
        h = xn.unsqueeze(-1) * self.num_w + self.num_b
        if len(self.embs):
            h = torch.cat([h, torch.stack([e(xc[:, i]) for i, e in enumerate(self.embs)], 1)], 1)
        for att, res in zip(self.att, self.res):
            a, w = att(h, h, h, need_weights=keep_attn, average_attn_weights=True)
            h = torch.relu(a + res(h))
            if keep_attn:
                self.last_attn = w
        return (self.out(self.drop(h.flatten(1))) + self.skip(xn)).squeeze(1)


def load_fold(model, f, meta):
    cfg = MODELS[model]
    tr = None
    for v in VIEWS:
        parts = [pd.read_csv(p) for p in sorted(
            os.path.join(f"{OOF_ROOT[model]}/fold{f}", x) for x in os.listdir(f"{OOF_ROOT[model]}/fold{f}")
            if x.startswith(f"oof_{v}_k") and x.endswith(".csv"))]
        assert len(parts) == 3, (model, f, v, len(parts))
        d = pd.concat(parts)[["uvh_id", "label_int", "logit"]].rename(columns={"logit": v})
        tr = d if tr is None else tr.merge(d, on=["uvh_id", "label_int"])
    out = {"train": tr}
    for split in ["val", "test"]:
        s = None
        for v in VIEWS:
            p = pd.read_csv(f"{cfg_dir(cfg, f)}/{split}_preds_{v}.csv")[["uvh_id", "label_int", "prob"]]
            p[v] = logit(p.pop("prob").values)
            s = p if s is None else s.merge(p, on=["uvh_id", "label_int"])
        out[split] = s
    for k in out:
        out[k] = out[k].merge(meta, on="uvh_id")
    counts = out["train"]["clean_breed"].value_counts()
    keep = set(counts[counts >= MIN_BREED].index)
    vocab = {}
    for c in CAT:
        for k in out:
            if c == "clean_breed":
                out[k][c] = out[k][c].where(out[k][c].isin(keep), "rare")
            out[k][c] = out[k][c].astype(str)
        vocab[c] = {x: i + 1 for i, x in enumerate(sorted(out["train"][c].unique()))}  # 0 = unseen
    for k in out:
        for c in CAT:
            out[k][c + "_id"] = out[k][c].map(vocab[c]).fillna(0).astype(int)
    return out, vocab


def tensors(d, with_breed):
    xn = torch.tensor(d[VIEWS].values, dtype=torch.float32)
    xc = torch.tensor(d[[c + "_id" for c in CAT]].values if with_breed else np.zeros((len(d), 0)), dtype=torch.long)
    return xn, xc, torch.tensor(d["label_int"].values, dtype=torch.float32)


def fit_autoint(D, vocab, hp, with_breed, seed):
    torch.manual_seed(seed)
    cards = [len(vocab[c]) + 1 for c in CAT] if with_breed else []
    m = AutoInt(len(VIEWS), cards, hp["d"], hp["layers"], hp["drop"])
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=hp["wd"])
    xn, xc, y = tensors(D["train"], with_breed)
    vn, vc, vy = tensors(D["val"], with_breed)
    pw = torch.tensor((len(y) - y.sum()) / y.sum())
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    best, best_state, since = -1, None, 0
    for ep in range(EPOCHS):
        m.train()
        opt.zero_grad()
        crit(m(xn, xc), y).backward()
        opt.step()
        m.eval()
        with torch.no_grad():
            auc = roc_auc_score(vy.numpy(), m(vn, vc).numpy())
        if auc > best + 1e-5:
            best, since = auc, 0
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE:
                break
    m.load_state_dict(best_state)
    m.eval()
    return m, best


def predict(m, d, with_breed, keep_attn=False):
    xn, xc, _ = tensors(d, with_breed)
    with torch.no_grad():
        z = m(xn, xc, keep_attn=keep_attn).numpy()
    return 1 / (1 + np.exp(-z))


def onehot(d, cols, ref):
    return np.column_stack([d[VIEWS].values] + [(d[c].values == lv).astype(float)
                                               for c in cols for lv in ref[c][1:]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    a = ap.parse_args()
    bm = pd.read_csv("runs/subgroups/breed_map.csv")
    lab = pd.read_csv(LABELS_SRC)[["UVH ID", "Breed"]].rename(columns={"UVH ID": "uvh_id", "Breed": "raw_breed"})
    meta = lab.merge(bm, on="raw_breed")[["uvh_id", "size", "risk_group", "crossbreed", "clean_breed"]]
    meta["size3"] = meta["size"].replace({"large": "large_giant", "giant": "large_giant"})
    meta = meta.drop(columns="size")

    folds = {f: load_fold(a.model, f, meta) for f in range(5)}
    preds, val_auc, attn = {}, {}, []
    # --- logistic baselines
    for arm, cols in [("lr", []), ("lr_breed", ["size3", "risk_group", "crossbreed"])]:
        ps, vs = [], []
        for f, (D, _) in folds.items():
            ref = {c: sorted(D["train"][c].unique()) for c in cols}
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(onehot(D["train"], cols, ref), D["train"]["label_int"])
            vs.append(roc_auc_score(D["val"]["label_int"], lr.predict_proba(onehot(D["val"], cols, ref))[:, 1]))
            t = D["test"][["uvh_id", "label_int"]].copy()
            t["p"] = lr.predict_proba(onehot(D["test"], cols, ref))[:, 1]
            ps.append(t)
        preds[arm], val_auc[arm] = pd.concat(ps), float(np.mean(vs))
    # --- AutoInt, HP on mean val AUC over folds
    hp_log = {}
    for arm, wb in [("autoint", False), ("autoint_breed", True)]:
        best = None
        for hp in GRID:
            vs = [np.mean([fit_autoint(D, voc, hp, wb, s)[1] for s in SEEDS[:2]]) for D, voc in folds.values()]
            hp_log[f"{arm} {hp}"] = float(np.mean(vs))
            if best is None or np.mean(vs) > best[0]:
                best = (np.mean(vs), hp)
        print(f"{arm}: best hp {best[1]} val {best[0]:.4f}", flush=True)
        ps, vs = [], []
        for f, (D, voc) in folds.items():
            pt, pv = [], []
            for s in SEEDS:
                m, _ = fit_autoint(D, voc, best[1], wb, s)
                pv.append(predict(m, D["val"], wb))
                pt.append(predict(m, D["test"], wb, keep_attn=wb))
                if wb and m.last_attn is not None:  # share of attention the 3 view tokens pay to breed tokens
                    attn.append(m.last_attn[:, :3, 3:].sum(-1).mean().item())
            vs.append(roc_auc_score(D["val"]["label_int"], np.mean(pv, 0)))
            t = D["test"][["uvh_id", "label_int"]].copy()
            t["p"] = np.mean(pt, 0)
            ps.append(t)
        preds[arm], val_auc[arm] = pd.concat(ps), float(np.mean(vs))
        val_auc[arm + "_hp"] = best[1]
    # --- mean of views reference
    ps, vs = [], []
    for f, (D, _) in folds.items():
        vs.append(roc_auc_score(D["val"]["label_int"], (1 / (1 + np.exp(-D["val"][VIEWS]))).mean(1)))
        t = D["test"][["uvh_id", "label_int"]].copy()
        t["p"] = (1 / (1 + np.exp(-D["test"][VIEWS]))).mean(1).values
        ps.append(t)
    preds["mean"], val_auc["mean"] = pd.concat(ps), float(np.mean(vs))

    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    T = preds["mean"].rename(columns={"p": "mean"}).merge(sp, on="uvh_id")
    for k in preds:
        if k != "mean":
            T = T.merge(preds[k][["uvh_id", "p"]].rename(columns={"p": k}), on="uvh_id")
    y, g = T["label_int"].values, clusters(T["uvh_id"], T["patient"])
    arms = ["mean", "lr", "lr_breed", "autoint", "autoint_breed"]
    res = {"model": a.model, "n_test": len(T), "val_auc": val_auc, "hp_search": hp_log,
           "attn_view_to_breed_share": float(np.mean(attn)) if attn else None, "test": {}, "contrasts": {}}
    for k in arms:
        p = T[k].values
        res["test"][k] = summarise(roc_auc_score(y, p), boot(lambda i: roc_auc_score(y[i], p[i]), len(y), g, n_boot=N_BOOT, y=y))
    for a1, a0 in [("autoint_breed", "mean"), ("autoint_breed", "autoint"), ("lr_breed", "lr"),
                   ("autoint", "mean"), ("lr", "mean")]:
        p1, p0 = T[a1].values, T[a0].values
        res["contrasts"][f"{a1} - {a0}"] = summarise(
            roc_auc_score(y, p1) - roc_auc_score(y, p0),
            boot(lambda i: roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]), len(y), g, n_boot=N_BOOT, y=y))
    os.makedirs("runs/pl/autoint", exist_ok=True)
    json.dump(res, open(f"runs/pl/autoint/autoint_{a.model}.json", "w"), indent=2, default=str)
    T.to_csv(f"runs/pl/autoint/autoint_{a.model}_test_preds.csv", index=False)
    print(f"\n== {a.model}  (n test {len(T)})")
    for k in arms:
        r = res["test"][k]
        print(f"  {k:14s} val {val_auc[k]:.4f}  test {r['estimate']:.4f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]")
    for k, r in res["contrasts"].items():
        print(f"  {k:26s} {r['estimate']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] p={r['p_boot']:.3f}")
    if attn:
        print(f"  attention share view->breed tokens (last layer, test): {np.mean(attn):.3f} (4 of 7 tokens are breed)")


if __name__ == "__main__":
    main()
