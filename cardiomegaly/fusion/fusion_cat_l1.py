"""Level 1: score-level categorical-metadata fusion benchmark on the tuned B0 (2026-11-27).

Inputs per study: 3 frozen per-view logits (honest OOF for train, full models for val/test) +
categorical metadata (meta_features.py) in 4 feature sets: breed, demo, hist, all.

Methods
  references : mean (paper model), lr_img (LR on 3 logits)
  linear     : lr_onehot, lr_interact (one-hot + mean-logit x one-hot), prior_shift (logit mean fixed slope 1 +
               learned per-category bias), stack (image LR score + metadata LR score -> LR)
  neural     : emb_mlp (entity embeddings + MLP), film (metadata FiLM on a hidden image code),
               gated_views (metadata -> softmax weights over the 3 views), moe (3 linear experts, metadata gate),
               tabtransformer, ft_transformer, autoint
  trees      : gbm (HistGradientBoosting with native categoricals)
Protocol: HP grid scored by mean val AUC over 5 folds (2 seeds); final = 5 seeds averaged at the chosen HP;
pooled test, dog-level paired bootstrap vs mean and vs lr_img, Holm over the vs-mean family.
Usage: python -m cardiomegaly.fusion.fusion_cat_l1 [--jobs 12]
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import cardiomegaly.data.meta_features as mf
from cardiomegaly.analysis.analyse_subgroups import holm
from cardiomegaly.evaluation.dog_level_stats import boot, clusters, summarise
from cardiomegaly.fusion.ensemble import VIEWS
from cardiomegaly.fusion.fusion_autoint import AutoInt, load_fold

OUT = "runs/pl/catfusion"
MODEL = "b0_strong_ema"
FSETS = ["breed", "demo", "hist", "all"]
NN_GRID = [dict(d=d, drop=p, wd=w) for d, p, w in itertools.product([8, 16], [0.1, 0.3], [1e-4, 1e-2])]
CS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
GBM_GRID = [dict(max_depth=d, learning_rate=lr, max_iter=it, min_samples_leaf=40, l2_regularization=1.0)
            for d in (2, 3) for lr in (0.03, 0.1) for it in (100, 300)]
EPOCHS, PATIENCE, LR = 400, 40, 3e-3
HP_SEEDS, FINAL_SEEDS = 2, 5
N_BOOT = 2000


# ----------------------------------------------------------------------------- neural fusion models
class Embs(nn.Module):
    def __init__(self, cards, d):
        super().__init__()
        self.e = nn.ModuleList(nn.Embedding(c, d) for c in cards)

    def forward(self, xc):  # -> B x F x d
        return torch.stack([e(xc[:, i]) for i, e in enumerate(self.e)], 1)


class PriorShift(nn.Module):
    def __init__(self, cards, d, drop):
        super().__init__()
        self.b = Embs(cards, 1)
        for e in self.b.e:
            nn.init.zeros_(e.weight)
        self.c = nn.Parameter(torch.zeros(1))
        self.drop = nn.Dropout(drop)

    def forward(self, z, xc):
        return z.mean(1) + self.drop(self.b(xc)).sum((1, 2)) + self.c


class EmbMLP(nn.Module):
    def __init__(self, cards, d, drop):
        super().__init__()
        self.emb = Embs(cards, d)
        self.mlp = nn.Sequential(nn.Linear(3 + d * len(cards), 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        self.skip = nn.Linear(3, 1)
        nn.init.constant_(self.skip.weight, 1 / 3)

    def forward(self, z, xc):
        return (self.mlp(torch.cat([z, self.emb(xc).flatten(1)], 1)) + self.skip(z)).squeeze(1)


class FiLM(nn.Module):
    def __init__(self, cards, d, drop, h=16):
        super().__init__()
        self.emb = Embs(cards, d)
        self.enc = nn.Linear(3, h)
        self.film = nn.Sequential(nn.Linear(d * len(cards), 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 2 * h))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.out = nn.Linear(h, 1)
        self.skip = nn.Linear(3, 1)
        nn.init.constant_(self.skip.weight, 1 / 3)
        nn.init.zeros_(self.out.weight)

    def forward(self, z, xc):
        g, b = self.film(self.emb(xc).flatten(1)).chunk(2, 1)
        h = torch.relu((1 + g) * self.enc(z) + b)
        return (self.out(h) + self.skip(z)).squeeze(1)


class GatedViews(nn.Module):
    def __init__(self, cards, d, drop):
        super().__init__()
        self.emb = Embs(cards, d)
        self.g = nn.Sequential(nn.Linear(d * len(cards), 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 4))
        nn.init.zeros_(self.g[-1].weight)
        nn.init.zeros_(self.g[-1].bias)
        self.scale = nn.Parameter(torch.ones(1))
        self.last_w = None

    def forward(self, z, xc):
        o = self.g(self.emb(xc).flatten(1))
        w = torch.softmax(o[:, :3], 1)
        self.last_w = w.detach()
        return self.scale * (w * z).sum(1) + o[:, 3]


class MoE(nn.Module):
    def __init__(self, cards, d, drop, k=3):
        super().__init__()
        self.emb = Embs(cards, d)
        self.experts = nn.Linear(3, k)
        nn.init.constant_(self.experts.weight, 1 / 3)
        with torch.no_grad():
            self.experts.weight.add_(torch.randn_like(self.experts.weight) * 0.05)
        self.g = nn.Sequential(nn.Linear(d * len(cards), 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, k))

    def forward(self, z, xc):
        gate = torch.softmax(self.g(self.emb(xc).flatten(1)), 1)
        return (gate * self.experts(z)).sum(1)


class TabTransformer(nn.Module):
    def __init__(self, cards, d, drop, layers=1, heads=2):
        super().__init__()
        self.emb = Embs(cards, d)
        self.col = nn.Parameter(torch.zeros(len(cards), d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.ln = nn.LayerNorm(3)
        self.mlp = nn.Sequential(nn.Linear(3 + d * len(cards), 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        self.skip = nn.Linear(3, 1)
        nn.init.constant_(self.skip.weight, 1 / 3)

    def forward(self, z, xc):
        t = self.tf(self.emb(xc) + self.col).flatten(1)
        return (self.mlp(torch.cat([self.ln(z), t], 1)) + self.skip(z)).squeeze(1)


class FTTransformer(nn.Module):
    def __init__(self, cards, d, drop, layers=1, heads=2):
        super().__init__()
        self.emb = Embs(cards, d)
        self.nw = nn.Parameter(torch.randn(3, d) * 0.1)
        self.nb = nn.Parameter(torch.zeros(3, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.out[-1].weight)
        self.skip = nn.Linear(3, 1)
        nn.init.constant_(self.skip.weight, 1 / 3)

    def forward(self, z, xc):
        tok = torch.cat([self.cls.expand(len(z), -1, -1), z.unsqueeze(-1) * self.nw + self.nb, self.emb(xc)], 1)
        return (self.out(self.tf(tok)[:, 0]) + self.skip(z)).squeeze(1)


class AutoIntW(nn.Module):
    def __init__(self, cards, d, drop):
        super().__init__()
        self.m = AutoInt(3, cards, d, 1, drop)

    def forward(self, z, xc):
        return self.m(z, xc)


NN = {"prior_shift": PriorShift, "emb_mlp": EmbMLP, "film": FiLM, "gated_views": GatedViews, "moe": MoE,
      "tabtransformer": TabTransformer, "ft_transformer": FTTransformer, "autoint": AutoIntW}
LIN = ["lr_onehot", "lr_interact", "stack"]
METHODS = list(NN) + LIN + ["gbm"]


# ----------------------------------------------------------------------------- data
def prepare(meta):
    """Per fold: z (3 logits), y, codes and one-hot per feature set, ids."""
    data = {}
    for f in range(5):
        D, _ = load_fold(MODEL, f, meta)
        enc = mf.Encoder().fit(D["train"])
        fd = {"enc_cards": {fs: enc.cards(mf.GROUPS[fs]) for fs in FSETS}}
        for s in ["train", "val", "test"]:
            d = D[s]
            fd[s] = {"z": d[VIEWS].values.astype(np.float32), "y": d["label_int"].values,
                     "id": d["uvh_id"].values,
                     "codes": {fs: enc.transform(d, mf.GROUPS[fs]) for fs in FSETS},
                     "oh": {fs: enc.onehot(d, mf.GROUPS[fs]) for fs in FSETS}}
        data[f] = fd
    return data


# ----------------------------------------------------------------------------- fitting
def fit_nn(fd, method, fs, hp, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = NN[method](fd["enc_cards"][fs], hp["d"], hp["drop"])
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=hp["wd"])
    T = lambda s: (torch.tensor(fd[s]["z"]), torch.tensor(fd[s]["codes"][fs], dtype=torch.long))
    (z, xc), (vz, vc) = T("train"), T("val")
    y = torch.tensor(fd["train"]["y"], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=(len(y) - y.sum()) / y.sum())
    best, state, since = -1, None, 0
    for _ in range(EPOCHS):
        m.train()
        opt.zero_grad()
        crit(m(z, xc), y).backward()
        opt.step()
        m.eval()
        with torch.no_grad():
            auc = roc_auc_score(fd["val"]["y"], m(vz, vc).numpy())
        if auc > best + 1e-5:
            best, since, state = auc, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE:
                break
    m.load_state_dict(state)
    m.eval()
    with torch.no_grad():
        pv = m(vz, vc).numpy()
        tz, tc = T("test")
        pt = m(tz, tc).numpy()
        gw = m.last_w.numpy().mean(0).tolist() if method == "gated_views" else None
    return pv, pt, gw


def fit_sklearn(fd, method, fs, hp):
    tr, va, te = fd["train"], fd["val"], fd["test"]
    if method == "lr_onehot":
        Xf = lambda s: np.column_stack([s["z"], s["oh"][fs]])
    elif method == "lr_interact":
        Xf = lambda s: np.column_stack([s["z"], s["oh"][fs], s["z"].mean(1, keepdims=True) * s["oh"][fs]])
    if method in ("lr_onehot", "lr_interact"):
        mu, sd = Xf(tr).mean(0), Xf(tr).std(0) + 1e-8
        lr = LogisticRegression(C=hp["C"], max_iter=5000).fit((Xf(tr) - mu) / sd, tr["y"])
        return [lr.decision_function((Xf(s) - mu) / sd) for s in (va, te)]
    if method == "stack":
        img = LogisticRegression(C=1.0, max_iter=5000).fit(tr["z"], tr["y"])
        clin = LogisticRegression(C=hp["C"], max_iter=5000)
        inner = StratifiedKFold(5, shuffle=True, random_state=0)
        c_tr = cross_val_predict(clin, tr["oh"][fs], tr["y"], cv=inner, method="decision_function")
        clin.fit(tr["oh"][fs], tr["y"])
        S = lambda s, c: np.column_stack([img.decision_function(s["z"]), c])
        top = LogisticRegression(C=1.0, max_iter=5000).fit(S(tr, c_tr), tr["y"])
        return [top.decision_function(S(s, clin.decision_function(s["oh"][fs]))) for s in (va, te)]
    if method == "gbm":
        Xf = lambda s: np.column_stack([s["z"], s["codes"][fs]])
        cat = [False] * 3 + [True] * s_codes_width(fd, fs)
        g = HistGradientBoostingClassifier(random_state=0, categorical_features=cat, **hp).fit(Xf(tr), tr["y"])
        return [g.predict_proba(Xf(s))[:, 1] for s in (va, te)]
    raise ValueError(method)


def s_codes_width(fd, fs):
    return fd["train"]["codes"][fs].shape[1]


def grid(method):
    if method in NN:
        return NN_GRID
    if method == "gbm":
        return GBM_GRID
    return [dict(C=c) for c in CS]


def run_cell(data, method, fs, hp, seeds):
    """All 5 folds at one HP; returns mean val AUC, per-seed-averaged val/test predictions."""
    torch.set_num_threads(1)
    vals, outs, gws = [], {}, []
    for f, fd in data.items():
        if method in NN:
            res = [fit_nn(fd, method, fs, hp, s) for s in seeds]
            pv = np.mean([r[0] for r in res], 0)
            pt = np.mean([r[1] for r in res], 0)
            gws += [r[2] for r in res if r[2] is not None]
            seed_test = [r[1] for r in res]
        else:
            pv, pt = fit_sklearn(fd, method, fs, hp)
            seed_test = [pt]
        vals.append(roc_auc_score(fd["val"]["y"], pv))
        outs[f] = (pt, seed_test)
    return {"method": method, "fs": fs, "hp": hp, "val": float(np.mean(vals)), "outs": outs,
            "gate_w": np.mean(gws, 0).tolist() if gws else None}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    meta = mf.study_meta()
    data = prepare(meta)
    print(f"data ready ({time.time() - t0:.0f}s)", flush=True)

    tasks = [(m, fs, hp) for m in METHODS for fs in FSETS for hp in grid(m)]
    print(f"HP search: {len(tasks)} cells", flush=True)
    hp_res = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run_cell)(data, m, fs, hp, range(HP_SEEDS)) for m, fs, hp in tasks)
    best = {}
    hp_log = []
    for r in hp_res:
        k = (r["method"], r["fs"])
        hp_log.append({"method": r["method"], "fs": r["fs"], "hp": r["hp"], "val": r["val"]})
        if k not in best or r["val"] > best[k]["val"]:
            best[k] = r
    print(f"HP search done ({time.time() - t0:.0f}s); final fits", flush=True)
    finals = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run_cell)(data, m, fs, best[(m, fs)]["hp"], range(100, 100 + FINAL_SEEDS))
        for m, fs in best if m in NN) + [best[k] for k in best if k[0] not in NN]

    # assemble pooled test predictions
    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    base = pd.concat([pd.DataFrame({"uvh_id": data[f]["test"]["id"], "label_int": data[f]["test"]["y"],
                                    "mean": (1 / (1 + np.exp(-data[f]["test"]["z"]))).mean(1),
                                    "fold": f}) for f in data])
    val_ref = {"mean": float(np.mean([roc_auc_score(data[f]["val"]["y"],
                                                    (1 / (1 + np.exp(-data[f]["val"]["z"]))).mean(1)) for f in data]))}
    lr_v, lr_t = [], []
    for f in data:
        lr = LogisticRegression(C=1.0, max_iter=5000).fit(data[f]["train"]["z"], data[f]["train"]["y"])
        lr_v.append(roc_auc_score(data[f]["val"]["y"], lr.decision_function(data[f]["val"]["z"])))
        lr_t.append(lr.decision_function(data[f]["test"]["z"]))
    base["lr_img"] = np.concatenate(lr_t)
    val_ref["lr_img"] = float(np.mean(lr_v))
    seed_auc, gate_w, chosen = {}, {}, {}
    for r in finals:
        name = f"{r['method']}|{r['fs']}"
        base[name] = np.concatenate([r["outs"][f][0] for f in data])
        n_seeds = len(r["outs"][0][1])
        y_all = np.concatenate([data[f]["test"]["y"] for f in data])
        seed_auc[name] = [float(roc_auc_score(y_all, np.concatenate([r["outs"][f][1][s] for f in data])))
                          for s in range(n_seeds)]
        val_ref[name] = r["val"]
        chosen[name] = r["hp"]
        if r["gate_w"] is not None:
            gate_w[name] = r["gate_w"]
    T = base.merge(sp, on="uvh_id")
    y, g = T["label_int"].values, clusters(T["uvh_id"], T["patient"])
    arms = ["mean", "lr_img"] + [f"{m}|{fs}" for m in METHODS for fs in FSETS]
    res = {"model": MODEL, "n_test": len(T), "n_pos": int(y.sum()), "val_auc": val_ref, "chosen_hp": chosen,
           "seed_test_auc": seed_auc, "gated_view_weights_DV_LL_RL": gate_w, "test": {}, "vs_mean": {},
           "vs_lr_img": {}, "hp_log": hp_log}
    for k in arms:
        p = T[k].values
        r = summarise(roc_auc_score(y, p), boot(lambda i: roc_auc_score(y[i], p[i]), len(y), g, n_boot=N_BOOT, y=y))
        r["ap"] = float(average_precision_score(y, p))
        res["test"][k] = r
    for ref, key in [("mean", "vs_mean"), ("lr_img", "vs_lr_img")]:
        for k in arms:
            if k in ("mean", ref):
                continue
            p1, p0 = T[k].values, T[ref].values
            res[key][k] = summarise(roc_auc_score(y, p1) - roc_auc_score(y, p0),
                                    boot(lambda i: roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]),
                                         len(y), g, n_boot=N_BOOT, y=y))
    ks = [k for k in res["vs_mean"]]
    for k, ph in zip(ks, holm([res["vs_mean"][k]["p_boot"] for k in ks])):
        res["vs_mean"][k]["p_holm"] = float(ph)
    # val-selected overall winner (no test peeking)
    cand = [k for k in arms if k not in ("mean", "lr_img")]
    res["val_selected"] = max(cand, key=lambda k: val_ref[k])
    json.dump(res, open(f"{OUT}/catfusion_l1.json", "w"), indent=1, default=str)
    T.to_csv(f"{OUT}/catfusion_l1_test_preds.csv", index=False)

    print(f"\n== Level 1 ({MODEL}) n={len(T)} pos={int(y.sum())}  ({time.time() - t0:.0f}s)")
    print(f"{'arm':28s} {'val':>6s} {'test':>6s}  {'d_mean':>7s} {'p':>6s} {'p_holm':>6s}  seed_sd")
    for k in arms:
        r = res["test"][k]
        d = res["vs_mean"].get(k)
        sd = np.std(seed_auc[k]) if k in seed_auc and len(seed_auc[k]) > 1 else float("nan")
        print(f"{k:28s} {val_ref[k]:.4f} {r['estimate']:.4f}  "
              + (f"{d['estimate']:+.4f} {d['p_boot']:.3f} {d['p_holm']:.3f}" if d else " " * 21)
              + f"  {sd:.4f}")
    print("val-selected:", res["val_selected"], res["test"][res["val_selected"]]["estimate"])
    print("gated view weights:", json.dumps(gate_w))


if __name__ == "__main__":
    main()
