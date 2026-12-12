"""Trained gate over FROZEN single-view B0 models (idea 3, 2026-11-06).

The three per-view EfficientNet-B0 models of a fold (runs/pl/fold{f}/model_{view}.pt)
are frozen. For every study each model provides a pooled 1280-d embedding x_v and
its own logit l_v. A small fusion head is trained on top; the backbones never move,
so the ensemble's view diversity (why the mean of views wins) is kept.

Heads (--head):
  gate  logit-level gate: g = softmax_v(W [LN x_1, LN x_2, LN x_3]) (B, V) and
        fused = sum_v g_v * l_v + b. W is zero-initialised, so training STARTS at
        the mean of the view logits and can only move away if that helps.
        g is a per-study view weight that can be compared with the attention shares.
  gmu   Gated Multimodal Unit (Arevalo et al. 2017), V-way: h_v = tanh(A_v LN x_v)
        (d=128), z = softmax over views of (B [LN x_1..x_V]) per hidden unit,
        h = sum_v z_v * h_v -> linear. Fuses hidden features instead of logits.
        Reported view weight = z averaged over hidden units.

Fit set (--fit):
  train  fit on the train split (embeddings from K=5 augmented passes, one drawn per
         study per epoch), early stopping on val AUC (same protocol as the joint
         models). Caveat: the frozen models were trained on these studies, so their
         train logits are over-confident.
  val    fit on the val split (studies the per-view models did not train on; val was
         only used for their early stopping), epochs chosen by dog-grouped 5-fold CV
         inside val, then refit on all of val. Same data use as stack_lr.

Embeddings are cached in runs/pl/gmu/fold{f}/feats.npz. Outputs in runs/pl/gmu/fold{f}/:
{val,test}_preds_joint_gmu-{head}-{fit}_DV-LeftLat-RightLat.csv (prob + gate_{view}),
metrics json. Test is read once per run, with the Youden threshold from val.

Usage: python -m cardiomegaly.training.train_gmu --fold 0 --device cuda:0   (runs all 4 head x fit combos)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from cardiomegaly.training.train import build_model, build_transforms, grade_breakdown, summarize, youden_threshold
from cardiomegaly.training.train_joint import MultiViewDataset, study_table
from cardiomegaly import provenance  # run provenance stored in metrics JSON

VIEWS = ["DV", "LeftLat", "RightLat"]
TAGV = "-".join(VIEWS)
K_AUG = 5


@torch.no_grad()
def embed(models, loader, device):
    xs, ls = [], []
    for x, _ in loader:
        x = x.to(device)
        fx, fl = [], []
        for i, m in enumerate(models):
            f = m.avgpool(m.features(x[:, i])).flatten(1)  # fp32, as the stored preds
            l = m.classifier(f).squeeze(1)
            fx.append(f.float().cpu())
            fl.append(l.float().cpu())
        xs.append(torch.stack(fx, 1))
        ls.append(torch.stack(fl, 1))
    return torch.cat(xs).numpy().astype(np.float16), torch.cat(ls).numpy()


def get_features(fold, dfs, device, num_workers):
    path = f"runs/pl/gmu/fold{fold}/feats.npz"
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    models = []
    for v in VIEWS:
        m = build_model("effnet_b0")
        ck = torch.load(f"runs/pl/fold{fold}/model_{v}.pt", map_location="cpu", weights_only=False)
        assert ck["args"]["fold"] == fold and ck["view"] == v
        m.load_state_dict(ck["model_state"])
        models.append(m.eval().to(device))
    train_tf, eval_tf = build_transforms(224)
    out = {}
    for split, d in dfs.items():
        t0 = time.time()
        passes = [(eval_tf, "")] + ([(train_tf, f"_aug{k}") for k in range(K_AUG)]
                                    if split == "train" else [])
        for tf, suf in passes:
            dl = DataLoader(MultiViewDataset(d, VIEWS, tf), batch_size=48, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
            out[f"x_{split}{suf}"], out[f"l_{split}{suf}"] = embed(models, dl, device)
        print(f"fold {fold}: embedded {split} ({len(d)} studies, {len(passes)} pass) "
              f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **out)
    return out


class GateHead(nn.Module):
    def __init__(self, f, v, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(f)
        self.drop = nn.Dropout(dropout)
        self.w = nn.Linear(f * v, v)
        nn.init.zeros_(self.w.weight)
        nn.init.zeros_(self.w.bias)
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x, l):  # x (B, V, F), l (B, V)
        g = torch.softmax(self.w(self.drop(self.norm(x)).flatten(1)), dim=1)
        return (g * l).sum(1) + self.b, g


class GMUHead(nn.Module):
    def __init__(self, f, v, d=128, dropout=0.3):
        super().__init__()
        self.v, self.d = v, d
        self.norm = nn.LayerNorm(f)
        self.drop = nn.Dropout(dropout)
        self.h = nn.ModuleList(nn.Linear(f, d) for _ in range(v))
        self.z = nn.Linear(f * v, v * d)
        self.out = nn.Linear(d, 1)

    def forward(self, x, l):
        x = self.drop(self.norm(x))
        h = torch.stack([torch.tanh(lin(x[:, i])) for i, lin in enumerate(self.h)], 1)
        z = torch.softmax(self.z(x.flatten(1)).view(-1, self.v, self.d), dim=1)  # (B,V,d)
        return self.out((z * h).sum(1)).squeeze(1), z.mean(2)


def make_head(head, f, v):
    return GateHead(f, v) if head == "gate" else GMUHead(f, v)


def predict(model, x, l, device):
    model.eval()
    with torch.no_grad():
        z, g = model(torch.as_tensor(x, dtype=torch.float32, device=device),
                     torch.as_tensor(l, dtype=torch.float32, device=device))
    return torch.sigmoid(z).cpu().numpy(), g.cpu().numpy()


def fit(head, xs, ls, y, device, epochs, eval_set=None, lr=1e-3, wd=1e-2, bs=64,
        patience=25, seed=42):
    """xs/ls: list of K augmented (N, V, F)/(N, V) arrays (one drawn per study per
    epoch). eval_set = (x, l, y) -> early stopping on its AUC; else fixed epochs.
    Returns (model, best_epoch, best_auc, per-epoch eval AUCs)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, v, f = xs[0].shape
    model = make_head(head, f, v).to(device)
    n_pos = y.sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(n - n_pos) / max(n_pos, 1)],
                                                        device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    X = [torch.as_tensor(a, dtype=torch.float32) for a in xs]
    L = [torch.as_tensor(a, dtype=torch.float32) for a in ls]
    Y = torch.as_tensor(y, dtype=torch.float32)
    best, best_ep, best_state, since, curve = -1.0, 0, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        k = rng.integers(0, len(X), n)
        idx = torch.as_tensor(rng.permutation(n))
        for s in range(0, n, bs):
            i = idx[s:s + bs]
            ki = torch.as_tensor(k[i.numpy()])
            xb = torch.stack([X[kk][ii] for kk, ii in zip(ki.tolist(), i.tolist())]).to(device)
            lb = torch.stack([L[kk][ii] for kk, ii in zip(ki.tolist(), i.tolist())]).to(device)
            z, _ = model(xb, lb)
            loss = crit(z, Y[i].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if eval_set is not None:
            p, _ = predict(model, eval_set[0], eval_set[1], device)
            auc = roc_auc_score(eval_set[2], p)
            curve.append(auc)
            if auc > best:
                best, best_ep, since = auc, ep, 0
                best_state = {a: b.detach().clone() for a, b in model.state_dict().items()}
            else:
                since += 1
                if since >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep, best, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--max-epochs", type=int, default=200)
    args = ap.parse_args()
    provenance.capture(args)
    fold, device = args.fold, args.device
    outdir = f"runs/pl/gmu/fold{fold}"
    os.makedirs(outdir, exist_ok=True)

    df = study_table("labels_per_image.csv", "splits.csv", VIEWS)
    df = df.merge(pd.read_csv("splits.csv")[["uvh_id", "patient"]], on="uvh_id")
    val_fold = (fold + 1) % df["cv_fold"].nunique()
    dfs = {"test": df[df["cv_fold"] == fold].reset_index(drop=True),
           "val": df[df["cv_fold"] == val_fold].reset_index(drop=True),
           "train": df[~df["cv_fold"].isin([fold, val_fold])].reset_index(drop=True)}
    F = get_features(fold, dfs, device, args.num_workers)
    y = {s: d["label_int"].values for s, d in dfs.items()}

    # sanity: frozen embeddings reproduce the stored per-view predictions
    for v_i, v in enumerate(VIEWS):
        ref = pd.read_csv(f"runs/pl/fold{fold}/test_preds_{v}.csv")[["uvh_id", "label_int", "prob"]]
        mine = pd.DataFrame({"uvh_id": dfs["test"]["uvh_id"],
                             "p": 1 / (1 + np.exp(-F["l_test"][:, v_i]))}).merge(ref, on="uvh_id")
        err = float(np.abs(mine["p"] - mine["prob"]).mean())
        dauc = abs(roc_auc_score(y["test"], F["l_test"][:, v_i])
                   - roc_auc_score(mine["label_int"] if "label_int" in mine else y["test"], mine["prob"]))
        print(f"fold {fold}: {v} frozen vs stored preds: mean |dp| {err:.4f}, "
              f"max {np.abs(mine['p'] - mine['prob']).max():.4f}, |dAUC| {dauc:.4f}", flush=True)
        assert err < 0.01 and dauc < 0.005, (v, err, dauc)
    base_val = roc_auc_score(y["val"], F["l_val"].mean(1))
    base_test = roc_auc_score(y["test"], F["l_test"].mean(1))
    print(f"fold {fold}: logit-mean of views  val {base_val:.4f}  test {base_test:.4f}", flush=True)

    for head in ("gate", "gmu"):
        for fit_on in ("train", "val"):
            tag = f"joint_gmu-{head}-{fit_on}_{TAGV}"
            if fit_on == "train":
                xs = [F["x_train"]] + [F[f"x_train_aug{k}"] for k in range(K_AUG)]
                ls = [F["l_train"]] + [F[f"l_train_aug{k}"] for k in range(K_AUG)]
                model, best_ep, sel_auc, _ = fit(
                    head, xs, ls, y["train"], device, args.max_epochs,
                    eval_set=(F["x_val"], F["l_val"], y["val"]))
            else:  # dog-grouped inner CV on val picks the epoch count
                cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
                curves = []
                for tr, te in cv.split(F["x_val"], y["val"], dfs["val"]["patient"]):
                    _, _, _, c = fit(head, [F["x_val"][tr]], [F["l_val"][tr]], y["val"][tr],
                                     device, args.max_epochs,
                                     eval_set=(F["x_val"][te], F["l_val"][te], y["val"][te]),
                                     patience=10 ** 9)
                    curves.append(c)
                mean_curve = np.mean(curves, 0)
                best_ep = int(np.argmax(mean_curve)) + 1
                sel_auc = float(mean_curve[best_ep - 1])  # inner-CV AUC, not comparable 1:1
                model, _, _, _ = fit(head, [F["x_val"]], [F["l_val"]], y["val"], device, best_ep)
            vp, vg = predict(model, F["x_val"], F["l_val"], device)
            thr = youden_threshold(vp, y["val"])
            tp, tg = predict(model, F["x_test"], F["l_test"], device)
            test = summarize(tp, y["test"], thr)
            test["by_grade"] = grade_breakdown(tp, y["test"], dfs["test"]["grade"].values, thr)
            print(f"[{tag}] fold {fold}  epochs {best_ep}  sel_auc {sel_auc:.4f}  "
                  f"val {roc_auc_score(y['val'], vp):.4f}  TEST auc={test['auc']:.4f}  "
                  f"gate " + "/".join(f"{w:.2f}" for w in tg.mean(0)), flush=True)
            for split, p, g in [("val", vp, vg), ("test", tp, tg)]:
                out = dfs[split][["uvh_id", "grade", "label_int"]].copy()
                out["prob"] = p
                for i, v in enumerate(VIEWS):
                    out[f"gate_{v}"] = g[:, i]
                out.to_csv(f"{outdir}/{split}_preds_{tag}.csv", index=False)
            json.dump({"provenance": provenance.INFO, "fold": fold, "head": head, "fit": fit_on, "best_epoch": best_ep,
                       "val_auc_at_selection": sel_auc,
                       "selection": "val AUC (early stop)" if fit_on == "train"
                                    else "dog-grouped 5-fold CV inside val",
                       "val_auc_in_sample" if fit_on == "val" else "val_auc":
                           float(roc_auc_score(y["val"], vp)),
                       "threshold_youden_val": thr, "test": test,
                       "test_gate_mean": dict(zip(VIEWS, tg.mean(0).tolist())),
                       "baseline_logit_mean": {"val": base_val, "test": base_test}},
                      open(f"{outdir}/metrics_{tag}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
