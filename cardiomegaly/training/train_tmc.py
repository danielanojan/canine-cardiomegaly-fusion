"""Trusted Multi-View Classification (Han et al., ICLR 2021 / TPAMI 2022) on B0.

Each view's network outputs non-negative EVIDENCE e = softplus(logits) for the 2
classes -> Dirichlet alpha = e + 1, S = sum(alpha):
    belief b_k = e_k / S,  uncertainty u = K / S  (K = 2),  prob p_k = alpha_k / S.
Views are fused with the reduced Dempster-Shafer rule: for opinions 1 and 2,
    C   = sum_{i != j} b1_i b2_j                  (conflict)
    b_k = (b1_k b2_k + b1_k u2 + b2_k u1) / (1 - C)
    u   = u1 u2 / (1 - C)
applied sequentially over the views. A view with high uncertainty contributes little,
so the per-study view weighting comes from each view's own evidence -- the
reliability-aware fusion that learned attention failed to provide.

Loss per opinion (TMC): class-weighted expected CE under the Dirichlet,
sum_k y_k (digamma(S) - digamma(alpha_k)), + lambda_t * KL(Dir(alpha~) || Dir(1)) on
the non-target evidence, lambda_t = min(1, epoch / --kl-anneal).

Modes:
  --views DV            one view, one network (run once per view; the three separately
                        trained models are DS-combined offline by analyse_tmc.py --
                        "TMC-separate", keeps the view diversity of the mean ensemble)
  --views DV LeftLat RightLat
                        original TMC: 3 view-specific B0 branches trained jointly,
                        loss = sum of the 3 view losses + loss of the DS-fused opinion;
                        model selection on the fused val AUC.
Protocol as train.py / train_joint.py: ImageNet init, frozen-backbone warmup, cosine
LR, early stopping on val AUC, Youden threshold on val, test read once. Studies with
all 3 views (2,148), so separate and joint runs see identical studies.

Outputs (outdir, default runs/pl/tmc/fold{f}): {val,test}_preds_{tag}.csv with prob,
u (fused), and per view prob_{v}, u_{v}, e0_{v}, e1_{v}; metrics_{tag}.json; model.
tag = tmc_{view} or tmc_joint_DV-LeftLat-RightLat.
"""
from cardiomegaly import provenance  # run provenance stored in metrics JSON
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.utils.data import DataLoader

from cardiomegaly.training.train import build_model, build_transforms, grade_breakdown, summarize, youden_threshold
from cardiomegaly.training.train_joint import MultiViewDataset, study_table

ALL_VIEWS = ["DV", "LeftLat", "RightLat"]
K = 2


def ds_combine(alphas):
    """alphas: list of (..., K) Dirichlet params -> fused alpha (..., K). Works on
    torch tensors; reduced Dempster-Shafer combination of subjective opinions."""
    def opinion(a):
        s = a.sum(-1, keepdim=True)
        return (a - 1) / s, K / s
    b, u = opinion(alphas[0])
    for a in alphas[1:]:
        b2, u2 = opinion(a)
        bb = b.unsqueeze(-1) * b2.unsqueeze(-2)              # (..., K, K)
        conflict = bb.sum((-1, -2)) - torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
        scale = 1 / (1 - conflict).unsqueeze(-1)
        b = scale * (b * b2 + b * u2 + b2 * u)
        u = scale * (u * u2)
    s = K / u
    return b * s + 1


def kl_to_uniform(alpha):
    s = alpha.sum(-1)
    return (torch.lgamma(s) - torch.lgamma(alpha).sum(-1) - torch.lgamma(torch.tensor(float(K)))
            + ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(s).unsqueeze(-1))).sum(-1))


def edl_loss(alpha, y, w, lam):
    """alpha (B, K) fp32, y (B,) long, w (B,) sample weights."""
    onehot = Fn.one_hot(y, K).float()
    s = alpha.sum(-1, keepdim=True)
    ce = (onehot * (torch.digamma(s) - torch.digamma(alpha))).sum(-1)
    alpha_t = (alpha - 1) * (1 - onehot) + 1
    return ((ce + lam * kl_to_uniform(alpha_t)) * w).sum() / w.sum()


class TMCNet(nn.Module):
    def __init__(self, n_views):
        super().__init__()
        self.nets = nn.ModuleList()
        for _ in range(n_views):
            m = build_model("effnet_b0")
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, K)
            self.nets.append(m)

    def backbone_parameters(self):
        for m in self.nets:
            yield from m.features.parameters()

    def head_parameters(self):
        for m in self.nets:
            yield from m.classifier.parameters()

    def forward(self, x):  # (B, V, 3, H, W) -> per-view alpha (B, V, K) fp32
        return torch.stack([Fn.softplus(m(x[:, i]).float()) + 1
                            for i, m in enumerate(self.nets)], 1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.amp.autocast("cuda"):
            a = model(x.to(device))
        out.append(a.float().cpu())
    a = torch.cat(out)                          # (N, V, K)
    fused = ds_combine(list(a.unbind(1))) if a.shape[1] > 1 else a[:, 0]
    return a.numpy(), fused.numpy()


def prob_u(alpha):
    s = alpha.sum(-1)
    return alpha[..., 1] / s, K / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", required=True, choices=ALL_VIEWS)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--kl-anneal", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=None, help="default 32 (1 view) / 16")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    provenance.capture(args)
    views, V = args.views, len(args.views)
    bs = args.batch_size or (32 if V == 1 else 16)
    outdir = args.outdir or f"runs/pl/tmc/fold{args.fold}"
    os.makedirs(outdir, exist_ok=True)
    tag = f"tmc_{views[0]}" if V == 1 else "tmc_joint_" + "-".join(views)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    df = study_table("labels_per_image.csv", "splits.csv", ALL_VIEWS)
    val_fold = (args.fold + 1) % df["cv_fold"].nunique()
    dfs = {"test": df[df["cv_fold"] == args.fold].reset_index(drop=True),
           "val": df[df["cv_fold"] == val_fold].reset_index(drop=True),
           "train": df[~df["cv_fold"].isin([args.fold, val_fold])].reset_index(drop=True)}
    train_tf, eval_tf = build_transforms(224)
    loaders = {s: DataLoader(MultiViewDataset(d, views, train_tf if s == "train" else eval_tf),
                             batch_size=bs, shuffle=s == "train",
                             num_workers=args.num_workers, pin_memory=True)
               for s, d in dfs.items()}
    y = {s: d["label_int"].values for s, d in dfs.items()}
    print(f"[{tag}] fold={args.fold} train={len(dfs['train'])} val={len(dfs['val'])} "
          f"test={len(dfs['test'])}", flush=True)

    model = TMCNet(V).to(device)
    n_pos = int(y["train"].sum())
    pos_w = (len(y["train"]) - n_pos) / max(n_pos, 1)

    for p in model.backbone_parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(model.head_parameters(), lr=args.head_lr,
                                  weight_decay=args.weight_decay)
    scheduler = None
    scaler = torch.amp.GradScaler("cuda")
    best_auc, best_epoch, since, best_state, history = -1.0, 0, 0, None, []
    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1:
            for p in model.backbone_parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": list(model.backbone_parameters()), "lr": args.lr},
                {"params": list(model.head_parameters()), "lr": args.lr * 5},
            ], weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - args.warmup_epochs)
        lam = min(1.0, epoch / args.kl_anneal)
        model.train()
        t0, running = time.time(), 0.0
        for x, yy in loaders["train"]:
            x, yy = x.to(device, non_blocking=True), yy.long().to(device, non_blocking=True)
            w = torch.where(yy == 1, pos_w, 1.0).float()
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                a = model(x)
            loss = sum(edl_loss(a[:, i], yy, w, lam) for i in range(V))
            if V > 1:
                loss = loss + edl_loss(ds_combine(list(a.unbind(1))), yy, w, lam)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
        if scheduler is not None:
            scheduler.step()
        va, vf = predict(model, loaders["val"], device)
        vp, vu = prob_u(vf)
        val = summarize(vp, y["val"], 0.5)
        view_aucs = {v: summarize(prob_u(va[:, i])[0], y["val"], 0.5)["auc"]
                     for i, v in enumerate(views)}
        phase = "warmup" if epoch <= args.warmup_epochs else "finetune"
        print(f"[{tag}] epoch {epoch:02d}/{args.epochs} ({phase})  "
              f"train_loss={running / len(y['train']):.4f}  val_auc={val['auc']:.4f}  "
              f"mean_u={vu.mean():.3f}  views=" + "/".join(f"{x:.3f}" for x in view_aucs.values())
              + f"  ({time.time() - t0:.0f}s)", flush=True)
        history.append({"epoch": epoch, "phase": phase, "train_loss": running / len(y["train"]),
                        "val_mean_u": float(vu.mean()), "val_view_aucs": view_aucs, **val})
        if val["auc"] > best_auc:
            best_auc, best_epoch, since = val["auc"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= args.patience:
                print(f"[{tag}] early stop at epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    res = {}
    for split in ("val", "test"):
        a, f = predict(model, loaders[split], device)
        p, u = prob_u(f)
        out = dfs[split][["uvh_id", "grade", "label_int"]].copy()
        out["prob"], out["u"] = p, u
        for i, v in enumerate(views):
            pv, uv = prob_u(a[:, i])
            out[f"prob_{v}"], out[f"u_{v}"] = pv, uv
            out[f"e0_{v}"], out[f"e1_{v}"] = a[:, i, 0] - 1, a[:, i, 1] - 1
        out.to_csv(os.path.join(outdir, f"{split}_preds_{tag}.csv"), index=False)
        res[split] = (p, u, a)
    thr = youden_threshold(res["val"][0], y["val"])
    val_final = summarize(res["val"][0], y["val"], thr)
    test = summarize(res["test"][0], y["test"], thr)
    test["by_grade"] = grade_breakdown(res["test"][0], y["test"], dfs["test"]["grade"].values, thr)
    test_view_aucs = {v: summarize(prob_u(res["test"][2][:, i])[0], y["test"], 0.5)["auc"]
                      for i, v in enumerate(views)}
    print(f"[{tag}] DONE best epoch {best_epoch} (val_auc={best_auc:.4f})  "
          f"TEST auc={test['auc']:.4f}  mean_u={res['test'][1].mean():.3f}  views="
          + "/".join(f"{x:.3f}" for x in test_view_aucs.values()), flush=True)
    torch.save({"model_state": best_state, "args": vars(args), "val_auc": best_auc,
                "epoch": best_epoch}, os.path.join(outdir, f"model_{tag}.pt"))
    json.dump({"provenance": provenance.INFO, "views": views, "fold": args.fold, "tag": tag, "best_epoch": best_epoch,
               "val_auc_at_selection": best_auc, "threshold_youden_val": thr,
               "val_final": val_final, "test": test, "test_view_aucs": test_view_aucs,
               "test_mean_u": float(res["test"][1].mean()), "history": history,
               "args": vars(args)},
              open(os.path.join(outdir, f"metrics_{tag}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
