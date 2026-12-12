"""Cross-view mutual distillation (deep mutual learning across views), B0.

Why: every prediction-time fusion ties or loses to averaging the three
separately trained per-view models. This uses the views
together during TRAINING instead: three view-specific branches (separate
weights, ImageNet init, = three train.py models) are trained in one process
on the same study batches, and each branch is also pulled towards the
other two views' opinion of the same dog:

  loss = mean_v [ BCE(z_v, y)  +  lambda * BCE(z_v, sigmoid(mean_{u!=v} z_u).detach()) ]

Prediction is unchanged: mean of the three view probabilities. --lam 0 is
the control (same code/batching/selection, no distillation), so the effect
of the cross-view term is isolated. Teachers are the other branches ONLINE
(Zhang et al. 2018, DML), so no out-of-fold teacher predictions are needed
and no test-fold information can leak in.

Protocol = train.py: patient-level folds (val = fold+1), 3 frozen-backbone
warmup epochs (heads only, no distillation), then full fine-tuning with
cosine LR; early stopping / best epoch on val AUC of the mean of view probs.
Outputs per view {val,test}_preds_{view}.csv + metrics_{view}.json in
runs/pl/fold{f}_mutual{lam}, the same layout as runs/pl/fold{f}, so
fusion_cv_extra.py / ensemble.load_aligned work on them unchanged.

Usage: python -m cardiomegaly.training.train_mutual --fold 0 --lam 1.0 --device cuda:0
"""
from cardiomegaly import provenance  # run provenance stored in metrics JSON
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cardiomegaly.training.train import build_model, build_transforms, grade_breakdown, summarize, youden_threshold
from cardiomegaly.training.train_joint import MultiViewDataset, study_table

VIEWS = ["DV", "LeftLat", "RightLat"]


class Branches(nn.Module):
    def __init__(self, backbone, n_views):
        super().__init__()
        self.nets = nn.ModuleList(build_model(backbone) for _ in range(n_views))

    def set_backbone_trainable(self, on):
        for n in self.nets:
            for p in n.features.parameters():
                p.requires_grad = on

    def backbone_parameters(self):
        return [p for n in self.nets for p in n.features.parameters()]

    def head_parameters(self):
        return [p for n in self.nets for p in n.classifier.parameters()]

    def forward(self, x):  # (B, V, 3, H, W) -> (B, V) view logits
        return torch.stack([n(x[:, i]).squeeze(1) for i, n in enumerate(self.nets)], 1)


def others_mean(z):
    """(B, V) -> (B, V): for each view, mean logit of the OTHER views."""
    v = z.shape[1]
    return (z.sum(1, keepdim=True) - z) / (v - 1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    zs, ys = [], []
    for x, y in loader:
        with torch.amp.autocast("cuda"):
            zs.append(model(x.to(device)).float().cpu())
        ys.append(y)
    p = torch.sigmoid(torch.cat(zs)).numpy()
    return p, torch.cat(ys).numpy().astype(int)  # (n, V) view probs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, required=True, help="distillation weight")
    ap.add_argument("--backbone", default="effnet_b0")
    ap.add_argument("--labels", default="labels_per_image.csv")
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32, help="studies per batch")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    provenance.capture(args)
    tag = f"mutual{args.lam:g}"
    outdir = f"runs/pl/fold{args.fold}_{tag}"
    os.makedirs(outdir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    df = study_table(args.labels, args.splits, VIEWS)
    val_fold = (args.fold + 1) % df["cv_fold"].nunique()
    test_df = df[df["cv_fold"] == args.fold].reset_index(drop=True)
    val_df = df[df["cv_fold"] == val_fold].reset_index(drop=True)
    train_df = df[~df["cv_fold"].isin([args.fold, val_fold])].reset_index(drop=True)
    print(f"[{tag}] fold={args.fold} lam={args.lam}  train={len(train_df)} "
          f"val={len(val_df)} test={len(test_df)}", flush=True)

    train_tf, eval_tf = build_transforms(args.img_size)
    loaders = {n: DataLoader(MultiViewDataset(d, VIEWS, tf), batch_size=args.batch_size,
                             shuffle=sh, num_workers=args.num_workers, pin_memory=True)
               for n, d, tf, sh in [("train", train_df, train_tf, True),
                                    ("val", val_df, eval_tf, False),
                                    ("test", test_df, eval_tf, False)]}

    model = Branches(args.backbone, len(VIEWS)).to(device)
    n_pos = int(train_df["label_int"].sum())
    pos_weight = torch.tensor([(len(train_df) - n_pos) / max(n_pos, 1)], device=device)

    def loss_fn(z, y, distill):
        yv = y[:, None].expand_as(z)
        loss = F.binary_cross_entropy_with_logits(z, yv, pos_weight=pos_weight)
        if distill and args.lam > 0:
            soft = torch.sigmoid(others_mean(z).detach())
            loss = loss + args.lam * F.binary_cross_entropy_with_logits(z, soft)
        return loss

    model.set_backbone_trainable(False)
    optimizer = torch.optim.AdamW(model.head_parameters(), lr=args.head_lr,
                                  weight_decay=args.weight_decay)
    scheduler = None
    scaler = torch.amp.GradScaler("cuda")
    best_auc, best_epoch, since, best_state, history = -1.0, 0, 0, None, []

    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1:
            model.set_backbone_trainable(True)
            optimizer = torch.optim.AdamW([
                {"params": model.backbone_parameters(), "lr": args.lr},
                {"params": model.head_parameters(), "lr": args.lr * 5},
            ], weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - args.warmup_epochs)
        distill = epoch > args.warmup_epochs
        model.train()
        t0, running = time.time(), 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.float().to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                z = model(x)
            loss = loss_fn(z.float(), y, distill)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
        if scheduler is not None:
            scheduler.step()

        vp, vl = predict(model, loaders["val"], device)
        auc = summarize(vp.mean(1), vl, 0.5)["auc"]
        view_aucs = {v: summarize(vp[:, i], vl, 0.5)["auc"] for i, v in enumerate(VIEWS)}
        phase = "warmup" if not distill else "finetune"
        print(f"[{tag}] epoch {epoch:02d}/{args.epochs} ({phase})  "
              f"train_loss={running / len(train_df):.4f}  val_auc_mean={auc:.4f}  views=" +
              "/".join(f"{a:.3f}" for a in view_aucs.values()) +
              f"  ({time.time() - t0:.0f}s)", flush=True)
        history.append({"epoch": epoch, "phase": phase,
                        "train_loss": running / len(train_df),
                        "val_auc_mean": auc, "val_view_aucs": view_aucs})
        if auc > best_auc:
            best_auc, best_epoch, since = auc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= args.patience:
                print(f"[{tag}] early stop at epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    vp, vl = predict(model, loaders["val"], device)
    tp, tl = predict(model, loaders["test"], device)
    for i, v in enumerate(VIEWS):
        thr = youden_threshold(vp[:, i], vl)
        test_final = summarize(tp[:, i], tl, thr)
        test_final["by_grade"] = grade_breakdown(tp[:, i], tl, test_df["grade"].values, thr)
        for split, sdf, probs in [("val", val_df, vp), ("test", test_df, tp)]:
            out = sdf[["uvh_id", "grade", "label_int"]].copy()
            out["view"] = v
            out["filepath"] = sdf[f"filepath_{v}"]
            out["prob"] = probs[:, i]
            out.to_csv(os.path.join(outdir, f"{split}_preds_{v}.csv"), index=False)
        with open(os.path.join(outdir, f"metrics_{v}.json"), "w") as f:
            json.dump({"provenance": provenance.INFO, "view": v, "fold": args.fold, "backbone": args.backbone,
                       "lam": args.lam, "best_epoch": best_epoch,
                       "val_auc_mean_at_selection": best_auc,
                       "val_final": summarize(vp[:, i], vl, thr), "test": test_final,
                       "history": history, "n_train": len(train_df),
                       "n_val": len(val_df), "n_test": len(test_df)}, f, indent=2)
    mean_test = summarize(tp.mean(1), tl, youden_threshold(vp.mean(1), vl))
    print(f"[{tag}] DONE best epoch {best_epoch} (val_auc_mean={best_auc:.4f})  "
          f"TEST mean auc={mean_test['auc']:.4f}  views=" +
          "/".join(f"{summarize(tp[:, i], tl, 0.5)['auc']:.3f}" for i in range(len(VIEWS))),
          flush=True)


if __name__ == "__main__":
    main()
