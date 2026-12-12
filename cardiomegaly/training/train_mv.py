"""Multi-view model with view-specific branches, per-view auxiliary heads and an
optional cross-view attention fusion. One backbone; the three VIEWS are fused.

Why: every jointly trained model in train_joint.py loses to simply averaging
three separately trained per-view models. Three remedies, combinable:

  (1) --init perview   each view's branch (backbone + its own logit head) starts
                       from that fold's trained single-view model
                       (runs/pl/fold{f}{suffix}/model_{view}.pt); --init imagenet
                       starts from ImageNet weights with fresh heads instead.
  (2) --aux-weight w   per-view auxiliary loss: every branch keeps predicting
                       cardiomegaly on its own view, loss = BCE(fused) +
                       w * mean_v BCE(view_v). Keeps every view informative
                       instead of letting one view dominate.
  (4) --fusion xattn   cross-view attention: each view's final feature map
                       (7x7 at 224 px) becomes 49 tokens (+ learned position and
                       view embeddings); a small transformer encoder attends
                       across all 147 tokens, so a region in one view can look
                       at specific regions of the other views. A CLS token
                       reads out the fused evidence.
      --fusion late    pooled view vectors concatenated -> linear (no spatial
                       cross-view interaction); the reference for (4).
      --fusion xattn_ms   multi-scale (B0 only, 2026-11-06): a second cross-view
                       transformer over the 14x14 maps of B0 stage 6 (112 ch,
                       3x196 tokens) next to the 7x7 one; both corrections are
                       zero-initialised and summed. Finer cardiac outline than 7x7.

Both fusion heads are RESIDUAL on the mean of the per-view logits and their
last layer is zero-initialised: fused = mean_v(view_logit_v) + correction.
With --init perview the network therefore starts EXACTLY at the logit-mean
ensemble of the per-view models, and training can only move away from it if
validation says so -- a safe start at ~1,300 training studies.

Protocol as train_joint.py: same patient-level folds (val = fold+1), frozen-
backbone warmup (view heads + fusion head train), then full fine-tuning with
cosine LR, early stopping on val AUC of the fused output, Youden threshold on
val, test read once. Outputs use the joint_* naming so fusion_cv.py /
fusion_compare.py pick them up as late_feature rows ("late_feature: <tag>").

Usage:
  python -m cardiomegaly.training.train_mv --backbone convnext_small --suffix _convnexts --fold 0 \
      --init perview --fusion xattn --aux-weight 0.5
"""
from cardiomegaly import provenance  # run provenance stored in metrics JSON
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cardiomegaly.training.train import (
    BACKBONES,
    build_model,
    build_transforms,
    grade_breakdown,
    summarize,
    youden_threshold,
)
from cardiomegaly.training.train_joint import MultiViewDataset, study_table

VIEWS = ["DV", "LeftLat", "RightLat"]


def split_model(m, backbone):
    """train.build_model() output -> (spatial, pool, head).

    spatial: image -> (B, C, h, w) final feature map
    pool:    map -> (B, F) embedding, exactly what the model's own head reads
    head:    (B, F) -> (B, 1), the model's own (possibly trained) logit layer
    so head(pool(spatial(x))) == m(x).
    """
    if backbone in ("effnet_b0", "effnet_b3", "effnetv2_s"):
        return (m.features, nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1)),
                m.classifier)
    if backbone in ("convnext_tiny", "convnext_small"):
        # classifier = [LayerNorm2d, Flatten, Linear]; the LN is pretrained.
        return (m.features,
                nn.Sequential(nn.AdaptiveAvgPool2d(1), m.classifier[0], nn.Flatten(1)),
                m.classifier[2])
    if backbone == "densenet121":
        return (nn.Sequential(m.features, nn.ReLU()),
                nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1)), m.classifier)
    if backbone == "resnet50":  # FeaturesHead: features ends with avgpool
        return (m.features[:-1], nn.Sequential(m.features[-1], nn.Flatten(1)),
                m.classifier[1])
    if backbone == "swin_t":    # features = [stages, norm, permute, avgpool, flatten]
        return (m.features[:3], m.features[3:], m.classifier)
    raise ValueError(backbone)


class CrossViewAttention(nn.Module):
    """Transformer encoder over the tokens of all views' final feature maps."""

    def __init__(self, c, n_views, n_tokens, d=256, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.norm_in = nn.LayerNorm(c)
        self.proj = nn.Linear(c, d)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        self.view_emb = nn.Parameter(torch.zeros(n_views, 1, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        for p in (self.pos, self.view_emb, self.cls):
            nn.init.trunc_normal_(p, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm_out = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.last_attn = None

    def forward(self, maps):  # list of V maps (B, C, h, w)
        toks = [self.proj(self.norm_in(m.flatten(2).transpose(1, 2))) + self.pos
                + self.view_emb[i] for i, m in enumerate(maps)]
        x = torch.cat([self.cls.expand(maps[0].shape[0], -1, -1)] + toks, dim=1)
        x = self.encoder(x)
        return self.out(self.norm_out(x[:, 0])).squeeze(-1)


MS_SPLIT = 6  # B0 features[:6] -> 112 ch at 14x14 (224 px); features[6:] -> 7x7


class MultiViewNet(nn.Module):
    def __init__(self, backbone, n_views, fusion, view_ckpts=None, img_size=224,
                 xattn_dim=256, xattn_layers=2):
        super().__init__()
        if fusion == "xattn_ms" and backbone != "effnet_b0":
            raise ValueError("xattn_ms is implemented for effnet_b0 only")
        self.fusion = fusion
        self.channels_last = backbone == "swin_t"
        self.spatial, self.pool, self.heads = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(n_views):
            m = build_model(backbone)
            if view_ckpts is not None:
                sd = torch.load(view_ckpts[i], map_location="cpu", weights_only=True)
                m.load_state_dict(sd["model_state"])
            s, p, h = split_model(m, backbone)
            self.spatial.append(s)
            self.pool.append(p)
            self.heads.append(h)
        with torch.no_grad():
            o = self._map(0, torch.zeros(1, 3, img_size, img_size))
            c, n_tokens = o.shape[1], o.shape[2] * o.shape[3]
            f = self.pool[0](o if not self.channels_last else o.permute(0, 2, 3, 1)).shape[1]
        if fusion == "late":
            self.corr = nn.Sequential(nn.Dropout(0.2), nn.Linear(f * n_views, 1))
            nn.init.zeros_(self.corr[1].weight)
            nn.init.zeros_(self.corr[1].bias)
        elif fusion in ("xattn", "xattn_ms"):
            self.corr = CrossViewAttention(c, n_views, n_tokens, d=xattn_dim,
                                           layers=xattn_layers)
            if fusion == "xattn_ms":
                with torch.no_grad():
                    o = self.spatial[0][:MS_SPLIT](torch.zeros(1, 3, img_size, img_size))
                self.corr_mid = CrossViewAttention(o.shape[1], n_views,
                                                   o.shape[2] * o.shape[3], d=xattn_dim,
                                                   layers=xattn_layers)
        else:
            raise ValueError(fusion)

    def _map(self, i, x):
        m = self.spatial[i](x)
        return m.permute(0, 3, 1, 2) if self.channels_last else m  # -> (B, C, h, w)

    def backbone_parameters(self):
        for mod in (self.spatial, self.pool):
            yield from mod.parameters()

    def head_parameters(self):
        backbone = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in backbone]

    def forward(self, x):  # (B, V, 3, H, W) -> fused (B,), per-view (B, V)
        maps, feats, view_logits, mids = [], [], [], []
        for i in range(x.shape[1]):
            if self.fusion == "xattn_ms":
                mid = self.spatial[i][:MS_SPLIT](x[:, i])
                mids.append(mid)
                m = self.spatial[i][MS_SPLIT:](mid)
            else:
                m = self._map(i, x[:, i])
            f = self.pool[i](m.permute(0, 2, 3, 1) if self.channels_last else m)
            maps.append(m)
            feats.append(f)
            view_logits.append(self.heads[i](f).squeeze(-1))
        view_logits = torch.stack(view_logits, dim=1)
        base = view_logits.mean(dim=1)
        if self.fusion == "late":
            corr = self.corr(torch.cat(feats, dim=1)).squeeze(-1)
        elif self.fusion == "xattn_ms":
            corr = self.corr(maps) + self.corr_mid(mids)
        else:
            corr = self.corr(maps)
        return base + corr, view_logits


@torch.no_grad()
def predict(model, loader, device, criterion):
    model.eval()
    losses, fused, views, labels = [], [], [], []
    for x, y in loader:
        x, y = x.to(device), y.float().to(device)
        with torch.amp.autocast("cuda"):
            z, zv = model(x)
        z, zv = z.float(), zv.float()
        losses.append(criterion(z, y).item())
        fused.append(z.cpu())
        views.append(zv.cpu())
        labels.append(y.cpu())
    sig = lambda t: 1 / (1 + np.exp(-torch.cat(t).numpy()))
    return (float(np.mean(losses)), sig(fused), sig(views),
            torch.cat(labels).numpy().astype(int))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=BACKBONES, default="convnext_small")
    ap.add_argument("--suffix", default="_convnexts",
                    help="per-view run dir suffix: runs/pl/fold{f}{suffix}")
    ap.add_argument("--init", choices=["perview", "imagenet"], default="perview")
    ap.add_argument("--fusion", choices=["late", "xattn", "xattn_ms"], default="late")
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--xattn-dim", type=int, default=256)
    ap.add_argument("--xattn-layers", type=int, default=2)
    ap.add_argument("--labels", default="labels_per_image.csv")
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None,
                    help="backbone LR; default 3e-5 for --init perview (already "
                         "fine-tuned branches), 1e-4 for imagenet (= train.py)")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-save-ckpt", action="store_true")
    args = ap.parse_args()
    provenance.capture(args)
    if args.lr is None:
        args.lr = 3e-5 if args.init == "perview" else 1e-4

    variant = f"mv-{args.init}-{args.fusion}-aux{args.aux_weight:g}"
    tag = f"joint_{variant}_" + "-".join(VIEWS)
    outdir = f"runs/pl/fold{args.fold}{args.suffix}"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    df = study_table(args.labels, args.splits, VIEWS)
    val_fold = (args.fold + 1) % df["cv_fold"].nunique()
    test_df = df[df["cv_fold"] == args.fold].reset_index(drop=True)
    val_df = df[df["cv_fold"] == val_fold].reset_index(drop=True)
    train_df = df[~df["cv_fold"].isin([args.fold, val_fold])].reset_index(drop=True)
    print(f"[{tag}] fold={args.fold} backbone={args.backbone} lr={args.lr}  "
          f"train={len(train_df)} val={len(val_df)} test={len(test_df)}", flush=True)

    train_tf, eval_tf = build_transforms(args.img_size)
    loaders = {n: DataLoader(MultiViewDataset(d, VIEWS, tf), batch_size=args.batch_size,
                             shuffle=sh, num_workers=args.num_workers, pin_memory=True)
               for n, d, tf, sh in [("train", train_df, train_tf, True),
                                    ("val", val_df, eval_tf, False),
                                    ("test", test_df, eval_tf, False)]}

    ckpts = None
    if args.init == "perview":
        ckpts = [os.path.join(outdir, f"model_{v}.pt") for v in VIEWS]
        for c in ckpts:
            meta = torch.load(c, map_location="cpu", weights_only=False)["args"]
            assert meta.get("backbone", "effnet_b0") == args.backbone and meta["fold"] == args.fold, c
    model = MultiViewNet(args.backbone, len(VIEWS), args.fusion, ckpts, args.img_size,
                         args.xattn_dim, args.xattn_layers).to(device)

    n_pos = int(train_df["label_int"].sum())
    pos_weight = torch.tensor([(len(train_df) - n_pos) / max(n_pos, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def loss_fn(z, zv, y):
        loss = criterion(z, y)
        if args.aux_weight > 0:
            loss = loss + args.aux_weight * torch.stack(
                [criterion(zv[:, i], y) for i in range(zv.shape[1])]).mean()
        return loss

    if args.init == "perview":  # starting point = logit-mean ensemble
        _, p0, _, l0 = predict(model, loaders["val"], device, criterion)
        print(f"[{tag}] epoch 00 (init = per-view logit mean)  "
              f"val_auc={summarize(p0, l0, 0.5)['auc']:.4f}", flush=True)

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
                {"params": model.head_parameters(), "lr": args.lr * 5},
            ], weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - args.warmup_epochs)
        model.train()
        t0, running = time.time(), 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.float().to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                z, zv = model(x)
                loss = loss_fn(z.float(), zv.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
        if scheduler is not None:
            scheduler.step()

        val_loss, vp, vvp, vl = predict(model, loaders["val"], device, criterion)
        val = summarize(vp, vl, 0.5)
        view_aucs = {v: summarize(vvp[:, i], vl, 0.5)["auc"] for i, v in enumerate(VIEWS)}
        phase = "warmup" if epoch <= args.warmup_epochs else "finetune"
        print(f"[{tag}] epoch {epoch:02d}/{args.epochs} ({phase})  "
              f"train_loss={running / len(train_df):.4f}  val_loss={val_loss:.4f}  "
              f"val_auc={val['auc']:.4f}  views=" +
              "/".join(f"{a:.3f}" for a in view_aucs.values()) +
              f"  ({time.time() - t0:.0f}s)", flush=True)
        history.append({"epoch": epoch, "phase": phase, "train_loss": running / len(train_df),
                        "val_loss": val_loss, "val_view_aucs": view_aucs, **val})
        if val["auc"] > best_auc:
            best_auc, best_epoch, since = val["auc"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= args.patience:
                print(f"[{tag}] early stop at epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    _, vp, vvp, vl = predict(model, loaders["val"], device, criterion)
    threshold = youden_threshold(vp, vl)
    val_final = summarize(vp, vl, threshold)
    test_loss, tp, tvp, tl = predict(model, loaders["test"], device, criterion)
    test_final = summarize(tp, tl, threshold)
    test_final["loss"] = test_loss
    test_final["by_grade"] = grade_breakdown(tp, tl, test_df["grade"].values, threshold)
    test_view_aucs = {v: summarize(tvp[:, i], tl, 0.5)["auc"] for i, v in enumerate(VIEWS)}
    print(f"[{tag}] DONE best epoch {best_epoch} (val_auc={best_auc:.4f})  "
          f"TEST auc={test_final['auc']:.4f}  views=" +
          "/".join(f"{a:.3f}" for a in test_view_aucs.values()), flush=True)

    for split, sdf, probs, vprobs in [("val", val_df, vp, vvp), ("test", test_df, tp, tvp)]:
        out = sdf[["uvh_id", "grade", "label_int"]].copy()
        out["prob"] = probs
        for i, v in enumerate(VIEWS):
            out[f"prob_aux_{v}"] = vprobs[:, i]
        out.to_csv(os.path.join(outdir, f"{split}_preds_{tag}.csv"), index=False)
    if not args.no_save_ckpt:
        torch.save({"model_state": best_state, "args": vars(args), "val_auc": best_auc,
                    "epoch": best_epoch}, os.path.join(outdir, f"model_{tag}.pt"))
    with open(os.path.join(outdir, f"metrics_{tag}.json"), "w") as f:
        json.dump({"provenance": provenance.INFO, "views": VIEWS, "fold": args.fold, "fusion": variant,
                   "fusion_level": "late_feature", "backbone": args.backbone,
                   "init": args.init, "aux_weight": args.aux_weight, "lr": args.lr,
                   "best_epoch": best_epoch, "val_auc_at_selection": best_auc,
                   "threshold_youden_val": threshold, "val_final": val_final,
                   "test": test_final, "test_view_aucs": test_view_aucs,
                   "history": history, "n_train": len(train_df), "n_val": len(val_df),
                   "n_test": len(test_df)}, f, indent=2)
    print(f"[{tag}] saved metrics/preds -> {outdir}", flush=True)


if __name__ == "__main__":
    main()
