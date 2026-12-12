"""Step 3 — one model that sees multiple projections of a study at once.

Covers the whole fusion-depth axis, i.e. WHERE in the network the views meet:

  early_channel  input level: the V views become the V input channels of one
                 image, so fusion happens before the first conv.
  early_tile     input level: the views are tiled side by side into one wide
                 image; each view keeps its own resolution and receptive field.
  mid            intermediate feature maps: a shared backbone runs each view to
                 stage k, the (still spatial) maps are concatenated over
                 channels and merged by a 1x1 conv, then the fused map finishes
                 the backbone. `--fuse-stage` sets k.
  concat/mean/   late (feature) level: each view is pooled to a vector first,
  max/attention  then the vectors are combined and a linear head reads them.

Score-level (latest) fusion lives in fusion.py, which combines the outputs of
three independently trained single-view models.

Only studies with every requested view on disk are used (2,148 of 2,149 have
all 3). Same protocol as train.py: patient-level folds, frozen-backbone warmup,
early stopping on val AUC, Youden threshold on val, test read once.

Usage:
    python -m cardiomegaly.training.train_joint --views DV LeftLat RightLat --fusion mid --fuse-stage 5
    python -m cardiomegaly.training.train_joint --views DV LeftLat RightLat --fusion early_channel
"""
from cardiomegaly import provenance  # run provenance stored in metrics JSON
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from cardiomegaly.training.attn_fusion import ATTN_FUSIONS, build_attn_fusion
from cardiomegaly.training.train import (
    BACKBONES,
    build_embedder,
    build_transforms,
    grade_breakdown,
    summarize,
    youden_threshold,
)

Image.MAX_IMAGE_PIXELS = None


class MultiViewDataset(Dataset):
    def __init__(self, df, views, transform):
        self.paths = df[[f"filepath_{v}" for v in views]].values.tolist()
        self.labels = df["label_int"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        imgs = [self.transform(Image.open(p).convert("L").convert("RGB"))
                for p in self.paths[idx]]
        return torch.stack(imgs), self.labels[idx]  # (V, 3, H, W)


class ViewAttention(nn.Module):
    """Gated attention (Ilse et al. 2018) pooling over V view embeddings."""

    def __init__(self, in_feats, hidden=128, dropout=0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)  # no params: old checkpoints still load
        self.v = nn.Linear(in_feats, hidden)
        self.u = nn.Linear(in_feats, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, feats, keep=None):  # feats (B, V, F) -> pooled (B, F), weights (B, V)
        a = self.w(self.drop(torch.tanh(self.v(feats))
                             * torch.sigmoid(self.u(feats))))  # (B,V,1)
        a = a.squeeze(-1).float()
        if keep is not None:  # view dropout: dropped views get zero weight
            a = a.masked_fill(~keep, float("-inf"))
        weights = torch.softmax(a, dim=1).to(feats.dtype)  # (B, V)
        pooled = (weights.unsqueeze(-1) * feats).sum(dim=1)  # (B, F)
        self.scores = {"view": weights.float()}
        return pooled, weights


FUSION_MODES = ["early_channel", "early_tile", "mid",
                "concat", "mean", "max", "attention"] + ATTN_FUSIONS
# modes whose fusion module exposes per-study attention scores (`.scores`)
ATTN_MODES = ["attention"] + ATTN_FUSIONS
# fusion=mid default split per backbone: the first stage whose output is 14x14
# at 224px (B0's original stage 5), so "mid" means the same depth everywhere.
MID_STAGE = {"effnet_b0": 5, "effnet_b3": 5, "effnetv2_s": 5,
             "convnext_tiny": 5, "convnext_small": 5, "swin_t": 5,
             "densenet121": 8, "resnet50": 7}
FUSION_LEVEL = {"early_channel": "early", "early_tile": "early", "mid": "mid",
                "concat": "late_feature", "mean": "late_feature",
                "max": "late_feature", "attention": "late_feature",
                **{m: "late_feature" for m in ATTN_FUSIONS}}


class JointNet(nn.Module):
    """Shared EfficientNet-B0 over V views, fused at the depth `fusion` selects.

    early_channel  views -> input channels of a single image (one forward pass,
                   ~V x cheaper than the per-view modes). With V != 3 the
                   pretrained stem conv is rebuilt so its total gain is kept.
    early_tile     views tiled along width into one (H, V*W) image; the network
                   is fully convolutional so the wider input is fine.
    mid            per-view backbone to `fuse_stage`, then the spatial maps are
                   concatenated over channels and merged by a 1x1 conv back to
                   the original width, so the remaining pretrained stages see a
                   tensor of the shape they expect. The conv is initialised to
                   average the views, i.e. it starts as a no-op the training can
                   move away from.
    concat/mean/   pool each view to F dims first, then combine. concat keeps
    max/attention  view identity via a wide head; the others pool to F dims
                   (fewer head params -> less overfitting), and attention also
                   exposes per-view weights.
    """

    def __init__(self, n_views, fusion="concat", fuse_stage=None, backbone="effnet_b0",
                 attn_dim=None, attn_depth=None, attn_dropout=None):
        super().__init__()
        self.n_views = n_views
        # Non-B0 backbones run over a pretrained embedder that already pools to
        # (B, F) -- see train.build_embedder. early_channel is 3-view only (the
        # 3 views fill the RGB stem as-is); mid splits the embedder's stage
        # stack at `fuse_stage` (default: MID_STAGE, the first 14x14 output).
        self.embeds = backbone != "effnet_b0"
        if self.embeds and fusion in ATTN_FUSIONS:
            raise ValueError(f"fusion={fusion} is implemented for effnet_b0 only")
        if self.embeds:
            if fusion == "early_channel" and n_views != 3:
                raise ValueError("early_channel with a non-B0 backbone needs 3 views")
            self.fusion = fusion
            self.channels_last = backbone == "swin_t"  # Swin stages are (B,H,W,C)
            emb, in_feats = build_embedder(backbone)
            self.features_late = self.merge = None
            if fusion == "mid":
                k = fuse_stage if fuse_stage is not None else MID_STAGE[backbone]
                self.fuse_stage = k
                stages = emb[0]
                if not 1 <= k < len(stages):
                    raise ValueError(f"--fuse-stage must be in 1..{len(stages) - 1}")
                self.features = stages[:k]
                self.features_late = nn.Sequential(stages[k:], *emb[1:])
                with torch.no_grad():
                    o = self.features(torch.zeros(1, 3, 224, 224))
                c = o.shape[-1] if self.channels_last else o.shape[1]
                self.merge = nn.Conv2d(c * n_views, c, kernel_size=1, bias=False)
                self._init_merge_as_mean(c, n_views)
            else:
                self.features = emb
            self.attn = ViewAttention(in_feats) if fusion == "attention" else None
            self.last_weights = None
            head_in = in_feats * n_views if fusion == "concat" else in_feats
            self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(head_in, 1))
            self._pretrained = [m for m in (self.features, self.features_late)
                                if m is not None]
            return
        if fuse_stage is None:
            fuse_stage = MID_STAGE["effnet_b0"]
        base = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_feats = base.classifier[1].in_features
        self.fusion = fusion
        self.fuse_stage = fuse_stage
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.attn = None
        self.merge = None
        self.features_late = None
        self.last_weights = None  # (B, V) after an attention forward pass

        if fusion == "mid":
            if not 1 <= fuse_stage < len(base.features):
                raise ValueError(f"--fuse-stage must be in 1..{len(base.features) - 1}")
            self.features = base.features[:fuse_stage]
            self.features_late = base.features[fuse_stage:]
            c = self._infer_channels(self.features)
            self.merge = nn.Conv2d(c * n_views, c, kernel_size=1, bias=False)
            self._init_merge_as_mean(c, n_views)
            head_in = in_feats
        else:
            self.features = base.features
            if fusion == "early_channel" and n_views != 3:
                self._adapt_stem(n_views)
            if fusion == "attention":
                self.attn = ViewAttention(in_feats, hidden=attn_dim or 128,
                                          dropout=attn_dropout or 0.0)
            head_in = in_feats * n_views if fusion == "concat" else in_feats
            if fusion in ATTN_FUSIONS:  # spatial tokens of the final 7x7 map
                with torch.no_grad():
                    o = self.features(torch.zeros(1, 3, 224, 224))
                self.attn = build_attn_fusion(
                    fusion, o.shape[1], n_views, o.shape[2] * o.shape[3],
                    d=attn_dim or 256, depth=attn_depth,
                    dropout=0.1 if attn_dropout is None else attn_dropout)
                head_in = self.attn.out_dim

        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(head_in, 1))
        # Modules holding pretrained weights; the rest is randomly initialised
        # and trains at the higher head LR. A plain list, so nothing is
        # registered twice.
        self._pretrained = [m for m in (self.features, self.features_late)
                            if m is not None]

    @staticmethod
    def _infer_channels(module):
        with torch.no_grad():
            return module(torch.zeros(1, 3, 224, 224)).shape[1]

    def _init_merge_as_mean(self, c, v):
        """1x1 merge that starts out averaging view v's channel i into channel i."""
        w = torch.zeros(c, c * v, 1, 1)
        for i in range(c):
            for j in range(v):
                w[i, j * c + i] = 1.0 / v
        self.merge.weight.data.copy_(w)

    def _adapt_stem(self, n_views):
        """Rebuild the 3-channel stem conv for V != 3 input channels.

        The views are grayscale, so the pretrained stem currently sums three
        identical channels. Averaging over input channels and rescaling by 3/V
        keeps that total gain, leaving activations in the range the rest of the
        pretrained network was trained on.
        """
        conv = self.features[0][0]
        new = nn.Conv2d(n_views, conv.out_channels, conv.kernel_size,
                        stride=conv.stride, padding=conv.padding,
                        bias=conv.bias is not None)
        w = conv.weight.data.mean(dim=1, keepdim=True) * (3.0 / n_views)
        new.weight.data.copy_(w.repeat(1, n_views, 1, 1))
        if conv.bias is not None:
            new.bias.data.copy_(conv.bias.data)
        self.features[0][0] = new

    def backbone_parameters(self):
        for m in self._pretrained:
            yield from m.parameters()

    def head_parameters(self):
        backbone = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in backbone]

    def forward(self, x, keep=None):  # x: (B, V, 3, H, W); keep (B, V) bool or None
        b, v = x.shape[:2]
        if keep is not None and self.fusion not in ("attention", "bottleneck"):
            raise NotImplementedError("view dropout: attention / bottleneck only")

        if self.embeds and self.fusion == "mid":
            f = self.features(x.flatten(0, 1))          # (B*V, C, H, W) or (B*V, H, W, C)
            if self.channels_last:
                f = f.permute(0, 3, 1, 2)
            f = self.merge(f.reshape(b, -1, *f.shape[2:]))  # (B, C, H, W)
            if self.channels_last:
                f = f.permute(0, 2, 3, 1)
            return self.classifier(self.features_late(f))
        if self.embeds and self.fusion == "early_channel":
            return self.classifier(self.features(x[:, :, 0]))
        if self.embeds and self.fusion == "early_tile":
            c, h, w = x.shape[2:]
            tiled = x.permute(0, 2, 3, 1, 4).reshape(b, c, h, v * w)
            return self.classifier(self.features(tiled))

        if self.fusion == "early_channel":
            # The RGB replicas are identical, so channel 0 is the grayscale
            # view; stacking those gives (B, V, H, W) -- views as channels.
            z = self.pool(self.features(x[:, :, 0])).flatten(1)
        elif self.fusion == "early_tile":
            c, h, w = x.shape[2:]
            tiled = x.permute(0, 2, 3, 1, 4).reshape(b, c, h, v * w)
            z = self.pool(self.features(tiled)).flatten(1)
        elif self.fusion == "mid":
            f = self.features(x.flatten(0, 1))          # (B*V, C, H, W)
            f = f.reshape(b, -1, *f.shape[2:])          # (B, V*C, H, W)
            z = self.pool(self.features_late(self.merge(f))).flatten(1)
        elif self.fusion in ATTN_FUSIONS:
            f = self.features(x.flatten(0, 1))          # (B*V, C, h, w)
            z = self.attn(f.reshape(b, v, *f.shape[1:]), keep)
        else:
            feats = self.features(x.flatten(0, 1))
            if not self.embeds:
                feats = self.pool(feats).flatten(1)
            feats = feats.reshape(b, v, -1)  # (B, V, F)
            if self.fusion == "concat":
                z = feats.reshape(b, -1)
            elif self.fusion == "mean":
                z = feats.mean(dim=1)
            elif self.fusion == "max":
                z = feats.max(dim=1).values
            elif self.fusion == "attention":
                z, self.last_weights = self.attn(feats, keep)
            else:
                raise ValueError(self.fusion)
        return self.classifier(z)  # (B, 1)


def study_table(labels_csv, splits_csv, views):
    df = pd.read_csv(labels_csv)
    splits = pd.read_csv(splits_csv)
    wide = df.pivot_table(index=["uvh_id", "grade", "label_int"], columns="view",
                          values="filepath", aggfunc="first").reset_index()
    wide = wide.rename(columns={v: f"filepath_{v}" for v in df["view"].unique()})
    wide = wide.dropna(subset=[f"filepath_{v}" for v in views]).reset_index(drop=True)
    return wide.merge(splits[["uvh_id", "cv_fold"]], on="uvh_id", validate="1:1")


@torch.no_grad()
def predict(model, loader, device, criterion):
    model.eval()
    losses, all_logits, all_labels = [], [], []
    for x, y in loader:
        x = x.to(device)
        y = y.float().to(device)
        logits = model(x).squeeze(1)
        losses.append(criterion(logits, y).item())
        all_logits.append(logits.cpu())
        all_labels.append(y.cpu())
    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy().astype(int)
    return float(np.mean(losses)), 1 / (1 + np.exp(-logits)), labels


@torch.no_grad()
def dump_attention(model, loader, df, views, device, outdir, split, tag):
    """Per-study attention scores -> {split}_attn_{tag}.csv (+ spatial .npz).

    `loader` must iterate `df` in order (shuffle=False). Returns the mean
    per-view score {view: w}.
    """
    model.eval()
    acc, probs = {}, []
    for x, _ in loader:
        logits = model(x.to(device)).squeeze(1).float()  # fp32, as predict()
        probs.append(torch.sigmoid(logits).cpu())
        for k, t in model.attn.scores.items():
            acc.setdefault(k, []).append(t.float().cpu())
    sc = {k: torch.cat(t).numpy() for k, t in acc.items()}
    out = df[["uvh_id", "grade", "label_int"]].copy()
    out["prob"] = torch.cat(probs).numpy()
    for i, v in enumerate(views):
        out[f"attn_{v}"] = sc["view"][:, i]
    if "view_l1" in sc:
        for i, v in enumerate(views):
            out[f"attn_l1_{v}"] = sc["view_l1"][:, i]
    if "xview" in sc:  # row i = query view, column j = attended view
        for i, vi in enumerate(views):
            for j, vj in enumerate(views):
                if i != j:
                    out[f"x_{vi}_to_{vj}"] = sc["xview"][:, i, j]
    if "latent_view" in sc:
        for k in range(sc["latent_view"].shape[1]):
            for i, v in enumerate(views):
                out[f"lat{k}_{v}"] = sc["latent_view"][:, k, i]
    out.to_csv(os.path.join(outdir, f"{split}_attn_{tag}.csv"), index=False)
    if "spatial" in sc:
        np.savez_compressed(os.path.join(outdir, f"{split}_attn_spatial_{tag}.npz"),
                            uvh_id=out["uvh_id"].values, spatial=sc["spatial"],
                            views=np.array(views))
    return {v: float(sc["view"][:, i].mean()) for i, v in enumerate(views)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", required=True,
                    choices=["DV", "LeftLat", "RightLat"])
    ap.add_argument("--fusion", default="concat", choices=FUSION_MODES,
                    help="where the views meet: early_channel/early_tile (input), "
                         "mid (feature maps), concat/mean/max/attention (pooled)")
    ap.add_argument("--fuse-stage", type=int, default=None,
                    help="fusion=mid only: features[] index to fuse after "
                         "(default MID_STAGE[backbone], the first 14x14 stage; "
                         "B0: 5 = 80ch at 14x14 for 224px input)")
    ap.add_argument("--backbone", choices=BACKBONES, default="effnet_b0",
                    help="non-B0: early_channel needs 3 views")
    ap.add_argument("--attn-dim", type=int, default=None,
                    help="attention modes: token dim (default 256) / gated hidden (128)")
    ap.add_argument("--attn-depth", type=int, default=None,
                    help="xview layers / cls_tf layers / bottleneck rounds")
    ap.add_argument("--attn-dropout", type=float, default=None,
                    help="default 0.1 (token modes) / 0.0 (gated)")
    ap.add_argument("--view-dropout", type=float, default=0.0,
                    help="training only, attention/bottleneck: drop each view with "
                         "this prob. (masked out of the attention; >=1 view kept)")
    ap.add_argument("--labels", default="labels_per_image.csv")
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outdir", default="runs/pl/fold0")
    args = ap.parse_args()
    provenance.capture(args)
    if args.fuse_stage is None:
        args.fuse_stage = MID_STAGE[args.backbone]

    # concat keeps its legacy tag (referenced by cv_summary/ensemble); other
    # fusion modes get the mode in the name so runs don't collide. mid also
    # carries its fuse stage, since that is the thing being swept.
    if args.fusion == "concat":
        suffix = ""
    elif args.fusion == "mid":
        suffix = f"mid{args.fuse_stage}_"
    else:
        suffix = args.fusion + "_"
    tag = "joint_" + suffix + "-".join(args.views)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)

    df = study_table(args.labels, args.splits, args.views)
    val_fold = (args.fold + 1) % df["cv_fold"].nunique()
    test_df = df[df["cv_fold"] == args.fold].reset_index(drop=True)
    val_df = df[df["cv_fold"] == val_fold].reset_index(drop=True)
    train_df = df[~df["cv_fold"].isin([args.fold, val_fold])].reset_index(drop=True)
    print(f"[{tag}] fold={args.fold}  train={len(train_df)}  val={len(val_df)}  "
          f"test={len(test_df)}  pos_rate test={test_df['label_int'].mean():.3f}")

    train_tf, eval_tf = build_transforms(args.img_size)
    loaders = {}
    for name, d, tf, shuf in [("train", train_df, train_tf, True),
                              ("val", val_df, eval_tf, False),
                              ("test", test_df, eval_tf, False)]:
        loaders[name] = DataLoader(MultiViewDataset(d, args.views, tf),
                                   batch_size=args.batch_size, shuffle=shuf,
                                   num_workers=args.num_workers, pin_memory=True)

    model = JointNet(len(args.views), fusion=args.fusion,
                     fuse_stage=args.fuse_stage, backbone=args.backbone,
                     attn_dim=args.attn_dim, attn_depth=args.attn_depth,
                     attn_dropout=args.attn_dropout).to(device)
    n_pos = int(train_df["label_int"].sum())
    pos_weight = torch.tensor([(len(train_df) - n_pos) / max(n_pos, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # "head" = everything that isn't pretrained (classifier, plus the attention
    # or merge module when present) — all randomly initialized.
    for p in model.backbone_parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(model.head_parameters(),
                                  lr=args.head_lr, weight_decay=1e-4)
    scheduler = None
    scaler = torch.amp.GradScaler("cuda")

    best_auc, best_epoch, epochs_since_best = -1.0, 0, 0
    history = []
    ckpt_path = os.path.join(args.outdir, f"model_{tag}.pt")

    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1:
            for p in model.backbone_parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": list(model.backbone_parameters()), "lr": args.lr},
                {"params": model.head_parameters(), "lr": args.lr * 5},
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - args.warmup_epochs)

        model.train()
        t0 = time.time()
        running = 0.0
        for x, y in loaders["train"]:
            x = x.to(device, non_blocking=True)
            y = y.float().to(device, non_blocking=True)
            optimizer.zero_grad()
            keep = None
            if args.view_dropout > 0:
                keep = torch.rand(x.shape[:2], device=device) >= args.view_dropout
                none = ~keep.any(1)  # all dropped -> keep one random view
                keep[none, torch.randint(0, x.shape[1], (int(none.sum()),),
                                         device=device)] = True
            with torch.amp.autocast("cuda"):
                logits = model(x, keep).squeeze(1)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
        if scheduler is not None:
            scheduler.step()
        train_loss = running / len(train_df)

        val_loss, val_probs, val_labels = predict(model, loaders["val"], device, criterion)
        val = summarize(val_probs, val_labels, 0.5)
        phase = "warmup" if epoch <= args.warmup_epochs else "finetune"
        print(f"[{tag}] epoch {epoch:02d}/{args.epochs} ({phase})  "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_auc={val['auc']:.4f}  val_ap={val['ap']:.4f}  "
              f"({time.time() - t0:.0f}s)")
        history.append({"epoch": epoch, "phase": phase,
                        "train_loss": train_loss, "val_loss": val_loss, **val})

        if val["auc"] > best_auc:
            best_auc, best_epoch, epochs_since_best = val["auc"], epoch, 0
            torch.save({"model_state": model.state_dict(), "views": args.views,
                        "args": vars(args), "val_auc": best_auc, "epoch": epoch},
                       ckpt_path)
        else:
            epochs_since_best += 1
            if epochs_since_best >= args.patience:
                print(f"[{tag}] early stop at epoch {epoch}")
                break

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])

    _, val_probs, val_labels = predict(model, loaders["val"], device, criterion)
    threshold = youden_threshold(val_probs, val_labels)
    val_final = summarize(val_probs, val_labels, threshold)

    test_loss, test_probs, test_labels = predict(model, loaders["test"], device, criterion)
    test_final = summarize(test_probs, test_labels, threshold)
    test_final["loss"] = test_loss
    test_final["by_grade"] = grade_breakdown(
        test_probs, test_labels, test_df["grade"].values, threshold)

    print(f"[{tag}] DONE  best epoch {best_epoch} (val_auc={best_auc:.4f})  "
          f"threshold={threshold:.3f}")
    print(f"[{tag}] TEST  auc={test_final['auc']:.4f}  ap={test_final['ap']:.4f}  "
          f"sens={test_final['sensitivity']:.3f}  spec={test_final['specificity']:.3f}")

    attn_weights = None
    if args.fusion in ATTN_MODES:
        for split_name, sdf in [("val", val_df), ("test", test_df)]:
            mean_w = dump_attention(model, loaders[split_name], sdf, args.views,
                                    device, args.outdir, split_name, tag)
        attn_weights = mean_w  # test split
        print(f"[{tag}] mean test attention per view: "
              + "  ".join(f"{v}={w:.3f}" for v, w in attn_weights.items()))

    for split_name, sdf, sprobs in [("val", val_df, val_probs), ("test", test_df, test_probs)]:
        out = sdf[["uvh_id", "grade", "label_int"]].copy()
        out["prob"] = sprobs
        out.to_csv(os.path.join(args.outdir, f"{split_name}_preds_{tag}.csv"),
                   index=False)
    with open(os.path.join(args.outdir, f"metrics_{tag}.json"), "w") as f:
        json.dump({"provenance": provenance.INFO, "views": args.views, "fold": args.fold, "fusion": args.fusion,
                   "backbone": args.backbone,
                   "fusion_level": FUSION_LEVEL[args.fusion],
                   "fuse_stage": args.fuse_stage if args.fusion == "mid" else None,
                   "attention_weights": attn_weights,
                   "view_dropout": args.view_dropout,
                   "best_epoch": best_epoch, "val_auc_at_selection": best_auc,
                   "threshold_youden_val": threshold, "val_final": val_final,
                   "test": test_final, "history": history,
                   "n_train": len(train_df), "n_val": len(val_df),
                   "n_test": len(test_df)}, f, indent=2)
    print(f"[{tag}] saved -> {ckpt_path}")


if __name__ == "__main__":
    main()
