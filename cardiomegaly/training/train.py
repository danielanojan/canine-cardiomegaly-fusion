"""Train a per-view cardiomegaly classifier (binary) on thoracic radiographs.

One model per view (DV / LeftLat / RightLat). Transfer learning from an
ImageNet-pretrained backbone, with class-imbalance handling.

Protocol:
  - Three-way split stratified by grade: train / val / test.
  - Val drives early stopping, best-epoch selection, and threshold choice.
  - Test is evaluated once, at the end, with the best checkpoint — including
    a per-grade breakdown (moderate+severe vs normal, mild vs normal).
  - Backbone is frozen for the first warmup epochs (head-only training),
    then unfrozen at a low learning rate.

Usage:
    python -m cardiomegaly.training.train --view DV
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from cardiomegaly import provenance  # run provenance stored in metrics JSON

Image.MAX_IMAGE_PIXELS = None
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

GRADE_NORMAL = "No cardiomegaly"
GRADE_MILD = "Mild cardiomegaly"
GRADE_MODSEV = ("Moderate cardiomegaly", "Severe cardiomegaly")


class RadiographDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df["filepath"].tolist()
        self.labels = df["label_int"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # X-rays: load as grayscale then replicate to 3 channels for the
        # ImageNet-pretrained backbone.
        img = Image.open(self.paths[idx]).convert("L").convert("RGB")
        img = self.transform(img)
        return img, self.labels[idx]


class PadToSquare:
    """Letterbox onto a square canvas (centered, black bars) before resizing,
    so the resize step scales both axes by the same factor instead of
    stretching. Plain Resize((size, size)) distorts width/height proportions
    -- a real risk here since cardiomegaly grading is proportion-based
    (heart-to-chest size), not just texture.
    """
    def __call__(self, img):
        w, h = img.size
        if w == h:
            return img
        side = max(w, h)
        canvas = Image.new(img.mode, (side, side), 0)
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        return canvas


def build_transforms(img_size, resize_mode="stretch", aug="light"):
    resize_steps = [transforms.Resize((img_size, img_size))] if resize_mode == "stretch" \
        else [PadToSquare(), transforms.Resize((img_size, img_size))]
    if aug == "medium":  # added 2026-11-07 for the high-res tuning: between light and strong
        aug_steps = [
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomAffine(degrees=10, translate=(0.03, 0.03), shear=3),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.2),
        ]
    elif aug == "strong":  # added 2026-11-06 for the B0 HP sweep; no flips (anatomy)
        aug_steps = [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomAffine(degrees=15, translate=(0.05, 0.05), shear=5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
        ]
    else:
        aug_steps = [
            transforms.RandomResizedCrop(img_size, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    train_tf = transforms.Compose(resize_steps + aug_steps + [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose(resize_steps + [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


class FeaturesHead(nn.Module):
    """Expose .features / .classifier for torchvision models that lack them
    (ResNet, Swin), so freeze/unfreeze and param groups work unchanged."""
    def __init__(self, features, classifier):
        super().__init__()
        self.features = features
        self.classifier = classifier

    def forward(self, x):
        return self.classifier(self.features(x))


BACKBONES = ["effnet_b0", "effnet_b3", "convnext_tiny", "convnext_small",
             "effnetv2_s", "densenet121", "resnet50", "swin_t"]


def build_model(backbone="effnet_b0"):
    if backbone == "effnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_feats = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_feats, 1)  # single logit
    elif backbone == "effnet_b3":
        model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
        in_feats = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_feats, 1)
    elif backbone == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_feats = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_feats, 1)
    elif backbone == "convnext_small":
        model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.IMAGENET1K_V1)
        in_feats = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_feats, 1)
    elif backbone == "effnetv2_s":
        model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        in_feats = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_feats, 1)
    elif backbone == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    elif backbone == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        model = FeaturesHead(
            nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool,
                          m.layer1, m.layer2, m.layer3, m.layer4, m.avgpool),
            nn.Sequential(nn.Flatten(1), nn.Linear(m.fc.in_features, 1)))
    elif backbone == "swin_t":
        m = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
        model = FeaturesHead(
            nn.Sequential(m.features, m.norm, m.permute, m.avgpool, m.flatten),
            nn.Linear(m.head.in_features, 1))
    else:
        raise ValueError(f"unknown backbone: {backbone}")
    return model


def build_embedder(backbone):
    """Pretrained backbone up to (and including) global pooling: image ->
    (B, F) embedding, matching what that backbone's own head would read.
    Used by train_joint.py for late (feature-level) fusion."""
    m = build_model(backbone)
    if backbone in ("effnet_b0", "effnet_b3", "effnetv2_s"):
        in_feats = m.classifier[1].in_features
        emb = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
    elif backbone in ("convnext_tiny", "convnext_small"):
        in_feats = m.classifier[2].in_features
        # ConvNeXt's head starts with a pretrained LayerNorm2d; keep it.
        emb = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1),
                            m.classifier[0], nn.Flatten(1))
    elif backbone == "densenet121":
        in_feats = m.classifier.in_features
        emb = nn.Sequential(m.features, nn.ReLU(inplace=True),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
    elif backbone == "resnet50":  # FeaturesHead.features ends with avgpool
        in_feats = m.classifier[1].in_features
        emb = nn.Sequential(m.features, nn.Flatten(1))
    elif backbone == "swin_t":    # FeaturesHead.features ends with flatten
        in_feats = m.classifier.in_features
        emb = m.features
    else:
        raise ValueError(f"unknown backbone: {backbone}")
    return emb, in_feats


def set_backbone_trainable(model, trainable):
    for p in model.features.parameters():
        p.requires_grad = trainable


class FocalLossWithLogits(nn.Module):
    """Binary focal loss (Lin et al. 2017): down-weights easy examples so
    training focuses on hard/subtle ones -- e.g. mild cardiomegaly, which
    the plain-BCE baseline's mean ensemble under-detects at a fixed
    threshold (see grade_analysis.py's dilution finding).
    """
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        ce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * ce * (1 - p_t) ** self.gamma).mean()


@torch.no_grad()
def predict(model, loader, device, criterion):
    """Run the model over a loader; return mean loss, probs, labels."""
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
    probs = 1 / (1 + np.exp(-logits))
    return float(np.mean(losses)), probs, labels


def summarize(probs, labels, threshold):
    preds = (probs >= threshold).astype(int)
    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")
    ap = average_precision_score(labels, probs) if len(set(labels)) > 1 else float("nan")
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    acc = (tp + tn) / len(labels)
    return {
        "auc": float(auc),
        "ap": float(ap),
        "acc": float(acc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "threshold": float(threshold),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def youden_threshold(probs, labels):
    """Threshold maximizing sensitivity + specificity - 1 on the given set."""
    thresholds = np.unique(probs)
    best_t, best_j = 0.5, -1.0
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    for t in thresholds:
        preds = probs >= t
        sens = (preds & (labels == 1)).sum() / max(n_pos, 1)
        spec = (~preds & (labels == 0)).sum() / max(n_neg, 1)
        j = sens + spec - 1
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def grade_breakdown(probs, labels, grades, threshold):
    """Subgroup AUCs and per-grade sensitivity on a set with known grades."""
    grades = np.asarray(grades)
    neg = labels == 0
    out = {}

    modsev = np.isin(grades, GRADE_MODSEV)
    mask = neg | modsev
    out["auc_modsev_vs_normal"] = float(roc_auc_score(labels[mask], probs[mask])) \
        if modsev.any() else float("nan")

    mild = grades == GRADE_MILD
    mask = neg | mild
    out["auc_mild_vs_normal"] = float(roc_auc_score(labels[mask], probs[mask])) \
        if mild.any() else float("nan")

    preds = probs >= threshold
    out["sensitivity_by_grade"] = {}
    for g in (GRADE_MILD,) + GRADE_MODSEV:
        m = grades == g
        out["sensitivity_by_grade"][g] = {
            "n": int(m.sum()),
            "sensitivity": float(preds[m].mean()) if m.any() else float("nan"),
        }
    out["n_by_grade"] = {g: int((grades == g).sum())
                         for g in (GRADE_NORMAL, GRADE_MILD) + GRADE_MODSEV}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, choices=["DV", "LeftLat", "RightLat"])
    ap.add_argument("--labels", default="labels_per_image.csv")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="backbone LR after unfreezing (head uses 5x this)")
    ap.add_argument("--head-lr", type=float, default=1e-3,
                    help="head LR during the frozen-backbone warmup")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--resize", choices=["stretch", "pad"], default="stretch",
                    help="stretch: Resize((size,size)) [distorts aspect ratio, "
                         "original behavior]; pad: letterbox onto a square "
                         "canvas first, preserving proportions")
    ap.add_argument("--splits", default="splits.csv",
                    help="patient-level fold assignment from make_splits.py")
    ap.add_argument("--fold", type=int, default=0,
                    help="test fold; val = (fold+1) %% 5, train = the rest")
    ap.add_argument("--positives", choices=["all", "modsev"], default="all",
                    help="modsev: positives are moderate+severe only; mild is "
                         "excluded from train/val and reported separately on test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outdir", default="runs")
    ap.add_argument("--backbone", choices=BACKBONES,
                    default="effnet_b0")
    ap.add_argument("--loss", choices=["bce", "focal"], default="bce")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--sampler", choices=["shuffle", "grade_balanced"], default="shuffle",
                    help="shuffle: standard random shuffling (grades appear at "
                         "natural frequency); grade_balanced: inverse-frequency "
                         "WeightedRandomSampler over the 4 grades, so mild/"
                         "moderate/severe/normal are seen roughly equally often "
                         "per epoch instead of mild being diluted by 4x more "
                         "normals and 2.6x more of its own class going unseen "
                         "relative to severe")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--aug", choices=["light", "medium", "strong"], default="light")
    ap.add_argument("--img-root", default=None,
                    help="read <img-root>/<filename stem>.png (pre-resized cache from make_img_cache.py) "
                         "instead of the original JPEG; default = originals (old behaviour)")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="EMA of weights (incl. BN buffers) from backbone unfreeze on; "
                         "val selection, checkpoint and test all use the EMA model. 0 = off")
    args = ap.parse_args()
    provenance.capture(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.labels)
    df = df[df["view"] == args.view].reset_index(drop=True)
    if args.img_root:
        df["filepath"] = [os.path.join(args.img_root, os.path.splitext(f)[0] + ".png") for f in df["filename"]]
        assert all(os.path.exists(f) for f in df["filepath"]), "missing cached image"

    # Patient-level folds: all studies (and views) of a patient share a fold.
    splits = pd.read_csv(args.splits)
    df = df.merge(splits[["uvh_id", "cv_fold"]], on="uvh_id", validate="m:1")
    val_fold = (args.fold + 1) % splits["cv_fold"].nunique()
    test_df = df[df["cv_fold"] == args.fold].reset_index(drop=True)
    val_df = df[df["cv_fold"] == val_fold].reset_index(drop=True)
    train_df = df[~df["cv_fold"].isin([args.fold, val_fold])].reset_index(drop=True)

    mild_test_df = None
    if args.positives == "modsev":
        for d in (train_df, val_df, test_df):
            d["label_int"] = d["grade"].isin(GRADE_MODSEV).astype(int)
        train_df = train_df[train_df["grade"] != GRADE_MILD].reset_index(drop=True)
        val_df = val_df[val_df["grade"] != GRADE_MILD].reset_index(drop=True)
        mild_test_df = test_df[test_df["grade"] == GRADE_MILD].reset_index(drop=True)
        test_df = test_df[test_df["grade"] != GRADE_MILD].reset_index(drop=True)

    print(f"[{args.view}] fold={args.fold} (val fold {val_fold})  "
          f"train={len(train_df)}  val={len(val_df)}  test={len(test_df)}  "
          f"pos_rate train={train_df['label_int'].mean():.3f} "
          f"val={val_df['label_int'].mean():.3f} "
          f"test={test_df['label_int'].mean():.3f}")

    train_tf, eval_tf = build_transforms(args.img_size, args.resize, args.aug)
    train_ds = RadiographDataset(train_df, train_tf)
    val_ds = RadiographDataset(val_df, eval_tf)
    test_ds = RadiographDataset(test_df, eval_tf)

    if args.sampler == "grade_balanced":
        grade_counts = train_df["grade"].value_counts()
        sample_weights = (1.0 / train_df["grade"].map(grade_counts)).values.copy()
        sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, num_samples=len(train_df), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=False)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.backbone).to(device)

    # Class imbalance: positive-class weight for BCE, or alpha for focal loss.
    n_pos = int(train_df["label_int"].sum())
    n_neg = len(train_df) - n_pos
    if args.loss == "focal":
        alpha = n_neg / len(train_df)  # upweight the minority (positive) class
        criterion = FocalLossWithLogits(alpha=alpha, gamma=args.focal_gamma)
    else:
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Phase 1: frozen backbone, train the head only.
    set_backbone_trainable(model, False)
    optimizer = torch.optim.AdamW(model.classifier.parameters(),
                                  lr=args.head_lr, weight_decay=args.weight_decay)
    scheduler = None
    scaler = torch.amp.GradScaler("cuda")

    best_auc = -1.0
    best_epoch = 0
    history = []
    epochs_since_best = 0
    ckpt_path = os.path.join(args.outdir, f"model_{args.view}.pt")
    ema = None

    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1:
            # Phase 2: unfreeze the backbone at a low LR.
            set_backbone_trainable(model, True)
            optimizer = torch.optim.AdamW([
                {"params": model.features.parameters(), "lr": args.lr},
                {"params": model.classifier.parameters(), "lr": args.lr * 5},
            ], weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - args.warmup_epochs)
            if args.ema_decay > 0:
                from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
                ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay),
                                    use_buffers=True)

        model.train()
        t0 = time.time()
        running = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.float().to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits = model(x).squeeze(1)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update_parameters(model)
            running += loss.item() * x.size(0)
        if scheduler is not None:
            scheduler.step()
        train_loss = running / len(train_ds)

        eval_model = ema.module if ema is not None else model
        val_loss, val_probs, val_labels = predict(eval_model, val_loader, device, criterion)
        val = summarize(val_probs, val_labels, 0.5)
        dt = time.time() - t0
        phase = "warmup" if epoch <= args.warmup_epochs else "finetune"
        print(f"[{args.view}] epoch {epoch:02d}/{args.epochs} ({phase})  "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_auc={val['auc']:.4f}  val_ap={val['ap']:.4f}  ({dt:.0f}s)")
        history.append({"epoch": epoch, "phase": phase,
                        "train_loss": train_loss, "val_loss": val_loss, **val})

        if val["auc"] > best_auc:
            best_auc = val["auc"]
            best_epoch = epoch
            epochs_since_best = 0
            torch.save({"model_state": eval_model.state_dict(),
                        "view": args.view, "args": vars(args),
                        "val_auc": best_auc, "epoch": epoch}, ckpt_path)
        else:
            epochs_since_best += 1
            if epochs_since_best >= args.patience:
                print(f"[{args.view}] early stop at epoch {epoch} "
                      f"(no val AUC improvement for {args.patience} epochs)")
                break

    # Final evaluation: best checkpoint, threshold chosen on val, test touched once.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])

    _, val_probs, val_labels = predict(model, val_loader, device, criterion)
    threshold = youden_threshold(val_probs, val_labels)
    val_final = summarize(val_probs, val_labels, threshold)

    test_loss, test_probs, test_labels = predict(model, test_loader, device, criterion)
    test_final = summarize(test_probs, test_labels, threshold)
    test_final["loss"] = test_loss
    test_final["by_grade"] = grade_breakdown(
        test_probs, test_labels, test_df["grade"].values, threshold)

    # modsev mode: mild cases were held out of train/val/test metrics entirely;
    # score them now to see where a mod+sev-trained model places the mild boundary.
    if mild_test_df is not None and len(mild_test_df):
        mild_loader = DataLoader(RadiographDataset(mild_test_df, eval_tf),
                                 batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)
        _, mild_probs, _ = predict(model, mild_loader, device, criterion)
        test_final["mild_holdout"] = {
            "n": len(mild_test_df),
            "mean_prob": float(mild_probs.mean()),
            "flag_rate_at_threshold": float((mild_probs >= threshold).mean()),
        }
        print(f"[{args.view}] TEST  mild holdout: n={len(mild_test_df)}  "
              f"mean_prob={mild_probs.mean():.3f}  "
              f"flagged={100 * (mild_probs >= threshold).mean():.1f}%")

    for split_name, sdf, sprobs in [("val", val_df, val_probs), ("test", test_df, test_probs)]:
        out = sdf[["uvh_id", "view", "filename", "grade", "label_int"]].copy()
        out["prob"] = sprobs
        out.to_csv(os.path.join(args.outdir, f"{split_name}_preds_{args.view}.csv"),
                   index=False)

    print(f"[{args.view}] DONE  best epoch {best_epoch} (val_auc={best_auc:.4f})  "
          f"threshold={threshold:.3f} (Youden on val)")
    print(f"[{args.view}] TEST  auc={test_final['auc']:.4f}  ap={test_final['ap']:.4f}  "
          f"sens={test_final['sensitivity']:.3f}  spec={test_final['specificity']:.3f}")
    bg = test_final["by_grade"]
    print(f"[{args.view}] TEST  auc mod+sev vs normal={bg['auc_modsev_vs_normal']:.4f}  "
          f"auc mild vs normal={bg['auc_mild_vs_normal']:.4f}")
    for g, s in bg["sensitivity_by_grade"].items():
        print(f"[{args.view}] TEST  sens[{g}] = {s['sensitivity']:.3f}  (n={s['n']})")

    metrics_path = os.path.join(args.outdir, f"metrics_{args.view}.json")
    with open(metrics_path, "w") as f:
        json.dump({"provenance": provenance.INFO, "view": args.view,
                   "fold": args.fold,
                   "positives": args.positives,
                   "backbone": args.backbone,
                   "loss": args.loss,
                   "resize": args.resize,
                   "img_root": args.img_root,
                   "sampler": args.sampler,
                   "weight_decay": args.weight_decay,
                   "lr": args.lr, "aug": args.aug, "ema_decay": args.ema_decay,
                   "best_epoch": best_epoch,
                   "val_auc_at_selection": best_auc,
                   "threshold_youden_val": threshold,
                   "val_final": val_final,
                   "test": test_final,
                   "history": history,
                   "n_train": len(train_df), "n_val": len(val_df),
                   "n_test": len(test_df)}, f, indent=2)
    print(f"[{args.view}] saved -> {ckpt_path}, {metrics_path}")


if __name__ == "__main__":
    main()
