"""Level 2: end-to-end metadata injection into the per-view B0 (2026-11-27).

Same recipe as the tuned paper B0 (train.py: warmup 3 frozen epochs, then full fine-tune, cosine, EMA,
early stop on val AUC), but the network also receives the study's categorical metadata
(meta_features.py, feature set 'all'; encodings fit on the train split).

--fusion
  none       control: identical architecture path without metadata (matched run-to-run noise)
  concat     head(cat[pooled image feature, metadata embedding])           (early/intermediate concat)
  film       metadata -> FiLM (1+gamma, beta) on the stage-5 feature map (112 ch) and on the pooled
             1280-d feature; zero-init = identity at start
  xattn      metadata query attends over the 7x7 spatial tokens; attended vector concat pooled -> head
  offset     logit = image head + MLP(metadata)  (end-to-end prior shift)
Metadata dropout: with p=--meta-drop the whole metadata vector of a training sample is set to 'unknown'.
Outputs as train.py: {val,test}_preds_<view>.csv, metrics_<view>.json, model_<view>.pt.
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

import cardiomegaly.data.meta_features as mf
from cardiomegaly.training.train import build_transforms, grade_breakdown, summarize, youden_threshold

FIELDS = mf.GROUPS["all"]


class MetaDataset(Dataset):
    def __init__(self, df, codes, transform):
        self.paths = df["filepath"].tolist()
        self.labels = df["label_int"].tolist()
        self.codes = torch.tensor(codes, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("L").convert("RGB")
        return self.transform(img), self.codes[i], self.labels[i]


class MetaEnc(nn.Module):
    def __init__(self, cards, d=8, out=64, drop=0.2):
        super().__init__()
        self.e = nn.ModuleList(nn.Embedding(c, d) for c in cards)
        self.mlp = nn.Sequential(nn.Linear(d * len(cards), out), nn.ReLU(), nn.Dropout(drop))

    def forward(self, xc):
        return self.mlp(torch.cat([e(xc[:, i]) for i, e in enumerate(self.e)], 1))


class MetaB0(nn.Module):
    """.features = pretrained backbone (low LR, frozen in warmup); .classifier = everything new."""

    def __init__(self, cards, fusion, mdim=64):
        super().__init__()
        b0 = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = b0.features
        self.fusion = fusion
        C = 1280
        head_in = C
        cl = {"drop": nn.Dropout(0.2)}
        if fusion != "none":
            cl["meta"] = MetaEnc(cards, out=mdim)
        if fusion == "concat":
            head_in = C + mdim
        elif fusion == "film":
            cl["film_mid"] = nn.Linear(mdim, 2 * 112)
            cl["film_out"] = nn.Linear(mdim, 2 * C)
            for k in ("film_mid", "film_out"):
                nn.init.zeros_(cl[k].weight)
                nn.init.zeros_(cl[k].bias)
        elif fusion == "xattn":
            cl["kv"] = nn.Linear(C, 128)
            cl["q"] = nn.Linear(mdim, 128)
            cl["att"] = nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True)
            head_in = C + 128
        elif fusion == "offset":
            cl["off"] = nn.Linear(mdim, 1)
            nn.init.zeros_(cl["off"].weight)
            nn.init.zeros_(cl["off"].bias)
        cl["head"] = nn.Linear(head_in, 1)
        self.classifier = nn.ModuleDict(cl)

    def forward(self, x, xc):
        c = self.classifier
        m = c["meta"](xc) if self.fusion != "none" else None
        for i, blk in enumerate(self.features):
            x = blk(x)
            if i == 5 and self.fusion == "film":
                g, b = c["film_mid"](m).chunk(2, 1)
                x = x * (1 + g[:, :, None, None]) + b[:, :, None, None]
        pooled = x.mean((2, 3))
        if self.fusion == "film":
            g, b = c["film_out"](m).chunk(2, 1)
            pooled = pooled * (1 + g) + b
        if self.fusion == "concat":
            h = torch.cat([pooled, m], 1)
        elif self.fusion == "xattn":
            tok = c["kv"](x.flatten(2).transpose(1, 2))
            a, _ = c["att"](c["q"](m).unsqueeze(1), tok, tok)
            h = torch.cat([pooled, a.squeeze(1)], 1)
        else:
            h = pooled
        out = c["head"](c["drop"](h)).squeeze(1)
        if self.fusion == "offset":
            out = out + c["off"](m).squeeze(1)
        return out


@torch.no_grad()
def predict(model, loader, device, criterion):
    model.eval()
    L, Z, Y = [], [], []
    for x, xc, y in loader:
        x, xc, y = x.to(device), xc.to(device), y.float().to(device)
        z = model(x, xc)
        L.append(criterion(z, y).item())
        Z.append(z.float().cpu())
        Y.append(y.cpu())
    z = torch.cat(Z).numpy()
    return float(np.mean(L)), 1 / (1 + np.exp(-z)), torch.cat(Y).numpy().astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, choices=["DV", "LeftLat", "RightLat"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--fusion", required=True, choices=["none", "concat", "film", "xattn", "offset"])
    ap.add_argument("--meta-drop", type=float, default=0.1)
    ap.add_argument("--labels", default="labels_per_image.csv")
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--aug", default="strong")
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    provenance.capture(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.labels)
    df = df[df["view"] == args.view].reset_index(drop=True)
    splits = pd.read_csv(args.splits)
    df = df.merge(splits[["uvh_id", "cv_fold"]], on="uvh_id", validate="m:1")
    meta = mf.study_meta()
    df = df.merge(meta, on="uvh_id", how="left", validate="m:1")
    val_fold = (args.fold + 1) % splits["cv_fold"].nunique()
    test_df = df[df["cv_fold"] == args.fold].reset_index(drop=True)
    val_df = df[df["cv_fold"] == val_fold].reset_index(drop=True)
    train_df = df[~df["cv_fold"].isin([args.fold, val_fold])].reset_index(drop=True)
    enc = mf.Encoder().fit(train_df)
    cards = enc.cards(FIELDS)
    print(f"[{args.view}] fold={args.fold} fusion={args.fusion} train={len(train_df)} val={len(val_df)} "
          f"test={len(test_df)} meta fields={len(FIELDS)} cards={cards}", flush=True)

    train_tf, eval_tf = build_transforms(args.img_size, "stretch", args.aug)
    mk = lambda d, tf: MetaDataset(d, enc.transform(d, FIELDS), tf)
    train_ds, val_ds, test_ds = mk(train_df, train_tf), mk(val_df, eval_tf), mk(test_df, eval_tf)
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)

    model = MetaB0(cards, args.fusion).to(device)
    n_pos = int(train_df["label_int"].sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(train_df) - n_pos) / n_pos], device=device))
    for p in model.features.parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
    scheduler, ema = None, None
    scaler = torch.amp.GradScaler("cuda")
    best_auc, best_epoch, since, history = -1.0, 0, 0, []
    ckpt_path = os.path.join(args.outdir, f"model_{args.view}.pt")

    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1:
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": model.features.parameters(), "lr": args.lr},
                {"params": model.classifier.parameters(), "lr": args.lr * 5},
            ], weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs)
            if args.ema_decay > 0:
                from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
                ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay), use_buffers=True)
        model.train()
        t0, running = time.time(), 0.0
        for x, xc, y in train_loader:
            x, xc, y = x.to(device, non_blocking=True), xc.to(device), y.float().to(device)
            if args.fusion != "none" and args.meta_drop > 0:
                xc = xc * (torch.rand(len(xc), 1, device=device) >= args.meta_drop).long()
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = criterion(model(x, xc), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update_parameters(model)
            running += loss.item() * x.size(0)
        if scheduler is not None:
            scheduler.step()
        eval_model = ema.module if ema is not None else model
        val_loss, vp, vy = predict(eval_model, val_loader, device, criterion)
        val = summarize(vp, vy, 0.5)
        print(f"[{args.view}] epoch {epoch:02d}/{args.epochs} train_loss={running / len(train_ds):.4f} "
              f"val_loss={val_loss:.4f} val_auc={val['auc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        history.append({"epoch": epoch, "train_loss": running / len(train_ds), "val_loss": val_loss, **val})
        if val["auc"] > best_auc:
            best_auc, best_epoch, since = val["auc"], epoch, 0
            torch.save({"model_state": eval_model.state_dict(), "args": vars(args), "cards": cards,
                        "val_auc": best_auc, "epoch": epoch}, ckpt_path)
        else:
            since += 1
            if since >= args.patience:
                print(f"[{args.view}] early stop at epoch {epoch}")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["model_state"])
    _, vp, vy = predict(model, val_loader, device, criterion)
    thr = youden_threshold(vp, vy)
    test_loss, tp, ty = predict(model, test_loader, device, criterion)
    test_final = summarize(tp, ty, thr)
    test_final["by_grade"] = grade_breakdown(tp, ty, test_df["grade"].values, thr)
    # metadata ablation on test: same model, metadata set to 'unknown' -> how much does it rely on it?
    if args.fusion != "none":
        blank = MetaDataset(test_df, np.zeros((len(test_df), len(FIELDS)), dtype=int), eval_tf)
        _, bp, _ = predict(model, DataLoader(blank, shuffle=False, **kw), device, criterion)
        test_final["auc_meta_blanked"] = float(summarize(bp, ty, thr)["auc"])
        pd.DataFrame({"uvh_id": test_df["uvh_id"], "label_int": ty, "prob": bp}) \
            .to_csv(os.path.join(args.outdir, f"test_preds_blank_{args.view}.csv"), index=False)
    for name, sdf, probs in [("val", val_df, vp), ("test", test_df, tp)]:
        out = sdf[["uvh_id", "view", "filename", "grade", "label_int"]].copy()
        out["prob"] = probs
        out.to_csv(os.path.join(args.outdir, f"{name}_preds_{args.view}.csv"), index=False)
    print(f"[{args.view}] DONE best epoch {best_epoch} (val_auc={best_auc:.4f}) threshold={thr:.3f}")
    print(f"[{args.view}] TEST auc={test_final['auc']:.4f}"
          + (f" meta_blanked={test_final['auc_meta_blanked']:.4f}" if "auc_meta_blanked" in test_final else ""))
    with open(os.path.join(args.outdir, f"metrics_{args.view}.json"), "w") as f:
        json.dump({"provenance": provenance.INFO, "view": args.view, "fold": args.fold, "fusion": args.fusion, "args": vars(args),
                   "best_epoch": best_epoch, "val_auc_at_selection": best_auc, "threshold_youden_val": thr,
                   "test": test_final, "history": history}, f, indent=2)


if __name__ == "__main__":
    main()
