"""Out-of-fold per-view predictions on the TRAINING split, for reliability-supervised
fusion (train_rsf.py, proposal 1, 2026-11-06).

Outer fold f: test = f, val = (f+1)%5, train = the other three CV folds. For each of
those three train folds k ("held-out"), a single-view B0 is trained on the remaining two
train folds (early stopping on the outer val fold, exactly train.py's protocol otherwise)
and predicts fold k. Every training study thus gets a per-view logit from a model that
never saw it -- honest per-view predictions (and per-view errors) to train a fusion head
on, unlike the in-sample logits of the full per-view models (which are over-confident
on their own training data; see the GMU train-fit result).
Test/val are never touched here (val only for early stopping).

Output: runs/pl/rsf/fold{f}/oof_{view}_k{k}.csv (uvh_id, label_int, logit, prob) and
metrics_oof_{view}_k{k}.json. 3 views x 3 held-out x 5 outer folds = 45 runs.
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

from cardiomegaly.training.train import build_model, build_transforms, summarize
from cardiomegaly.training.train_joint import MultiViewDataset, study_table

ALL_VIEWS = ["DV", "LeftLat", "RightLat"]


@torch.no_grad()
def logits_of(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        out.append(model(x[:, 0].to(device)).squeeze(1).float().cpu())  # fp32, as train.py
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, choices=ALL_VIEWS)
    ap.add_argument("--fold", type=int, required=True, help="outer test fold")
    ap.add_argument("--heldout", type=int, required=True, help="train fold to predict")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    # added 2026-11-07 (OOF for the HP-sweep B0 config); defaults = old behaviour
    ap.add_argument("--aug", choices=["light", "strong"], default="light")
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--outroot", default="runs/pl/rsf")
    args = ap.parse_args()
    provenance.capture(args)
    f, k, view, device = args.fold, args.heldout, args.view, args.device
    df = study_table("labels_per_image.csv", "splits.csv", ALL_VIEWS)
    n_folds = df["cv_fold"].nunique()
    val_fold = (f + 1) % n_folds
    assert k not in (f, val_fold), "held-out fold must be a training fold"
    outdir = f"{args.outroot}/fold{f}"
    os.makedirs(outdir, exist_ok=True)
    tag = f"oof_{view}_k{k}"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tr = df[~df["cv_fold"].isin([f, val_fold, k])].reset_index(drop=True)
    va = df[df["cv_fold"] == val_fold].reset_index(drop=True)
    ho = df[df["cv_fold"] == k].reset_index(drop=True)
    train_tf, eval_tf = build_transforms(224, "stretch", args.aug)
    mk = lambda d, tf, sh: DataLoader(MultiViewDataset(d, [view], tf), batch_size=args.batch_size,
                                      shuffle=sh, num_workers=args.num_workers, pin_memory=True)
    L = {"train": mk(tr, train_tf, True), "val": mk(va, eval_tf, False), "ho": mk(ho, eval_tf, False)}
    print(f"[{tag}] outer fold {f}: train folds {sorted(tr.cv_fold.unique())} ({len(tr)}), "
          f"val {val_fold} ({len(va)}), held-out {k} ({len(ho)})", flush=True)

    model = build_model("effnet_b0").to(device)
    n_pos = int(tr["label_int"].sum())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(tr) - n_pos) / max(n_pos, 1)],
                                                        device=device))
    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=args.head_lr,
                            weight_decay=args.weight_decay)
    sched, scaler = None, torch.amp.GradScaler("cuda")
    best, best_ep, since, best_state = -1.0, 0, 0, None
    ema = None
    for ep in range(1, args.epochs + 1):
        if ep == args.warmup_epochs + 1:
            for p in model.features.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW([{"params": model.features.parameters(), "lr": args.lr},
                                     {"params": model.classifier.parameters(), "lr": args.lr * 5}],
                                    weight_decay=args.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs - args.warmup_epochs)
            if args.ema_decay > 0:  # as train.py: EMA of weights + BN buffers from unfreeze
                from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
                ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay),
                                    use_buffers=True)
        model.train()
        t0 = time.time()
        for x, y in L["train"]:
            x, y = x[:, 0].to(device, non_blocking=True), y.float().to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = crit(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update_parameters(model)
        if sched is not None:
            sched.step()
        em = ema.module if ema is not None else model
        auc = summarize(1 / (1 + np.exp(-logits_of(em, L["val"], device))),
                        va["label_int"].values, 0.5)["auc"]
        print(f"[{tag}] epoch {ep:02d} val_auc={auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if auc > best:
            best, best_ep, since = auc, ep, 0
            best_state = {a: b.detach().cpu().clone() for a, b in em.state_dict().items()}
        else:
            since += 1
            if since >= args.patience:
                break
    model.load_state_dict(best_state)
    z = logits_of(model, L["ho"], device)
    out = ho[["uvh_id", "label_int"]].copy()
    out["logit"], out["prob"] = z, 1 / (1 + np.exp(-z))
    out.to_csv(f"{outdir}/{tag}.csv", index=False)
    ho_auc = summarize(out["prob"].values, out["label_int"].values, 0.5)["auc"]
    json.dump({"provenance": provenance.INFO, "view": view, "fold": f, "heldout": k, "best_epoch": best_ep, "val_auc": best,
               "heldout_auc": ho_auc, "n_train": len(tr)}, open(f"{outdir}/metrics_{tag}.json", "w"),
              indent=2)
    print(f"[{tag}] DONE best epoch {best_ep} val_auc={best:.4f}  held-out AUC={ho_auc:.4f}", flush=True)


if __name__ == "__main__":
    main()
