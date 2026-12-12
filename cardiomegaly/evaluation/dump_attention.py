"""Re-dump per-study attention scores from a trained train_joint.py checkpoint
(used for the B0 gated-attention runs trained on 2026-10-05, before
train_joint.py wrote per-study scores). Same split/transform as training, so
the dumped `prob` must reproduce the stored test predictions (checked).

Usage: python -m cardiomegaly.evaluation.dump_attention --fold 0 [--fusion attention] [--device cuda:0]
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cardiomegaly.training.train import build_transforms
from cardiomegaly.training.train_joint import JointNet, MultiViewDataset, dump_attention, study_table

VIEWS = ["DV", "LeftLat", "RightLat"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--fusion", default="attention")
    ap.add_argument("--rundir", default=None, help="default runs/pl/fold{fold}")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    d = args.rundir or f"runs/pl/fold{args.fold}"
    tag = f"joint_{args.fusion}_" + "-".join(VIEWS)
    ckpt = torch.load(os.path.join(d, f"model_{tag}.pt"), map_location="cpu",
                      weights_only=True)
    a = ckpt["args"]
    df = study_table(a["labels"], a["splits"], VIEWS)
    val_fold = (args.fold + 1) % df["cv_fold"].nunique()
    _, eval_tf = build_transforms(a["img_size"])
    model = JointNet(len(VIEWS), fusion=args.fusion, fuse_stage=a.get("fuse_stage"),
                     backbone=a.get("backbone", "effnet_b0")).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    for split, fold in [("val", val_fold), ("test", args.fold)]:
        sdf = df[df["cv_fold"] == fold].reset_index(drop=True)
        loader = DataLoader(MultiViewDataset(sdf, VIEWS, eval_tf), batch_size=48,
                            shuffle=False, num_workers=16, pin_memory=True)
        w = dump_attention(model, loader, sdf, VIEWS, args.device, d, split, tag)
        new = pd.read_csv(os.path.join(d, f"{split}_attn_{tag}.csv"))
        old = pd.read_csv(os.path.join(d, f"{split}_preds_{tag}.csv"))
        dmax = np.abs(new["prob"].values - old["prob"].values).max()
        assert (new["uvh_id"].values == old["uvh_id"].values).all()
        print(f"fold {args.fold} {split}: n={len(sdf)} max|dprob| vs stored = {dmax:.4f} "
              + " ".join(f"{v}={x:.3f}" for v, x in w.items()))
        assert dmax < 5e-3, "dumped predictions do not reproduce the stored ones"


if __name__ == "__main__":
    main()
