"""Test-time view ablation for the B0 3-view models: how much does each VIEW matter?

A model-agnostic importance measure to set against the attention scores. For each
trained model and each view v, on every test fold:
  permute  view v is replaced by view v of another (random) test study, i.e. a
           real radiograph that carries no information about this dog
           (permutation importance; 3 repeats, results averaged)
  blank    view v is replaced by an all-zero normalised image (= the ImageNet
           mean colour), an obviously empty input
and the pooled test AUC drop vs the intact input is recorded (dog-level bootstrap
CI on repeat 0). For the attention models the mean per-view attention share is
also recorded under each condition: does attention move away from a view that
has been made useless?

Models: gated / xview / cls_tf / bottleneck (train_joint.py, runs/pl/fold{f}),
the joint concat model, and the B0 mean of views (separately trained single-view
models, from their stored OOF predictions: permute = shuffle that view's
probability; blank = mean of the other two views).

Usage: python -m cardiomegaly.evaluation.view_ablation [--device cuda:1]
       -> $ATTN_OUT (default runs/attention_analysis)/view_ablation.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from cardiomegaly.evaluation.cv_summary import FOLDS
from cardiomegaly.evaluation.dog_level_stats import boot, clusters, load_b0, summarise
from cardiomegaly.fusion.ensemble import VIEWS
from cardiomegaly.training.train import IMAGENET_MEAN, IMAGENET_STD
from cardiomegaly.training.train_joint import JointNet, study_table

OUT = os.environ.get("ATTN_OUT", "runs/attention_analysis")
TAGV = "DV-LeftLat-RightLat"
MODELS = {"attention": "Gated", "xview": "Cross-view", "cls_tf": "CLS transformer",
          "bottleneck": "Bottleneck", "concat": "Joint concat"}
N_REP = 3


class RawViews(Dataset):
    """uint8 (V, 224, 224) per study, resized exactly as the eval transform does."""

    def __init__(self, df):
        self.paths = df[[f"filepath_{v}" for v in VIEWS]].values.tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return torch.stack([torch.from_numpy(np.asarray(
            Image.open(p).convert("L").convert("RGB").resize((224, 224), Image.BILINEAR)
        )[..., 0].copy()) for p in self.paths[i]])


def to_input(u8):  # (B, V, H, W) uint8 -> (B, V, 3, H, W) normalised
    x = u8.float().div(255).unsqueeze(2).expand(-1, -1, 3, -1, -1)
    m = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device).view(1, 1, 3, 1, 1)
    return (x - m) / s


@torch.no_grad()
def run(model, imgs, cond, view_i, perm, device, bs=48):
    probs, att = [], []
    for s in range(0, len(imgs), bs):
        idx = torch.arange(s, min(s + bs, len(imgs)))
        x = to_input(imgs[idx].to(device))
        if cond == "permute":
            x[:, view_i] = to_input(imgs[perm[idx]][:, view_i:view_i + 1].to(device))[:, 0]
        elif cond == "blank":
            x[:, view_i] = 0
        probs.append(torch.sigmoid(model(x).squeeze(1).float()).cpu())
        if getattr(model, "attn", None) is not None:
            att.append(model.attn.scores["view"].float().cpu())
    w = torch.cat(att).numpy() if att else None
    return torch.cat(probs).numpy(), w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    dev = args.device
    df = study_table("labels_per_image.csv", "splits.csv", VIEWS)
    # conditions: intact, (permute r, v), (blank, v)
    conds = [("intact", None, None)] + [("permute", v, r) for v in range(3)
                                        for r in range(N_REP)] + \
            [("blank", v, None) for v in range(3)]
    preds = {m: {c: [] for c in conds} for m in MODELS}
    atts = {m: {c: [] for c in conds} for m in MODELS}
    ids_all = []
    for f in FOLDS:
        tdf = df[df["cv_fold"] == f].reset_index(drop=True)
        ids_all.append(tdf["uvh_id"].values)
        imgs = torch.cat(list(DataLoader(RawViews(tdf), batch_size=32, num_workers=24)))
        rng = np.random.default_rng(1000 + f)
        perms = {(v, r): torch.from_numpy(rng.permutation(len(tdf)))
                 for v in range(3) for r in range(N_REP)}
        for m in MODELS:
            tag = f"joint_{TAGV}" if m == "concat" else f"joint_{m}_{TAGV}"
            ck = torch.load(f"runs/pl/fold{f}/model_{tag}.pt", map_location="cpu",
                            weights_only=True)
            model = JointNet(3, fusion=m).to(dev).eval()
            model.load_state_dict(ck["model_state"])
            for c in conds:
                cond, v, r = c
                p, w = run(model, imgs, cond, v, perms.get((v, r)), dev)
                preds[m][c].append(p)
                atts[m][c].append(w)
            print(f"fold {f} {m}: intact AUC {roc_auc_score(tdf['label_int'], preds[m][conds[0]][-1]):.4f}",
                  flush=True)
            del model
            torch.cuda.empty_cache()

    ids = np.concatenate(ids_all)
    b0 = load_b0("test").set_index("uvh_id").loc[ids].reset_index()
    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    b0 = b0.merge(sp, on="uvh_id")
    y = b0["label_int"].values
    groups = clusters(b0["uvh_id"], b0["patient"])
    pv = b0[[f"p_{v}" for v in VIEWS]].values
    # mean of views: same conditions from the stored single-view probabilities
    preds["mean_of_views"] = {}
    fold_of = b0["fold"].values
    for c in conds:
        cond, v, r = c
        q = pv.copy()
        if cond == "permute":
            for f in FOLDS:
                ix = np.where(fold_of == f)[0]
                perm = np.random.default_rng(1000 + f)
                # same permutations as the image models: regenerate in order
                pm = {(vv, rr): perm.permutation(len(ix)) for vv in range(3)
                      for rr in range(N_REP)}[(v, r)]
                q[ix, v] = pv[ix[pm], v]
            preds["mean_of_views"][c] = q.mean(1)
        elif cond == "blank":
            preds["mean_of_views"][c] = np.delete(q, v, axis=1).mean(1)
        else:
            preds["mean_of_views"][c] = q.mean(1)
    for m in MODELS:
        preds[m] = {c: np.concatenate(p) for c, p in preds[m].items()}
        atts[m] = {c: (np.concatenate(a) if a[0] is not None else None)
                   for c, a in atts[m].items()}

    names = dict(MODELS, mean_of_views="Mean of views (B0)")
    out = {}
    print(f"\nAUC drop when a view is made useless (pooled n={len(y)}; "
          f"permute = mean of {N_REP} repeats, CI dog-level on repeat 0)")
    for m in names:
        P = preds[m]
        base = roc_auc_score(y, P[conds[0]])
        rec = {"label": names[m], "intact_auc": float(base), "permute": {}, "blank": {}}
        for vi, v in enumerate(VIEWS):
            drops = [base - roc_auc_score(y, P[("permute", vi, r)]) for r in range(N_REP)]
            p0, pb = P[("permute", vi, 0)], P[conds[0]]
            ci = summarise(drops[0], boot(lambda i: roc_auc_score(y[i], pb[i])
                                          - roc_auc_score(y[i], p0[i]),
                                          len(y), groups, n_boot=2000, y=y))
            rec["permute"][v] = {"drop": float(np.mean(drops)),
                                 "drop_rep_sd": float(np.std(drops)),
                                 "ci95_rep0": ci["ci95"]}
            rec["blank"][v] = {"drop": float(base - roc_auc_score(y, P[("blank", vi, None)]))}
        tot = sum(max(rec["permute"][v]["drop"], 0) for v in VIEWS)
        rec["importance_share"] = {v: max(rec["permute"][v]["drop"], 0) / tot
                                   for v in VIEWS}
        if m in atts and atts[m][conds[0]] is not None:
            A = atts[m]
            rec["attention_intact"] = dict(zip(VIEWS, A[conds[0]].mean(0).tolist()))
            rec["attention_when_view_permuted"] = {
                v: dict(zip(VIEWS, np.mean([A[("permute", vi, r)].mean(0)
                                            for r in range(N_REP)], 0).tolist()))
                for vi, v in enumerate(VIEWS)}
            rec["attention_when_view_blank"] = {
                v: dict(zip(VIEWS, A[("blank", vi, None)].mean(0).tolist()))
                for vi, v in enumerate(VIEWS)}
        out[m] = rec
        print(f"\n{names[m]}: intact {base:.3f}")
        for v in VIEWS:
            pr, bl = rec["permute"][v], rec["blank"][v]
            line = (f"  {v:8s} permute drop {pr['drop']:+.3f} (rep sd {pr['drop_rep_sd']:.3f}, "
                    f"CI [{pr['ci95_rep0'][0]:+.3f},{pr['ci95_rep0'][1]:+.3f}])  "
                    f"blank drop {bl['drop']:+.3f}  importance share "
                    f"{rec['importance_share'][v]:.2f}")
            if "attention_intact" in rec:
                line += (f"  | attn {rec['attention_intact'][v]:.2f} -> permuted "
                         f"{rec['attention_when_view_permuted'][v][v]:.2f}, blank "
                         f"{rec['attention_when_view_blank'][v][v]:.2f}")
            print(line)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/view_ablation.json", "w"), indent=2)
    print(f"\nsaved -> {OUT}/view_ablation.json")


if __name__ == "__main__":
    main()
