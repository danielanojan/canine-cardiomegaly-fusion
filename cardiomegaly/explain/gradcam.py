"""Grad-CAM saliency for a single-view cardiomegaly model.

Shows where the network looks, on held-out test cases, across all severities
plus normals. Grad-CAM is taken on the final EfficientNet feature map (1280ch,
7x7) w.r.t. the single cardiomegaly logit, upsampled and overlaid on the image.

Cases are picked from the fold's test split (never seen in training): the most
confidently-correct examples per grade, so the heatmap reflects a decision the
model actually commits to.

Usage: python -m cardiomegaly.explain.gradcam --view LeftLat --dir runs/pl/fold0 --n 3
Output: runs/deck_charts/gradcam_<view>.png  (+ per-panel PNGs)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from cardiomegaly.training.train import build_model, build_transforms, IMAGENET_MEAN, IMAGENET_STD
from cardiomegaly.paths import IMAGES

GRADES = [("No cardiomegaly", "Normal", 0),
          ("Mild cardiomegaly", "Mild", 1),
          ("Moderate cardiomegaly", "Moderate", 1),
          ("Severe cardiomegaly", "Severe", 1)]


class GradCAM:
    """Hooks the last feature block; returns a [0,1] CAM for the logit."""

    def __init__(self, model):
        self.model = model
        self.acts = None
        self.grads = None
        target = model.features[-1]  # final conv block output
        target.register_forward_hook(self._fwd)
        target.register_full_backward_hook(self._bwd)

    def _fwd(self, m, i, o):
        self.acts = o.detach()

    def _bwd(self, m, gi, go):
        self.grads = go[0].detach()

    def __call__(self, x):
        self.model.zero_grad()
        logit = self.model(x).squeeze()
        logit.backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)      # (1,C,1,1)
        cam = torch.relu((weights * self.acts).sum(dim=1)).squeeze(0)  # (h,w)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), torch.sigmoid(logit).item()


def pick_cases(preds, grade, is_pos, n):
    d = preds[preds["grade"] == grade].copy()
    # confidently correct: high prob for positives, low prob for normals
    d = d.sort_values("prob", ascending=not is_pos)
    if is_pos:
        d = d[d["prob"] >= 0.5]
    else:
        d = d[d["prob"] < 0.5]
    return d.head(n)


def overlay(ax, img_gray, cam, title):
    ax.imshow(img_gray, cmap="gray")
    cam_r = np.array(Image.fromarray((cam * 255).astype(np.uint8))
                     .resize(img_gray.shape[::-1], Image.BILINEAR)) / 255.0
    ax.imshow(cam_r, cmap="jet", alpha=0.42)
    ax.set_title(title, fontsize=8.5, color="#0E1418")
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="LeftLat")
    ap.add_argument("--dir", default="runs/pl/fold0")
    ap.add_argument("--n", type=int, default=3, help="cases per grade")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = args.device
    ckpt = torch.load(os.path.join(args.dir, f"model_{args.view}.pt"),
                      map_location=device, weights_only=True)
    model = build_model().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    cam_engine = GradCAM(model)

    _, eval_tf = build_transforms(args.img_size)
    preds = pd.read_csv(os.path.join(args.dir, f"test_preds_{args.view}.csv"))
    if "filepath" not in preds.columns:
        preds["filepath"] = preds["filename"].map(lambda f: os.path.join(IMAGES, f))

    rows = []
    for grade, label, is_pos in GRADES:
        rows.append((label, pick_cases(preds, grade, is_pos, args.n)))

    # Each case is a raw|overlay pair, so 2*n columns.
    ncol = 2 * args.n
    fig, axes = plt.subplots(len(rows), ncol,
                             figsize=(ncol * 1.75, len(rows) * 1.95), dpi=200)
    for r, (label, cases) in enumerate(rows):
        for c in range(args.n):
            ax_raw, ax_ov = axes[r][2 * c], axes[r][2 * c + 1]
            if c >= len(cases):
                ax_raw.axis("off"); ax_ov.axis("off")
                continue
            row = cases.iloc[c]
            pil = Image.open(row["filepath"]).convert("L")
            disp = np.array(pil.resize((args.img_size, args.img_size)))
            x = eval_tf(pil.convert("RGB")).unsqueeze(0).to(device)
            x.requires_grad_(True)
            cam, prob = cam_engine(x)
            ax_raw.imshow(disp, cmap="gray"); ax_raw.axis("off")
            overlay(ax_ov, disp, cam, f"p={prob:.2f}")
            if r == 0:
                ax_raw.set_title("Raw", fontsize=8.5, color="#63717E")
                ax_ov.set_title(f"Grad-CAM  p={prob:.2f}", fontsize=8.5,
                                color="#0E1418")
        # row label on the first raw panel
        axes[r][0].axis("on")
        axes[r][0].set_xticks([]); axes[r][0].set_yticks([])
        for sp in axes[r][0].spines.values():
            sp.set_visible(False)
        axes[r][0].set_ylabel(label, fontsize=10, color="#0E1418")

    fig.suptitle(f"Grad-CAM — {args.view} model (held-out test cases)",
                 fontsize=11, color="#0E1418", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = args.out or os.path.join("runs/deck_charts", f"gradcam_{args.view}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, transparent=False, facecolor="white")
    plt.close(fig)
    print(f"saved -> {out}")
    for label, cases in rows:
        print(f"  {label}: {list(cases['filename'])}")


if __name__ == "__main__":
    main()
