"""Grad-CAM figure for the LNCS paper (tuned B0 paper model, held-out fold 0).

One row per study, three columns = the three independently trained per-view
models (DV / LeftLat / RightLat) on the SAME study. Rows: a confidently correct
normal, mild, moderate and severe study (correct on all three views), plus one
mild study missed by all three views (all p < 0.5).

Usage: python -m cardiomegaly.explain.gradcam_paper --out <pdf/png>
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# Computer Modern (CMU Serif) to match the LaTeX body font; all text black
for _f in ("cmunrm", "cmunbx", "cmunti"):
    if os.path.exists(f"/usr/share/fonts/truetype/cmu/{_f}.ttf"):
        fm.fontManager.addfont(f"/usr/share/fonts/truetype/cmu/{_f}.ttf")
plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "text.color": "black", "axes.labelcolor": "black", "axes.titlecolor": "black",
                     "pdf.fonttype": 42})
import numpy as np
import pandas as pd
import torch
from PIL import Image

from cardiomegaly.explain.gradcam import GradCAM
from cardiomegaly.training.train import build_model, build_transforms
from cardiomegaly.paths import IMAGES

VIEWS = ["DV", "LeftLat", "RightLat"]
VIEW_LABEL = {"DV": "DV", "LeftLat": "Left lateral", "RightLat": "Right lateral"}
RUN = "runs/pl/b0hp/lr3e-4_wd1e-2_strong_ema0.997/fold0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=RUN)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=1, choices=[1, 2],
                    help="1 = one column of studies (LNCS); 2 = two side-by-side blocks (MIDL 2027)")
    args = ap.parse_args()

    preds = {}
    for v in VIEWS:
        p = pd.read_csv(os.path.join(args.dir, f"test_preds_{v}.csv"))
        preds[v] = p.set_index("uvh_id")
    ids = sorted(set.intersection(*[set(p.index) for p in preds.values()]))
    wide = pd.DataFrame({v: preds[v].loc[ids, "prob"] for v in VIEWS})
    wide["grade"] = preds["DV"].loc[ids, "grade"]
    wide["pmin"] = wide[VIEWS].min(axis=1)
    wide["pmax"] = wide[VIEWS].max(axis=1)

    rows = []
    for grade, label in [("No cardiomegaly", "Normal"), ("Mild cardiomegaly", "Mild"),
                         ("Moderate cardiomegaly", "Moderate"), ("Severe cardiomegaly", "Severe")]:
        d = wide[wide.grade == grade]
        if label == "Normal":
            d = d[d.pmax < 0.5].sort_values("pmax")
        else:
            d = d[d.pmin >= 0.5].sort_values("pmin", ascending=False)
        rows.append((label, d.index[0]))
    miss = wide[(wide.grade == "Mild cardiomegaly") & (wide.pmax < 0.5)].sort_values("pmax", ascending=False)
    if len(miss):
        rows.append(("Mild, missed", miss.index[0]))

    models = {}
    for v in VIEWS:
        ck = torch.load(os.path.join(args.dir, f"model_{v}.pt"), map_location="cpu", weights_only=True)
        m = build_model()
        m.load_state_dict(ck["model_state"])
        m.eval()
        models[v] = (m, GradCAM(m))
    _, eval_tf = build_transforms(224)

    # --cols 2: studies split into two side-by-side blocks of 3 views (rows 1..k left, rest right)
    nblk = args.cols
    nrow = -(-len(rows) // nblk)
    if nblk == 1:
        fig, axes = plt.subplots(nrow, 3, figsize=(4.8, 1.62 * nrow), dpi=300, squeeze=False)
        slot = lambda r, c: axes[r][c]
    else:
        fig = plt.figure(figsize=(6.6, 1.03 * nrow + 0.2), dpi=300)  # tight bbox -> ~6 in = MIDL \textwidth
        gs = fig.add_gridspec(nrow, 3 * nblk + nblk - 1,
                              width_ratios=([1, 1, 1, 0.22] * nblk)[:-1], wspace=0.04, hspace=0.06)
        grid = {}
        slot = lambda r, c: grid.setdefault((r, c), fig.add_subplot(gs[r % nrow, (r // nrow) * 4 + c]))
    fs_t, fs_p, fs_c = (8, 6.5, 7) if nblk == 1 else (9.5, 8, 8.5)  # 2-block figure prints at ~1:1
    record = []
    for r, (label, uid) in enumerate(rows):
        for c, v in enumerate(VIEWS):
            ax = slot(r, c)
            fn = preds[v].loc[uid, "filename"]
            pil = Image.open(os.path.join(IMAGES, fn)).convert("L")
            disp = np.array(pil.resize((224, 224)))
            x = eval_tf(pil.convert("RGB")).unsqueeze(0)
            x.requires_grad_(True)
            cam, prob = models[v][1](x)
            cam_r = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.0
            ax.imshow(disp, cmap="gray")
            im = ax.imshow(cam_r, cmap="jet", alpha=0.40, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.text(4, 218, f"$p$={prob:.2f}", color="black", fontsize=fs_p,
                    bbox=dict(facecolor="white", alpha=0.8, pad=1.2, lw=0))
            if r % nrow == 0:
                ax.set_title(VIEW_LABEL[v], fontsize=fs_t, pad=3)
            if c == 0:
                ax.set_ylabel(label, fontsize=fs_t)
            record.append({"row": label, "view": v, "prob": round(prob, 4)})
    if nblk > 1 and len(rows) % nblk:
        # empty slot(s) in the last block: put a colour bar for the Grad-CAM scale there
        r0 = len(rows) - (nblk - 1) * nrow
        cax = fig.add_subplot(gs[r0:, 4 * (nblk - 1):4 * (nblk - 1) + 3])
        cax.axis("off")
        ins = cax.inset_axes([0.15, 0.55, 0.7, 0.12])
        cb = fig.colorbar(im, cax=ins, orientation="horizontal")
        cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"])
        cb.ax.tick_params(labelsize=fs_p, colors="black")
        cb.set_label("Grad-CAM activation (normalised)", fontsize=fs_c, color="black")
    if nblk == 1:
        fig.tight_layout(pad=0.3, h_pad=0.25, w_pad=0.2)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    with open(os.path.splitext(args.out)[0] + "_cases.json", "w") as f:
        json.dump({"run": args.dir, "cases": record,
                   "n_missed_mild_fold0": int(len(miss))}, f, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
