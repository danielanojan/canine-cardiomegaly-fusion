"""Figures 1, 2 and 4 of the MIDL 2027 paper (Figure 3, Grad-CAM, is made by
`python -m cardiomegaly.explain.gradcam_paper`).

  figures/fig_schematic.pdf     Figure 1: fusion strategies compared
  figures/fig_contribution.pdf  Figure 2: permutation importance vs attention; DV attention across seeds
  figures/fig_mechanism.pdf     Figure 4: single-view vs mean-of-views AUC; averaging gain vs view-error correlation

Reads results/view_ablation.json, results/attention_hp.json and results/diversity_stats.json
(produced by reproduce/07_final_set.sh). Uses CMU Serif if installed (as in the paper), else DejaVu Serif.
Run from the repo root:  python scripts/make_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

TEXT, TEXT2, GRID = "black", "#666666", "#d9d9d9"  # TEXT2 only for lines, never text
VIEWC = {"DV": "#257de0", "LeftLat": "#f47230", "RightLat": "#00b894"}
# fusion depth is ordinal -> one blue ramp, light (early) to dark (late)
LEVEL = {"early": "#84b9f3", "mid": "#519ced", "feat": "#2370cd", "score": "#0e3d7e"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "font.size": 9, "axes.edgecolor": TEXT2, "text.color": TEXT, "legend.labelcolor": TEXT,
                     "axes.labelcolor": TEXT, "axes.titlecolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
W = 6.0  # inches = MIDL \textwidth (433.6pt); included at width=\linewidth so text prints at its nominal size
from matplotlib.font_manager import FontProperties
_CMU_BOLD = "/usr/share/fonts/truetype/cmu/cmunbx.ttf"  # matplotlib does not resolve CMU Serif Bold by weight
BOLD = FontProperties(fname=_CMU_BOLD) if os.path.exists(_CMU_BOLD) else FontProperties(family="serif", weight="bold")


# ------------------------------------------------------------------ schematic
def box(ax, x, y, w, h, text, fc, ec="#4d4d4d", fs=8.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
                                fc=fc, ec=ec, lw=0.6, ls=ls))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=TEXT)


def arr(ax, x1, y1, x2, y2, c="#4d4d4d", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=c, ls=ls, mutation_scale=5, shrinkA=0, shrinkB=0))


IMG, NET, FUS, OUTC, META = "#eeeeee", "#dbe9fb", "#fde3d6", "#d6f2ea", "#fff1cc"
fig, ax = plt.subplots(figsize=(W, 3.75))
ax.set_xlim(0, 4); ax.set_ylim(-0.03, 2.75); ax.axis("off")
titles = ["(a) Early", "(b) Intermediate", "(c) Late: features", "(d) Late: scores"]
for i, t in enumerate(titles):
    cx = 0.5 + i
    ax.text(cx, 2.68, t, ha="center", fontsize=9.0, color=TEXT, fontproperties=BOLD)
    xs = [cx - 0.31, cx, cx + 0.31]
    for x, v in zip(xs, ["DV", "LL", "RL"]):
        box(ax, x, 2.45, 0.28, 0.14, v, IMG)
    if i == 0:
        for x in xs: arr(ax, x, 2.38, cx, 2.22)
        box(ax, cx, 2.12, 0.8, 0.2, "views as channels\nor tiled", FUS, fs=7.5)
        arr(ax, cx, 2.03, cx, 1.9)
        box(ax, cx, 1.72, 0.8, 0.3, "one CNN", NET)
        arr(ax, cx, 1.57, cx, 1.45)
        box(ax, cx, 1.37, 0.3, 0.14, "p", OUTC)
    elif i == 1:
        for x in xs:
            arr(ax, x, 2.38, x, 2.3); box(ax, x, 2.17, 0.30, 0.26, "stages\n1..k", NET, fs=7.0)
            arr(ax, x, 2.05, cx, 1.93)
        box(ax, cx, 1.85, 0.8, 0.15, "concat maps", FUS)
        arr(ax, cx, 1.77, cx, 1.68)
        box(ax, cx, 1.58, 0.8, 0.18, "stages k+1..end", NET)
        arr(ax, cx, 1.49, cx, 1.44)
        box(ax, cx, 1.37, 0.3, 0.14, "p", OUTC)
    elif i == 2:
        for x in xs:
            arr(ax, x, 2.38, x, 2.3); box(ax, x, 2.12, 0.30, 0.34, "shared\nCNN,\npool", NET, fs=7.0)
            arr(ax, x, 1.95, cx, 1.83)
        box(ax, cx, 1.72, 0.84, 0.2, "concat / attention /\ntransformer / gate", FUS, fs=7.5)
        arr(ax, cx, 1.62, cx, 1.44)
        box(ax, cx, 1.37, 0.3, 0.14, "p", OUTC)
    else:
        for x in xs:
            arr(ax, x, 2.38, x, 2.3); box(ax, x, 2.12, 0.30, 0.34, "own\nCNN\n$\\to p_v$", NET, fs=7.0)
            arr(ax, x, 1.95, cx, 1.83)
        box(ax, cx, 1.72, 0.84, 0.2, "mean (reference) /\nstacking / evidential", FUS, fs=7.5)
        arr(ax, cx, 1.62, cx, 1.44)
        box(ax, cx, 1.37, 0.3, 0.14, "p", OUTC)
# metadata panels
ax.text(1.0, 1.12, "(e) Metadata, level 1: score level", ha="center", fontsize=9.0, fontproperties=BOLD, color=TEXT)
ax.text(3.0, 1.12, "(f) Metadata, level 2: end-to-end", ha="center", fontsize=9.0, fontproperties=BOLD, color=TEXT)
# (e)
for x, v in zip([0.45, 0.75, 1.05], ["DV", "LL", "RL"]):
    box(ax, x, 0.92, 0.26, 0.14, v, IMG); arr(ax, x, 0.85, x, 0.77)
    box(ax, x, 0.62, 0.29, 0.28, "frozen\nCNN\nlogit", NET, fs=7.0); arr(ax, x, 0.48, 0.9, 0.36)
box(ax, 1.55, 0.62, 0.42, 0.28, "metadata\n(16 fields)", META)
arr(ax, 1.55, 0.48, 1.0, 0.36, c="#b07d00")
box(ax, 0.95, 0.27, 1.1, 0.17, "linear / neural / tree head", FUS)
arr(ax, 0.95, 0.185, 0.95, 0.1)
box(ax, 0.95, 0.04, 0.3, 0.1, "p", OUTC)
# (f)
box(ax, 2.45, 0.92, 0.28, 0.14, "view", IMG); arr(ax, 2.45, 0.85, 2.45, 0.76)
box(ax, 2.45, 0.55, 0.4, 0.4, "CNN\nstages\n1..7", NET)
arr(ax, 2.45, 0.35, 2.45, 0.28)
box(ax, 2.45, 0.22, 0.5, 0.11, "pool + head", NET, fs=7.5)
arr(ax, 2.45, 0.165, 2.45, 0.1)
box(ax, 2.45, 0.04, 0.62, 0.1, "$p_v$, then mean", OUTC, fs=7.5)
box(ax, 3.55, 0.92, 0.84, 0.14, "metadata", META, fs=7.5); arr(ax, 3.55, 0.85, 3.55, 0.79)
box(ax, 3.55, 0.72, 0.84, 0.14, "embedding (64-d)", META, fs=7.5)
ax.plot([3.55, 3.55], [0.65, 0.22], color="#b07d00", lw=0.6, ls="--")
arr(ax, 3.55, 0.55, 2.66, 0.55, c="#b07d00", ls="--")
arr(ax, 3.55, 0.22, 2.71, 0.22, c="#b07d00", ls="--")
ax.text(3.08, 0.585, "FiLM / cross-attention", fontsize=7.0, color=TEXT, ha="center")
ax.text(3.13, 0.255, "concat / logit offset", fontsize=7.0, color=TEXT, ha="center")
fig.savefig(f"{OUT}/fig_schematic.pdf", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# ---------------------------------------------------------- view contribution
va = json.load(open(f"{RES}/view_ablation.json"))
sc = json.load(open(f"{RES}/attention_hp.json"))["seed_check"]
order = [("mean_of_views", "Mean of views"), ("concat", "Joint concat"), ("attention", "Gated attention"),
         ("xview", "Cross-view attn."), ("cls_tf", "CLS transformer"), ("bottleneck", "Fusion bottleneck")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.45), gridspec_kw={"width_ratios": [1.55, 1]})
for i, (k, lab) in enumerate(order):
    y = len(order) - 1 - i
    left = 0
    for v in ["DV", "LeftLat", "RightLat"]:
        s = va[k]["importance_share"][v]
        a1.barh(y, s, left=left, color=VIEWC[v], height=0.62, ec="white", lw=0.8)
        if s > 0.08:
            a1.text(left + s / 2, y, f"{s:.2f}", ha="center", va="center", fontsize=7.0, color=TEXT)
        left += s
    att = va[k].get("attention_intact")
    if att:
        a1.plot(att["DV"], y + 0.42, "v", color=TEXT, ms=4.0)
a1.set_yticks(range(len(order))); a1.set_yticklabels([o[1] for o in order][::-1], fontsize=8.5)
a1.set_xlim(0, 1); a1.set_xlabel("Share of permutation importance", fontsize=8.5)
a1.set_title("(a) Which views each model uses", fontsize=9.5, loc="left", color=TEXT)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
a1.legend(handles=[Patch(color=VIEWC["DV"], label="DV"), Patch(color=VIEWC["LeftLat"], label="LL"),
                   Patch(color=VIEWC["RightLat"], label="RL"),
                   Line2D([], [], marker="v", ls="", color=TEXT, ms=4.0, label="DV attention share")],
          fontsize=7.0, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.25), handlelength=1)
meth = [("attention", "Gated"), ("xview", "Cross-view"), ("cls_tf", "CLS-TF"), ("bottleneck", "Bottleneck")]
for i, (k, lab) in enumerate(meth):
    vals = [sc[k]["seeds"][s]["attention"]["DV"] for s in ["42", "1", "2", "3"]]
    a2.plot([i] * 4, vals, "o", color=VIEWC["DV"], ms=4.4, mec="white", mew=0.5)
    a2.plot([i, i], [min(vals), max(vals)], color=VIEWC["DV"], lw=1, alpha=0.6, zorder=0)
a2.axhline(1 / 3, color=TEXT2, ls=":", lw=0.6)
a2.text(0.5, 1 / 3 + 0.015, "uniform", fontsize=7.0, color=TEXT, ha="center")
a2.set_xticks(range(4)); a2.set_xticklabels([m[1] for m in meth], fontsize=8.0, rotation=20)
a2.set_ylim(-0.02, 0.7); a2.set_ylabel("DV attention share", fontsize=8.5)
a2.set_title("(b) Same fold, four seeds", fontsize=9.5, loc="left", color=TEXT)
a2.yaxis.grid(True, color=GRID, lw=0.4); a2.set_axisbelow(True)
fig.tight_layout(pad=0.2, w_pad=1.0)
fig.savefig(f"{OUT}/fig_contribution.pdf")
plt.close(fig)

# ------------------------------------------------------------------ mechanism
ds = json.load(open(f"{RES}/diversity_stats.json"))
conds = [("base_separate", "Separate (base)", "v"), ("base_cotrained", "Co-trained", "v"),
         ("base_mutual", "Mutual distil.", "v"),
         ("meta_none", "No-metadata control", "m"), ("meta_concat", "Meta: concat", "m"),
         ("meta_offset", "Meta: offset", "m"), ("meta_film", "Meta: FiLM", "m")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw={"width_ratios": [1.35, 1]})
for i, (k, lab, grp) in enumerate(conds):
    d = ds[k]
    a1.plot([i, i], [d["single_avg"], d["mean"]], color=GRID, lw=1.6, zorder=0)
    a1.plot(i, d["single_avg"], "o", color="#84b9f3", ms=5.2, mec="white", mew=0.5)
    a1.plot(i, d["mean"], "o", color="#0e3d7e", ms=5.2, mec="white", mew=0.5)
a1.axvline(2.5, color=TEXT2, lw=0.5, ls=":")
a1.text(1, 0.881, "views (base recipe)", ha="center", fontsize=8.0, color=TEXT)
a1.text(4.5, 0.881, "metadata (tuned recipe)", ha="center", fontsize=8.0, color=TEXT)
a1.set_xticks(range(len(conds))); a1.set_xticklabels([c[1] for c in conds], rotation=35, ha="right", fontsize=7.5)
a1.set_ylim(0.79, 0.886); a1.set_ylabel("Pooled test AUC", fontsize=8.5)
a1.set_title("(a) Views improve, the average does not", fontsize=9.5, loc="left", color=TEXT)
a1.yaxis.grid(True, color=GRID, lw=0.4); a1.set_axisbelow(True)
# (b) tuned recipe only (reviewer: plot within one recipe); base-recipe exception is described in the text
REC = {"tuned": [("meta_xattn", "Cross-attn."), ("tuned_separate", "Separate"), ("meta_none", "No-meta control"),
                 ("meta_concat", "concat, offset"), ("meta_offset", None), ("meta_film", "FiLM")]}
STY = {"base": ("o", "#257de0"), "tuned": ("s", "#f47230")}
OFF = {"base_separate": (0.0, -0.33, "center"), "base_cotrained": (0.0, 0.13, "center"), "base_mutual": (0.007, -0.05, "left"),
       "meta_xattn": (0.007, -0.05, "left"), "tuned_separate": (0.0, 0.14, "center"), "meta_none": (0.0, -0.33, "center"),
       "meta_concat": (0.0, 0.14, "center"), "meta_film": (0.0, -0.33, "center")}
for rec, items in REC.items():
    pts = sorted((ds[k]["corr_pos"], 100 * (ds[k]["mean"] - ds[k]["single_avg"])) for k, _ in items)
    a2.plot([x for x, _ in pts], [y for _, y in pts], color=STY[rec][1], lw=0.8, alpha=0.5, zorder=1)
    for k, lab in items:
        x, y = ds[k]["corr_pos"], 100 * (ds[k]["mean"] - ds[k]["single_avg"])
        a2.plot(x, y, STY[rec][0], color=STY[rec][1], ms=5.0, mec="white", mew=0.5, zorder=2)
        if lab:
            o = OFF[k]
            a2.text(x + o[0], y + o[1], lab, fontsize=7.0, color=TEXT, ha=o[2])
a2.set_xlabel("View-logit correlation among positives", fontsize=8.5)
a2.set_ylabel("Gain of averaging (AUC points)", fontsize=8.5)
a2.set_xlim(0.48, 0.73); a2.set_ylim(2.1, 5.3)
a2.set_title("(b) Averaging gain vs. correlation", fontsize=9.5, loc="left", color=TEXT)
a2.grid(True, color=GRID, lw=0.4); a2.set_axisbelow(True)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color="#84b9f3", ms=5.0, label="(a) average single view"),
                    Line2D([], [], marker="o", ls="", color="#0e3d7e", ms=5.0, label="(a) mean of views"),
                    Line2D([], [], marker="s", ls="", color="#f47230", ms=5.0, label="(b) tuned recipe")],
           fontsize=7.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(pad=0.2, w_pad=1.0, rect=[0, 0.11, 1, 1])
fig.savefig(f"{OUT}/fig_mechanism.pdf")
plt.close(fig)
print("figures written to", os.path.abspath(OUT))
