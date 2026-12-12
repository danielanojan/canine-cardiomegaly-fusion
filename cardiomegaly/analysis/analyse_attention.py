"""B0 attention-based view fusion: performance + what the attention does.

Methods (train_joint.py --fusion ..., all EfficientNet-B0, one shared backbone,
ImageNet init, 5 folds, runs/pl/fold{f}):
  attention   gated-attention MIL over the 3 pooled view vectors (Ilse 2018)
  xview       bidirectional spatial cross-view attention (van Tulder 2021)
  cls_tf      transformer + CLS over all 3x49 tokens (CheXFusion-style)
  bottleneck  8 fusion tokens cross-attending to all tokens (Perceiver/MBT-style)
Per-study scores come from {split}_attn_joint_{m}_DV-LeftLat-RightLat.csv
(train_joint.dump_attention; gated runs re-dumped by dump_attention.py).

What each method's per-view score means:
  attention   softmax weight of the view's pooled vector in the fused vector
  xview       share of the cross-view attention the view RECEIVES from the other
              two views' queries (row-normalised matrix also reported)
  cls_tf      CLS-token attention mass on the view's 49 tokens, last layer
  bottleneck  fusion-token attention mass on the view's 49 tokens, last round

Reported:
  1. pooled test AUC (dog-level bootstrap CI) and paired delta vs the B0 mean of
     separately trained views (the B0 model, 0.857) and vs the joint concat model
  2. mean per-view score, per fold (stability), by grade, by label, by whether
     the fused call is right (val-Youden threshold)
  3. concentration: normalised entropy (1 = uniform over views, 0 = one view)
  4. does attention follow the more RELIABLE view? Per study, the separately
     trained B0 single-view models give each view's correctness
     c_v = p_v if positive else 1 - p_v. Top-attended view == most-correct view
     (chance 1/3), and the within-study centred correlation of attention with
     c_v and with single-view confidence |logit p_v|
  5. agreement between methods on per-study DV / LeftLat scores
  6. figures -> $ATTN_OUT (default runs/attention_analysis)/

Usage: python -m cardiomegaly.analysis.analyse_attention -> $ATTN_OUT (default runs/attention_analysis)/attention_summary.json
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from cardiomegaly.evaluation.cv_summary import FOLDS
from cardiomegaly.evaluation.dog_level_stats import boot, clusters, load_b0, summarise
from cardiomegaly.fusion.ensemble import VIEWS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.environ.get("ATTN_OUT", "runs/attention_analysis")
TAGV = "DV-LeftLat-RightLat"
METHODS = {"attention": "Gated attention (Ilse 2018)",
           "xview": "Cross-view attention (van Tulder 2021)",
           "cls_tf": "CLS transformer (CheXFusion-style)",
           "bottleneck": "Fusion-token bottleneck"}
SHORT = {"attention": "Gated", "xview": "Cross-view", "cls_tf": "CLS transformer",
         "bottleneck": "Bottleneck"}
GRADES = ["No cardiomegaly", "Mild cardiomegaly", "Moderate cardiomegaly",
          "Severe cardiomegaly"]
# dataviz reference palette, first 3 categorical slots (validated all-pairs)
VCOL = {"DV": "#2a78d6", "LeftLat": "#eb6834", "RightLat": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
N_BOOT = 5000


def load_method(m, split="test"):
    rows = []
    for f in FOLDS:
        d = f"runs/pl/fold{f}"
        p = os.path.join(d, f"{split}_attn_joint_{m}_{TAGV}.csv")
        if not os.path.exists(p):
            return None
        a = pd.read_csv(p)
        a["fold"] = f
        meta = json.load(open(os.path.join(d, f"metrics_joint_{m}_{TAGV}.json")))
        a["thr"] = meta["threshold_youden_val"]
        a["val_auc"] = meta["val_auc_at_selection"]
        rows.append(a)
    return pd.concat(rows, ignore_index=True)


def norm_entropy(w):
    w = np.clip(w, 1e-12, 1)
    return -(w * np.log(w)).sum(1) / np.log(w.shape[1])


def centred_corr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    os.makedirs(OUT, exist_ok=True)
    b0 = load_b0("test")
    sp = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    b0 = b0.merge(sp, on="uvh_id")
    y = b0["label_int"].values
    groups = clusters(b0["uvh_id"], b0["patient"])
    pv = b0[[f"p_{v}" for v in VIEWS]].values
    correct_v = np.where(y[:, None] == 1, pv, 1 - pv)
    conf_v = np.abs(np.log(np.clip(pv, 1e-6, 1 - 1e-6) / np.clip(1 - pv, 1e-6, 1)))

    summary = {"n": int(len(b0)), "n_dogs": len(groups), "methods": {}}
    data = {}
    for m, label in METHODS.items():
        a = load_method(m)
        if a is None or len(a) != len(b0):
            print(f"{m}: incomplete, skipped")
            continue
        a = b0[["uvh_id"]].merge(a, on="uvh_id", how="left")
        assert a["prob"].notna().all() and (a["label_int"].values == y).all()
        data[m] = a
        w = a[[f"attn_{v}" for v in VIEWS]].values
        w = w / w.sum(1, keepdims=True)
        p = a["prob"].values
        auc = roc_auc_score(y, p)
        rec = {"label": label, "pooled_auc": float(auc)}
        rec["auc_ci95"] = summarise(auc, boot(lambda i: roc_auc_score(y[i], p[i]),
                                              len(y), groups, n_boot=N_BOOT, y=y))["ci95"]
        for ref, col in [("vs_mean_of_views", "p_mean"), ("vs_joint_concat",
                                                          "p_joint_DV-LeftLat-RightLat")]:
            r = b0[col].values
            d = roc_auc_score(y, p) - roc_auc_score(y, r)
            rec[ref] = summarise(d, boot(lambda i: roc_auc_score(y[i], p[i])
                                         - roc_auc_score(y[i], r[i]),
                                         len(y), groups, n_boot=N_BOOT, y=y))
        rec["val_auc_fold_mean"] = float(a.groupby("fold")["val_auc"].first().mean())
        rec["test_auc_per_fold"] = [float(roc_auc_score(g["label_int"], g["prob"]))
                                    for _, g in a.groupby("fold")]

        # 2. mean per-view score, overall / per fold / by grade / label / call
        rec["view_mean"] = dict(zip(VIEWS, w.mean(0).round(4).tolist()))
        rec["view_sd"] = dict(zip(VIEWS, w.std(0).round(4).tolist()))
        rec["view_per_fold"] = {int(f): dict(zip(VIEWS, w[a["fold"] == f].mean(0)
                                                 .round(4).tolist())) for f in FOLDS}
        rec["view_by_grade"] = {g: dict(zip(VIEWS, w[a["grade"] == g].mean(0)
                                            .round(4).tolist())) for g in GRADES}
        rec["view_by_label"] = {int(k): dict(zip(VIEWS, w[y == k].mean(0).round(4)
                                                 .tolist())) for k in (0, 1)}
        right = (p >= a["thr"].values).astype(int) == y
        rec["view_by_call"] = {k: dict(zip(VIEWS, w[mask].mean(0).round(4).tolist()))
                               for k, mask in [("correct", right), ("wrong", ~right)]}
        # 3. concentration
        h = norm_entropy(w)
        rec["entropy_norm_mean"] = float(h.mean())
        rec["frac_top_view_over_0.5"] = float((w.max(1) > 0.5).mean())
        rec["top_view_share"] = dict(zip(VIEWS, np.bincount(w.argmax(1), minlength=3)
                                         .astype(float) / len(w)))
        # 4. reliability / confidence
        rec["top_attended_is_most_correct"] = float((w.argmax(1)
                                                     == correct_v.argmax(1)).mean())
        rec["top_attended_is_most_correct_pos"] = float(
            (w.argmax(1) == correct_v.argmax(1))[y == 1].mean())
        rec["corr_attn_vs_view_correctness"] = centred_corr(w, correct_v)
        rec["corr_attn_vs_view_confidence"] = centred_corr(w, conf_v)
        if m == "xview":
            rec["xview_matrix"] = {vi: {vj: float(a[f"x_{vi}_to_{vj}"].mean())
                                        for vj in VIEWS if vj != vi} for vi in VIEWS}
        if m == "cls_tf":
            w1 = a[[f"attn_l1_{v}" for v in VIEWS]].values
            rec["view_mean_layer1"] = dict(zip(VIEWS, w1.mean(0).round(4).tolist()))
        if m == "bottleneck":
            # per fold: each latent's preferred view and how strongly
            spec = {}
            for f in FOLDS:
                g = a[a["fold"] == f]
                k = len([c for c in a.columns if c.startswith("lat") and c.endswith("_DV")])
                lv = np.stack([[g[f"lat{j}_{v}"].mean() for v in VIEWS] for j in range(k)])
                spec[int(f)] = [{"pref": VIEWS[int(r.argmax())], "share": float(r.max())}
                                for r in lv / lv.sum(1, keepdims=True)]
            rec["latent_specialisation"] = spec
        summary["methods"][m] = rec

    # 5. agreement between methods, per study
    agree = {}
    ms = list(data)
    for v in ("DV", "LeftLat"):
        agree[v] = {f"{a}|{b}": float(np.corrcoef(data[a][f"attn_{v}"],
                                                  data[b][f"attn_{v}"])[0, 1])
                    for i, a in enumerate(ms) for b in ms[i + 1:]}
    summary["method_agreement_pearson"] = agree
    json.dump(summary, open(f"{OUT}/attention_summary.json", "w"), indent=2)
    report(summary)
    figures(summary, data)
    print(f"\nsaved -> {OUT}/attention_summary.json + figures")


def report(s):
    print(f"\nB0 attention fusion, pooled test n={s['n']} ({s['n_dogs']} dogs); "
          f"CIs = dog-level bootstrap")
    print(f"{'method':40s} {'val':>6s} {'test AUC [95% CI]':>22s}  "
          f"{'vs mean of views (0.857)':>30s}  {'vs joint concat':>30s}")
    for m, r in s["methods"].items():
        f = lambda d: (f"{d['estimate']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]"
                       f" p={d['p_boot']:.3f}")
        print(f"{r['label']:40s} {r['val_auc_fold_mean']:6.3f} {r['pooled_auc']:7.3f} "
              f"[{r['auc_ci95'][0]:.3f},{r['auc_ci95'][1]:.3f}]  {f(r['vs_mean_of_views']):>30s}"
              f"  {f(r['vs_joint_concat']):>30s}")
    print(f"\n{'method':18s} {'DV':>6s} {'LLat':>6s} {'RLat':>6s}  {'entropy':>7s} "
          f"{'top>0.5':>7s}  {'top=most-correct':>16s}  {'r(correct)':>10s} {'r(conf)':>8s}")
    for m, r in s["methods"].items():
        vm = r["view_mean"]
        print(f"{SHORT[m]:18s} {vm['DV']:6.3f} {vm['LeftLat']:6.3f} {vm['RightLat']:6.3f}  "
              f"{r['entropy_norm_mean']:7.3f} {r['frac_top_view_over_0.5']:7.3f}  "
              f"{r['top_attended_is_most_correct']:16.3f}  "
              f"{r['corr_attn_vs_view_correctness']:+10.3f} "
              f"{r['corr_attn_vs_view_confidence']:+8.3f}")
    print("(entropy 1 = uniform; top=most-correct chance = 0.333)")
    for m, r in s["methods"].items():
        print(f"\n{SHORT[m]} per fold: " + "  ".join(
            f"f{f}:" + "/".join(f"{x:.2f}" for x in d.values())
            for f, d in r["view_per_fold"].items()) + "   (DV/LLat/RLat)")
        print(f"  by grade: " + "  ".join(
            f"{g.split()[0]}:" + "/".join(f"{x:.2f}" for x in d.values())
            for g, d in r["view_by_grade"].items()))
        print(f"  correct call: " + "/".join(f"{x:.2f}" for x in r["view_by_call"]["correct"].values())
              + "   wrong call: " + "/".join(f"{x:.2f}" for x in r["view_by_call"]["wrong"].values()))
        if "xview_matrix" in r:
            for vi, row in r["xview_matrix"].items():
                print(f"  {vi} queries -> " + "  ".join(f"{vj} {x:.3f}" for vj, x in row.items()))
        if "view_mean_layer1" in r:
            print("  layer-1 CLS: " + "/".join(f"{x:.2f}" for x in r["view_mean_layer1"].values()))
        if "latent_specialisation" in r:
            for f, l in r["latent_specialisation"].items():
                print(f"  fold {f} latents: " + " ".join(f"{x['pref'][:2]}{x['share']:.2f}"
                                                        for x in l))
    print("\nmethod agreement (Pearson, per-study score):")
    for v, d in s["method_agreement_pearson"].items():
        print(f"  {v}: " + "  ".join(f"{k} {x:+.2f}" for k, x in d.items()))


def figures(s, data):
    ms = list(s["methods"])
    # fig 1: mean per-view attention per method, with per-fold dots
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=200)
    bw = 0.26
    for j, v in enumerate(VIEWS):
        xs = np.arange(len(ms)) + (j - 1) * (bw + 0.02)
        vals = [s["methods"][m]["view_mean"][v] for m in ms]
        ax.bar(xs, vals, bw, color=VCOL[v], label=v, zorder=2)
        for x, m, val in zip(xs, ms, vals):
            pf = [d[v] for d in s["methods"][m]["view_per_fold"].values()]
            ax.scatter([x] * len(pf), pf, s=9, color=INK, alpha=0.55, zorder=3, lw=0)
            ax.text(x, max(val, max(pf)) + 0.015, f"{val:.2f}", ha="center",
                    va="bottom", fontsize=7.5, color=INK2)
    ax.axhline(1 / 3, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(len(ms) - 0.45, 1 / 3 + 0.01, "uniform 1/3", fontsize=7.5, color=INK2, ha="right")
    ax.set_xticks(np.arange(len(ms)))
    ax.set_xticklabels([SHORT[m] for m in ms], color=INK)
    ax.set_ylabel("mean attention share (test, n=2,148)", color=INK2, fontsize=9)
    ax.set_ylim(0, 0.75)
    ax.set_title("How much each attention fusion relies on each view (dots = 5 folds)",
                 fontsize=10.5, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_view_attention.png")
    plt.close(fig)

    # fig 2: attention by grade, small multiples
    fig, axs = plt.subplots(1, len(ms), figsize=(3.0 * len(ms), 3.3), dpi=200, sharey=True)
    for ax, m in zip(np.atleast_1d(axs), ms):
        bg = s["methods"][m]["view_by_grade"]
        for v in VIEWS:
            ys = [bg[g][v] for g in GRADES]
            ax.plot(range(4), ys, color=VCOL[v], lw=2, marker="o", ms=4, label=v)
            ax.text(3.12, ys[-1], v, color=INK2, fontsize=7, va="center")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["none", "mild", "mod", "sev"], fontsize=8)
        ax.set_title(SHORT[m], fontsize=9.5, color=INK, loc="left")
        ax.set_xlim(-0.2, 3.9)
        style(ax)
    np.atleast_1d(axs)[0].set_ylabel("mean attention share", color=INK2, fontsize=9)
    np.atleast_1d(axs)[0].legend(frameon=False, fontsize=7.5, loc="best")
    fig.suptitle("Attention per view by cardiomegaly grade", fontsize=10.5, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_attention_by_grade.png")
    plt.close(fig)

    # fig 3: cross-view matrix
    if "xview" in s["methods"]:
        xm = s["methods"]["xview"]["xview_matrix"]
        mat = np.full((3, 3), np.nan)
        for i, vi in enumerate(VIEWS):
            for j, vj in enumerate(VIEWS):
                if i != j:
                    mat[i, j] = xm[vi][vj]
        fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
        im = ax.imshow(mat, cmap="Blues", vmin=0.3, vmax=0.7)
        for i in range(3):
            for j in range(3):
                t = "—" if i == j else f"{mat[i, j]:.2f}"
                c = "#ffffff" if (i != j and mat[i, j] > 0.55) else INK
                ax.text(j, i, t, ha="center", va="center", fontsize=10, color=c)
        ax.set_xticks(range(3))
        ax.set_xticklabels(VIEWS, fontsize=8.5)
        ax.set_yticks(range(3))
        ax.set_yticklabels(VIEWS, fontsize=8.5)
        ax.set_xlabel("attended (key) view", fontsize=8.5, color=INK2)
        ax.set_ylabel("querying view", fontsize=8.5, color=INK2)
        ax.set_title("Cross-view attention: where each view looks", fontsize=10,
                     color=INK, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(f"{OUT}/fig3_xview_matrix.png")
        plt.close(fig)

    spatial_figures(s, data)


def load_spatial(m):
    ids, sp = [], []
    for f in FOLDS:
        z = np.load(f"runs/pl/fold{f}/test_attn_spatial_joint_{m}_{TAGV}.npz")
        ids.append(z["uvh_id"])
        sp.append(z["spatial"])
    return pd.Series(np.arange(sum(map(len, ids))), index=np.concatenate(ids)), \
        np.concatenate(sp)


def gray224(path):
    return np.asarray(Image.open(path).convert("L").resize((224, 224)), dtype=np.float32)


def spatial_figures(s, data):
    spm = [m for m in s["methods"] if m != "attention"]
    if not spm:
        return
    paths = pd.read_csv("labels_per_image.csv").pivot_table(
        index="uvh_id", columns="view", values="filepath", aggfunc="first")
    # mean spatial map per method x view, over a mean image of 200 test studies
    rng = np.random.default_rng(0)
    ids = data[spm[0]]["uvh_id"].values
    pick = rng.choice(ids, 200, replace=False)
    mean_img = {v: np.mean([gray224(paths.loc[i, v]) for i in pick], 0) for v in VIEWS}
    fig, axs = plt.subplots(len(spm), 3, figsize=(7.2, 2.5 * len(spm)), dpi=200)
    axs = np.atleast_2d(axs)
    for r, m in enumerate(spm):
        idx, sp = load_spatial(m)
        mean_map = sp.mean(0)  # (V, 49)
        for c, v in enumerate(VIEWS):
            ax = axs[r, c]
            hm = mean_map[c].reshape(7, 7) / mean_map[c].sum()
            ax.imshow(mean_img[v], cmap="gray")
            ax.imshow(np.kron(hm, np.ones((32, 32))), cmap="inferno", alpha=0.45)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(v, fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(SHORT[m], fontsize=8.5, color=INK)
    fig.suptitle("Mean spatial attention over all test studies (on a mean radiograph)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_mean_spatial_attention.png")
    plt.close(fig)

    # example studies: 2 severe true positives, 1 normal true negative, 1 missed positive
    ref = data[spm[0]]
    ex = []
    for g, want_pos, n in [("Severe cardiomegaly", True, 2), ("No cardiomegaly", False, 1)]:
        cand = ref[(ref["grade"] == g)]
        cand = cand.sort_values("prob", ascending=not want_pos)
        ex += cand["uvh_id"].head(n).tolist()
    miss = ref[(ref["label_int"] == 1) & (ref["prob"] < ref["thr"])].sort_values("prob")
    ex += miss["uvh_id"].head(1).tolist()
    for m in spm:
        idx, sp = load_spatial(m)
        d = data[m].set_index("uvh_id")
        fig, axs = plt.subplots(len(ex), 3, figsize=(7.2, 2.5 * len(ex)), dpi=200)
        for r, sid in enumerate(ex):
            mp = sp[idx[sid]]
            for c, v in enumerate(VIEWS):
                ax = axs[r, c]
                ax.imshow(gray224(paths.loc[sid, v]), cmap="gray")
                hm = mp[c].reshape(7, 7) / max(mp.max(), 1e-9)
                ax.imshow(np.kron(hm, np.ones((32, 32))), cmap="inferno", alpha=0.45,
                          vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{v}  share {d.loc[sid, f'attn_{v}']:.2f}", fontsize=7.5,
                             color=INK)
                if c == 0:
                    ax.set_ylabel(f"{d.loc[sid, 'grade'].split()[0]}\np={d.loc[sid, 'prob']:.2f}",
                                  fontsize=7.5, color=INK)
        fig.suptitle(f"{METHODS[m]}: per-study attention (shared colour scale per row)",
                     fontsize=9.5, color=INK, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(f"{OUT}/fig5_examples_{m}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
