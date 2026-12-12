"""Seed check of the B0 paper recipe + high-res multi-backbone tuning (2026-11-08).
Each backbone is evaluated ON ITS OWN (3 per-view models of ONE backbone, mean of views). No cross-backbone mixing.

Seed check (stage S): B0 ref recipe (lr3e-4 wd1e-2 strong EMA0.997, patience 6, 224) seeds 1,2 x {JPEG, cache}
  -> runs/pl/seedcheck/{jpeg,cache}_s{seed}/fold*; seed 42 = runs/pl/b0hp/<REF> (jpeg) and runs/pl/hires/res224 (cache).
Backbones (stage A): 7 non-B0 backbones x res {224,384} x lr {3e-5,1e-4,3e-4}, strong aug, wd1e-2, EMA0.997,
  img_cache640, epochs 60, patience 10 -> runs/pl/bbhires/<bb>__r<R>_lr<lr>_<aug>/fold*
Stage B: top-3 backbones (by val-best stage-A cell): at that (res, lr): aug medium, aug light, res 512 (strong).
Stage C: overall val-best non-B0 config, seeds 1,2 (suffix _s1/_s2).
Selection always on val (mean over folds of the 3-view-mean val AUC); test = pooled 5-fold, dog-level bootstrap.
Usage: --select-top3 | --select-winner | --seedcheck | (none: full -> runs/pl/bbhires/bbhires.json)"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import cardiomegaly.analysis.analyse_b0hp as A
from cardiomegaly.evaluation.dog_level_stats import boot, clusters, summarise
from cardiomegaly.fusion.ensemble import VIEWS

ROOT = "runs/pl/bbhires"
BBS = ["effnet_b3", "convnext_tiny", "convnext_small", "effnetv2_s", "densenet121", "resnet50", "swin_t"]
RES_A, LRS_A = ["224", "384"], ["3e-5", "1e-4", "3e-4"]
REF = "lr3e-4_wd1e-2_strong_ema0.997"
B0 = {"b0_ref224_jpeg": f"runs/pl/b0hp/{REF}", "b0_cache224_p6": "runs/pl/hires/res224",
      "b0_r224_p10": "runs/pl/hirestune/r224_lr3e-4_strong_wd1e-2_ema0.997",
      "b0_r384_p10": "runs/pl/hirestune/r384_lr3e-4_strong_wd1e-2_ema0.997",
      "b0_r384_medium_valbest": "runs/pl/hirestune/r384_lr3e-4_medium_wd1e-2_ema0.997"}
SEEDS = {"jpeg": [B0["b0_ref224_jpeg"]] + [f"runs/pl/seedcheck/jpeg_s{s}" for s in (1, 2)],
         "cache": [B0["b0_cache224_p6"]] + [f"runs/pl/seedcheck/cache_s{s}" for s in (1, 2)]}

def cfg_dir(c, f):
    if c == "baseline": return f"runs/pl/fold{f}"
    if c in B0: return f"{B0[c]}/fold{f}"
    if c.startswith("runs/"): return f"{c}/fold{f}"
    return f"{ROOT}/{c}/fold{f}"
A.cfg_dir = cfg_dir
name = lambda bb, r, lr, aug="strong": f"{bb}__r{r}_lr{lr}_{aug}"
def parse(c):
    bb, rest = c.split("__"); p = rest.split("_")
    return bb, p[0][1:], p[1][2:], p[2], (p[3][1:] if len(p) > 3 else None)
stage_a = lambda bb: [name(bb, r, lr) for r in RES_A for lr in LRS_A]
def stage_b(bb, r, lr): return [name(bb, r, lr, "medium"), name(bb, r, lr, "light"), name(bb, "512", lr)]
done = lambda cs: [c for c in cs if A.complete(c)]
vbest = lambda cs: max(done(cs), key=lambda c: A.val_score(c)[0]) if done(cs) else None

def top3():
    best = {bb: vbest(stage_a(bb)) for bb in BBS}
    best = {bb: c for bb, c in best.items() if c}
    return sorted(best.values(), key=lambda c: -A.val_score(c)[0])[:3]

def all_nonb0():
    cs = []
    for bb in BBS:
        cs += stage_a(bb)
    for c in top3():
        bb, r, lr, _, _ = parse(c); cs += stage_b(bb, r, lr)
    return done(cs)

SP = None
def evaluate(c, refs):
    t = A.load(c, "test").merge(SP, on="uvh_id")
    for k, q in refs.items(): t = t.merge(q.rename(columns={"mean": k}), on="uvh_id")
    y, p = t["label_int"].values, t["mean"].values
    g = clusters(t["uvh_id"], t["patient"]); auc = roc_auc_score(y, p)
    out = {"val_mean_auc": A.val_score(c)[0], "test_mean_auc": summarise(auc, boot(lambda i: roc_auc_score(y[i], p[i]), len(y), g, n_boot=A.N_BOOT, y=y)),
           "test_view_auc": {k: float(roc_auc_score(y, t[k])) for k in VIEWS}, "median_best_epoch": A.epochs(c)}
    for k in refs:
        q = t[k].values
        out[f"delta_vs_{k}"] = summarise(auc - roc_auc_score(y, q), boot(lambda i: roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], q[i]), len(y), g, n_boot=A.N_BOOT, y=y))
    return out

def line(c, r, refs):
    s = f"{c:42s} val {r['val_mean_auc']:.4f}  test {r['test_mean_auc']['estimate']:.4f} [{r['test_mean_auc']['ci95'][0]:.3f},{r['test_mean_auc']['ci95'][1]:.3f}]"
    for k in refs: s += f"  vs {k} {r[f'delta_vs_{k}']['estimate']:+.4f} p={r[f'delta_vs_{k}']['p_boot']:.3f}"
    return s + "  views " + "/".join(f"{r['test_view_auc'][k]:.3f}" for k in VIEWS) + f"  ep {r['median_best_epoch']:.0f}"

def seedcheck():
    refs = {"baseline": A.load("baseline", "test")[["uvh_id", "mean"]]}
    res, rows = {}, []
    for kind, dirs in SEEDS.items():
        for d in dirs:
            if not A.complete(d): rows.append(f"{d} incomplete"); continue
            res[d] = evaluate(d, refs); rows.append(f"[{kind}] " + line(d, res[d], refs))
    summ = {}
    for kind, dirs in SEEDS.items():
        a = [res[d]["test_mean_auc"]["estimate"] for d in dirs if d in res]
        if a: summ[kind] = {"n": len(a), "mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1)) if len(a) > 1 else None, "aucs": a}
    allv = [r["test_mean_auc"]["estimate"] for r in res.values()]
    summ["all6"] = {"n": len(allv), "mean": float(np.mean(allv)), "sd": float(np.std(allv, ddof=1)) if len(allv) > 1 else None}
    rows.append("\n" + json.dumps(summ, indent=1))
    json.dump({"runs": res, "summary": summ}, open(f"{ROOT}/seedcheck.json", "w"), indent=2)
    print("\n".join(rows))

def main():
    global SP
    ap = argparse.ArgumentParser()
    for k in ("--select-top3", "--select-winner", "--seedcheck"): ap.add_argument(k, action="store_true")
    a = ap.parse_args()
    if a.select_top3:
        for c in top3(): bb, r, lr, _, _ = parse(c); print(bb, r, lr)
        return
    if a.select_winner:
        w = vbest(all_nonb0()); bb, r, lr, aug, _ = parse(w); print(bb, r, lr, aug); return
    SP = pd.read_csv("splits.csv")[["uvh_id", "patient"]]
    if a.seedcheck: seedcheck(); return
    refs = {k: A.load(k, "test")[["uvh_id", "mean"]] for k in ["baseline", "b0_ref224_jpeg"]}
    res, rows = {}, []
    for c in list(B0):
        if A.complete(c): res[c] = evaluate(c, refs); rows.append(line(c, res[c], refs))
    rows.append("")
    for bb in BBS:
        for c in stage_a(bb):
            if A.complete(c): res[c] = evaluate(c, refs); rows.append(line(c, res[c], refs))
            else: rows.append(f"{c:42s} incomplete")
        rows.append("")
    t3 = top3(); rows.append("top-3 backbones (val): " + ", ".join(t3))
    for c in t3:
        bb, r, lr, _, _ = parse(c)
        for cb in stage_b(bb, r, lr):
            if A.complete(cb): res[cb] = evaluate(cb, refs); rows.append(line(cb, res[cb], refs))
            else: rows.append(f"{cb:42s} incomplete")
    w = vbest(all_nonb0())
    per_bb = {bb: vbest([c for c in all_nonb0() if c.startswith(bb + "__")]) for bb in BBS}
    rows.append("\nper-backbone val-best: " + json.dumps(per_bb, indent=1))
    rows.append(f"overall val-best non-B0: {w}")
    seeds = {}
    if w:
        for s in (1, 2):
            cs = f"{w}_s{s}"
            if A.complete(cs): res[cs] = evaluate(cs, refs); rows.append(line(cs, res[cs], refs))
        a = [res[x]["test_mean_auc"]["estimate"] for x in [w, f"{w}_s1", f"{w}_s2"] if x in res]
        seeds = {"cfg": w, "aucs": a, "mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1)) if len(a) > 1 else None}
        rows.append("winner seeds: " + json.dumps(seeds))
    sc = json.load(open(f"{ROOT}/seedcheck.json"))["summary"] if os.path.exists(f"{ROOT}/seedcheck.json") else None
    if sc: rows.append("B0 ref recipe seed check: " + json.dumps(sc))
    json.dump({"configs": res, "top3": t3, "per_backbone_val_best": per_bb, "winner": w, "winner_seeds": seeds, "b0_seedcheck": sc},
              open(f"{ROOT}/bbhires.json", "w"), indent=2)
    print("\n".join(rows))

if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True); main()
