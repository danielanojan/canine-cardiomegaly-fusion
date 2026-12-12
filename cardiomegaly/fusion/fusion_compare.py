"""Unified early / mid / late fusion comparison on one fold.

Puts every way of combining the three views onto a single test set and a single
table, ordered by WHERE the views meet:

  single        one view alone (reference rows)
  early         views merged at the input      (train_joint.py --fusion early_*)
  mid           views merged as feature maps   (train_joint.py --fusion mid)
  late_feature  views pooled to vectors, then merged (concat/mean/max/attention)
  late_score    three independent models, probabilities merged (fusion.py rules)

Depth increases down the table, so the rows trace how performance varies with
how long the views are kept apart.

Every model row is read from the run that produced it, at its own
validation-selected threshold; every score-level rule is refit on validation
here. Test is only ever read. Each row gets a bootstrap CI and a PAIRED
bootstrap delta against the mean-probability ensemble, the current baseline.

Usage: python -m cardiomegaly.fusion.fusion_compare --dir runs/pl/fold0
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cardiomegaly.fusion.ensemble import VIEWS, load_aligned, with_pv
from cardiomegaly.fusion.fusion import build_fusers
from cardiomegaly.training.train import summarize, youden_threshold

N_BOOT = 2000
SEED = 42
BASELINE = "late_score: mean"

LEVEL_ORDER = {"single": 0, "early": 1, "mid": 2,
               "late_feature": 3, "late_score": 4}
# Fusion depth for display: where the views meet, as an EfficientNet stage.
# Input is 0; the pooled modes merge after the whole backbone (9 blocks).
LATE_FEATURE_DEPTH = 9


def boot(fn, labels, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(labels)
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(set(labels[idx])) < 2:
            continue
        vals.append(fn(idx))
    return (float(np.mean(vals)), float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5)))


def collect_joint_runs(dirpath, views, index):
    """Trained multi-view runs in `dirpath`, aligned to `index` (uvh_id order).

    Only runs over exactly `views` are returned — a different view set is a
    different experiment, not a different fusion depth.
    """
    rows = []
    for mf in sorted(glob.glob(os.path.join(dirpath, "metrics_joint_*.json"))):
        tag = os.path.basename(mf)[len("metrics_"):-len(".json")]
        pf = os.path.join(dirpath, f"test_preds_{tag}.csv")
        if not os.path.exists(pf):
            continue
        meta = json.load(open(mf))
        if list(meta.get("views", [])) != list(views):
            print(f"  (skipping {tag}: views={meta.get('views')})")
            continue
        fusion = meta.get("fusion") or "concat"  # legacy runs predate --fusion
        level = meta.get("fusion_level")
        if level is None:
            level = "mid" if fusion == "mid" else (
                "early" if fusion.startswith("early") else "late_feature")
        stage = meta.get("fuse_stage") if fusion == "mid" else (
            0 if level == "early" else LATE_FEATURE_DEPTH)

        preds = pd.read_csv(pf).set_index("uvh_id").reindex(index)
        if preds["prob"].isna().any():
            print(f"  (skipping {tag}: predictions do not cover the test set)")
            continue
        rows.append({
            "name": f"{level}: {fusion}" + (f" (stage {stage})" if fusion == "mid" else ""),
            "level": level, "depth": stage,
            "probs": preds["prob"].values,
            "threshold": meta["threshold_youden_val"],
            "val_auc": meta.get("val_auc_at_selection"),
            "best_epoch": meta.get("best_epoch"),
            "attention_weights": meta.get("attention_weights"),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/pl/fold0")
    ap.add_argument("--views", nargs="+", default=VIEWS)
    args = ap.parse_args()

    val = load_aligned(args.dir, "val")
    test = load_aligned(args.dir, "test")
    val_labels = val["label_int"].values
    labels = test["label_int"].values
    index = test["uvh_id"]
    print(f"{args.dir}: val={len(val)}  test={len(test)}  "
          f"test prevalence={labels.mean():.3f}\n")

    rows = []

    # --- single views (reference) -----------------------------------------
    for v in args.views:
        meta = json.load(open(os.path.join(args.dir, f"metrics_{v}.json")))
        rows.append({"name": f"single: {v}", "level": "single", "depth": -1,
                     "probs": test[f"prob_{v}"].values,
                     "threshold": meta["threshold_youden_val"],
                     "val_auc": meta.get("val_auc_at_selection"),
                     "best_epoch": meta.get("best_epoch")})

    # --- trained early / mid / late-feature models -------------------------
    rows += collect_joint_runs(args.dir, args.views, index)

    # --- score-level rules, all parameters fit on val ----------------------
    for name, (vscore, tscore) in build_fusers(val, test, val_labels).items():
        rows.append({"name": f"late_score: {name}", "level": "late_score",
                     "depth": LATE_FEATURE_DEPTH + 1, "probs": tscore,
                     "threshold": youden_threshold(vscore, val_labels),
                     "val_auc": roc_auc_score(val_labels, vscore)})

    rows.sort(key=lambda r: (LEVEL_ORDER[r["level"]], r["depth"], r["name"]))
    base = next(r for r in rows if r["name"] == BASELINE)["probs"]

    # --- score every row ---------------------------------------------------
    print(f"{'strategy':34s} {'val AUC':>7s} {'test AUC':>8s} {'95% CI':>16s} "
          f"{'delta vs mean':>22s} {'sens':>5s} {'spec':>5s} {'ppv':>5s} {'npv':>5s}")
    results = {}
    last_level = None
    for r in rows:
        if last_level is not None and r["level"] != last_level:
            print("-" * 122)
        last_level = r["level"]

        probs, thr = r["probs"], r["threshold"]
        auc = roc_auc_score(labels, probs)
        _, lo, hi = boot(lambda i: roc_auc_score(labels[i], probs[i]), labels)
        m = with_pv(summarize(probs, labels, thr))

        if r["name"] == BASELINE:
            dstr, delta = "  (baseline)", None
        else:
            dm, dlo, dhi = boot(
                lambda i: roc_auc_score(labels[i], probs[i])
                - roc_auc_score(labels[i], base[i]), labels)
            sig = "*" if (dlo > 0 or dhi < 0) else " "
            dstr = f"{dm:+.3f} [{dlo:+.3f},{dhi:+.3f}]{sig}"
            delta = {"delta": dm, "ci95": [dlo, dhi],
                     "significant": bool(dlo > 0 or dhi < 0)}

        vstr = f"{r['val_auc']:.4f}" if r.get("val_auc") is not None else "    -"
        print(f"{r['name']:34s} {vstr:>7s} {auc:8.4f} [{lo:.3f}, {hi:.3f}] "
              f"{dstr:>22s} {m['sensitivity']:5.2f} {m['specificity']:5.2f} "
              f"{m['ppv']:5.2f} {m['npv']:5.2f}")

        results[r["name"]] = {
            "level": r["level"], "fusion_depth": r["depth"],
            "val_auc": r.get("val_auc"), "test_auc": float(auc),
            "ci95": [lo, hi], "threshold_val": float(thr),
            "delta_vs_mean_ensemble": delta,
            "best_epoch": r.get("best_epoch"),
            "attention_weights": r.get("attention_weights"),
            "sensitivity": m["sensitivity"], "specificity": m["specificity"],
            "ppv": m["ppv"], "npv": m["npv"],
        }

    best = max(results.items(), key=lambda kv: kv[1]["test_auc"])
    print(f"\nbest test AUC: {best[0]} ({best[1]['test_auc']:.4f})")
    sig = [k for k, v in results.items()
           if (v["delta_vs_mean_ensemble"] or {}).get("significant")]
    print(f"differs significantly from {BASELINE}: {sig or 'none'}")

    out = os.path.join(args.dir, "fusion_compare.json")
    json.dump({"n_test": int(len(test)), "views": args.views,
               "baseline": BASELINE, "strategies": results},
              open(out, "w"), indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
