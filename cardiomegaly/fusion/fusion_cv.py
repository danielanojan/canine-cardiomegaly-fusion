"""5-fold pooled fusion-strategy comparison for one backbone, against the
simple mean of the per-view probabilities.

fusion_compare.py does this on a single fold; this pools all five folds so
each of the 2,148 studies is scored exactly once per strategy (the fold-0-only
screens in this project have misled before). Per fold, the 3-view trained
models (early / mid / late-feature, from run_fusion_cv.sh and run_cv_joint.sh)
are read as-is and the score-level rules (fusion.build_fusers) are refit on
that fold's validation split; test is only read. Pooled test AUC + bootstrap
CI per strategy, and a PAIRED bootstrap delta vs the mean of views.

Usage: python -m cardiomegaly.fusion.fusion_cv --suffix _convnext   -> runs/pl/fusion_cv_convnext.json
"""
import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from cardiomegaly.evaluation.cv_summary import FOLDS, boot_ci
from cardiomegaly.fusion.ensemble import VIEWS, load_aligned
from cardiomegaly.fusion.fusion import build_fusers
from cardiomegaly.fusion.fusion_compare import LEVEL_ORDER, collect_joint_runs

BASELINE = "late_score: mean"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", required=True, help="run-dir suffix, e.g. _convnext")
    args = ap.parse_args()

    per_name, labels_all, level, depth, val_aucs = {}, [], {}, {}, {}
    for f in FOLDS:
        d = f"runs/pl/fold{f}{args.suffix}"
        val, test = load_aligned(d, "val"), load_aligned(d, "test")
        vl, idx = val["label_int"].values, test["uvh_id"]
        labels_all.append(test["label_int"].values)
        rows = [{"name": f"single: {v}", "level": "single", "depth": -1,
                 "probs": test[f"prob_{v}"].values} for v in VIEWS]
        rows += collect_joint_runs(d, VIEWS, idx)
        for name, (vs, ts) in build_fusers(val, test, vl).items():
            if name == "vote":  # operating-point only, no continuous score
                continue
            rows.append({"name": f"late_score: {name}", "level": "late_score",
                         "depth": 99, "probs": ts,
                         "val_auc": roc_auc_score(vl, vs)})
        for r in rows:
            per_name.setdefault(r["name"], {})[f] = r["probs"]
            level[r["name"]], depth[r["name"]] = r["level"], r["depth"]
            if r.get("val_auc") is not None:
                val_aucs.setdefault(r["name"], []).append(r["val_auc"])

    labels = np.concatenate(labels_all)
    complete = {n: np.concatenate([p[f] for f in FOLDS])
                for n, p in per_name.items() if len(p) == len(FOLDS)}
    for n in per_name:
        if n not in complete:
            print(f"(incomplete, skipped: {n} -- folds {sorted(per_name[n])})")
    base = complete[BASELINE]

    names = sorted(complete, key=lambda n: (LEVEL_ORDER[level[n]], depth[n], n))
    print(f"\n{args.suffix}: pooled n={len(labels)}  positives={labels.sum()}")
    print(f"{'strategy':34s} {'val AUC':>7s} {'test AUC [95% CI]':>24s} "
          f"{'delta vs mean of views':>28s}")
    out = {"suffix": args.suffix, "n": int(len(labels)), "baseline": BASELINE,
           "strategies": {}}
    for n in names:
        pr = complete[n]
        auc = roc_auc_score(labels, pr)
        _, lo, hi = boot_ci(lambda i: roc_auc_score(labels[i], pr[i]), labels)
        rec = {"level": level[n], "pooled_auc": float(auc), "ci95": [float(lo), float(hi)],
               "val_auc_fold_mean": (float(np.mean(val_aucs[n]))
                                     if len(val_aucs.get(n, [])) == len(FOLDS) else None)}
        ds = "(reference)"
        if n != BASELINE:
            dm, dlo, dhi = boot_ci(lambda i: roc_auc_score(labels[i], pr[i])
                                   - roc_auc_score(labels[i], base[i]), labels)
            sig = bool(dlo > 0 or dhi < 0)
            rec["delta_vs_mean"] = {"delta": float(dm), "ci95": [float(dlo), float(dhi)],
                                    "significant": sig}
            ds = f"{dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]{'*' if sig else ' '}"
        vs = f"{rec['val_auc_fold_mean']:.4f}" if rec["val_auc_fold_mean"] else "     -"
        print(f"{n:34s} {vs:>7s} {auc:9.4f} [{lo:.4f}, {hi:.4f}] {ds:>28s}")
        out["strategies"][n] = rec

    path = f"runs/pl/fusion_cv{args.suffix}.json"
    json.dump(out, open(path, "w"), indent=2)
    print(f"\n* = paired CI excludes 0.  saved -> {path}")


if __name__ == "__main__":
    main()
