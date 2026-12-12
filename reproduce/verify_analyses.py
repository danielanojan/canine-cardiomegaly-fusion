"""Re-run the CPU analysis scripts on the stored per-run predictions and check that they
regenerate the stored result JSONs. No GPU, no retraining: this checks that every number
computed FROM the predictions (pooling, fusion rules, bootstrap CIs, p-values, Holm,
metadata fusion) is reproducible from the code in this repository.

Run it in a COPY of the repo + runs (it rewrites the result files), e.g.
    python reproduce/verify_analyses.py [--only name ...] [--jobs 6]
The split each result was produced with is listed in SPLIT below
(old = 2,148-study training split, current = 2,147); needs
splits_pre20261127.csv and splits_current.csv (reproduce/00_data.sh).
This checks the stored results on their original split; the paper's final 2,147-study
numbers are produced from them by reproduce/07_final_set.sh.
Writes reproduce_report.json + prints a table.
"""
import argparse
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PY = os.environ.get("PY", sys.executable)

# name, command (argv after python), result file(s) it (re)writes
CHECKS = [
    ("cv_summary", ["-m", "cardiomegaly.evaluation.cv_summary"], ["runs/pl/cv_summary.json"]),
    ("dog_level_stats", ["-m", "cardiomegaly.evaluation.dog_level_stats"], ["runs/pl/dog_level_stats.json"]),
    ("fusion_cv_b0", ["-m", "cardiomegaly.fusion.fusion_cv", "--suffix", ""], ["runs/pl/fusion_cv.json"]),
    ("compare_mutual", ["-m", "cardiomegaly.evaluation.compare_mutual"], ["runs/pl/mutual_cv.json"]),
    ("analyse_next3", ["-m", "cardiomegaly.analysis.analyse_next3"], ["runs/attention_analysis/next3.json"]),
    ("analyse_rsf", ["-m", "cardiomegaly.analysis.analyse_rsf"], ["runs/attention_analysis/rsf.json"]),
    ("analyse_tmc", ["-m", "cardiomegaly.analysis.analyse_tmc"], ["runs/attention_analysis/tmc.json"]),
    ("analyse_b0hp", ["-m", "cardiomegaly.analysis.analyse_b0hp"], ["runs/pl/b0hp/b0hp.json"]),
    ("ceiling_check", ["-m", "cardiomegaly.evaluation.ceiling_check"], ["runs/pl/b0hp/ceiling_check.json"]),
    ("bbhires_seedcheck", ["-m", "cardiomegaly.analysis.analyse_bbhires", "--seedcheck"], ["runs/pl/bbhires/seedcheck.json"]),
    ("fusion_clinical", ["-m", "cardiomegaly.fusion.fusion_clinical"], ["runs/pl/clinical/clinical_b0_strong_ema.json"]),
    ("fusion_cat_l1", ["-m", "cardiomegaly.fusion.fusion_cat_l1", "--jobs", "12"], ["runs/pl/catfusion/catfusion_l1.json"]),
    ("analyse_metal2", ["-m", "cardiomegaly.analysis.analyse_metal2"], ["runs/pl/metal2/metal2.json"]),
]


# Split each stored result was produced with (recorded 2026-12-04 from the original files'
# timestamps: before 2026-11-27 09:14 = old 2,148-study split). Explicit, because a git
# checkout resets file times.
SPLIT = {
    "cv_summary": "old",
    "dog_level_stats": "old",
    "fusion_cv_b0": "old",
    "compare_mutual": "old",
    "analyse_next3": "old",
    "analyse_rsf": "old",
    "analyse_tmc": "old",
    "analyse_b0hp": "old",
    "ceiling_check": "old",
    "bbhires_seedcheck": "old",
    "fusion_clinical": "current",
    "fusion_cat_l1": "current",
    "analyse_metal2": "current",
}

def flat(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{pre}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{pre}[{i}]")
    else:
        yield pre, o


def compare(a, b):
    fa, fb = dict(flat(a)), dict(flat(b))
    keys = set(fa) | set(fb)
    missing = sorted(k for k in keys if (k in fa) != (k in fb))
    worst, n_num, n_diff, worst_key = 0.0, 0, 0, None
    for k in keys & set(fa) & set(fb):
        x, y = fa[k], fb[k]
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            if x != y and not (k.endswith("time") or "elapsed" in k or "date" in k or k.endswith("/sec")):
                n_diff += 1
                worst_key = worst_key or k
            continue
        if any(isinstance(v, float) and math.isnan(v) for v in (x, y)):
            continue
        n_num += 1
        d = abs(x - y)
        if d > 1e-9:
            n_diff += 1
        if d > worst:
            worst, worst_key = d, k
    return {"numbers": n_num, "differing": n_diff, "max_abs_diff": worst, "worst_key": worst_key,
            "keys_only_in_one": len(missing), "example_missing": missing[:3]}


def run(check, split):
    name, cmd, outs = check
    orig = {}
    for o in outs:
        orig[o] = json.load(open(o))
    t = time.time()
    p = subprocess.run([PY] + cmd, capture_output=True, text=True)
    res = {"name": name, "cmd": " ".join(cmd), "split": split, "sec": round(time.time() - t),
           "returncode": p.returncode}
    if p.returncode != 0:
        res["error"] = (p.stderr or p.stdout)[-600:]
        return res
    res["outputs"] = {o: compare(orig[o], json.load(open(o))) for o in outs}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    checks = [c for c in CHECKS if not args.only or c[0] in args.only]
    missing = [c[0] for c in checks if not all(os.path.exists(o) for o in c[2])]
    checks = [c for c in checks if c[0] not in missing]
    groups = {"old": [], "current": []}
    for c in checks:
        groups[SPLIT[c[0]]].append(c)
    results = []
    for split, cs in groups.items():
        if not cs:
            continue
        shutil.copy("splits_pre20261127.csv" if split == "old" else "splits_current.csv", "splits.csv")
        with ThreadPoolExecutor(args.jobs) as ex:
            results += list(ex.map(lambda c: run(c, split), cs))
    for name in missing:
        results.append({"name": name, "error": "stored result file not found"})
    shutil.copy("splits_current.csv", "splits.csv")
    json.dump(results, open("reproduce_report.json", "w"), indent=1)
    print(f"{'check':22s} {'split':7s} {'status':10s} {'numbers':>8s} {'differ':>7s} {'max|diff|':>10s}  worst key")
    for r in results:
        if "error" in r:
            print(f"{r['name']:22s} {r.get('split', ''):7s} ERROR      {r['error'].splitlines()[-1][:90] if r['error'] else ''}")
            continue
        for o, c in r["outputs"].items():
            st = "EXACT" if c["differing"] == 0 and c["keys_only_in_one"] == 0 else "DIFFERS"
            print(f"{r['name']:22s} {r['split']:7s} {st:10s} {c['numbers']:8d} {c['differing']:7d} {c['max_abs_diff']:10.2e}  {c['worst_key']}")


if __name__ == "__main__":
    main()
