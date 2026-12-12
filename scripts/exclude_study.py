"""Remove one study from every per-study result file under a directory (in place).

Used by reproduce/07_final_set.sh to evaluate everything on the final 2,147-study set: the models
trained before the label correction of 2026-11-27 were trained and predicted on the 2,148-study
split, so the corrected study is dropped from their stored predictions (and from the frozen
feature caches used by the score-level fusion heads) before the analysis scripts are re-run.
Never run this on the original runs/ directory; run it on a copy.

Usage: python scripts/exclude_study.py --root <copy-of-runs> [--uvh 167245] [--csv extra.csv ...]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--uvh", default="167245")
    ap.add_argument("--csv", nargs="*", default=[], help="extra CSV files with a uvh_id column")
    a = ap.parse_args()
    n_rows = n_files = 0
    files = glob.glob(os.path.join(a.root, "**", "*.csv"), recursive=True) + a.csv
    for f in files:
        with open(f) as fh:
            if "uvh_id" not in fh.readline():
                continue
        df = pd.read_csv(f)
        drop = df["uvh_id"].astype(str) == a.uvh
        if drop.any():
            df[~drop].to_csv(f, index=False)
            n_rows += int(drop.sum()); n_files += 1
    for f in glob.glob(os.path.join(a.root, "**", "*.npz"), recursive=True):
        d = dict(np.load(f, allow_pickle=True))
        if "uvh_id" not in d:
            continue  # unkeyed caches (e.g. GMU features) are left as they were trained
        keep = d["uvh_id"].astype(str) != a.uvh
        if (~keep).any():
            n = len(keep)
            np.savez(f, **{k: (v[keep] if v.shape[:1] == (n,) else v) for k, v in d.items()})
            n_rows += int((~keep).sum()); n_files += 1
    print(f"removed study {a.uvh}: {n_rows} rows from {n_files} files")


if __name__ == "__main__":
    main()
