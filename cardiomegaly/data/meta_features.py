"""Shared pre-imaging metadata for the categorical-fusion experiments (2026-11-27).

Per study (from runs/meta/our_studies_meta.csv = Thorax_db mapped, + breed map):
  breed group : size3, risk_group, crossbreed, clean_breed (rare -> 'rare')
  demo group  : sex, neutered, age_bin (train quartiles), weight_bin (train tertiles of text-extracted kg)
  hist group  : 7 referral-history keyword flags + history-missing flag
All encodings (bins, vocabularies, rare-breed cut) are fit on the TRAIN split only; code 0 = unseen/missing.
Leakage: no XR/echo report, no letter findings (letters only give body weight).
"""
import numpy as np
import pandas as pd

from cardiomegaly.fusion.fusion_clinical import HIST_FLAGS, extract_weight
from cardiomegaly.paths import LABELS_SRC
import os

GROUPS = {
    "breed": ["size3", "risk_group", "crossbreed", "clean_breed"],
    "demo": ["sex", "neutered", "age_bin", "weight_bin"],
    "hist": list(HIST_FLAGS) + ["h_missing"],
}
GROUPS["all"] = GROUPS["breed"] + GROUPS["demo"] + GROUPS["hist"]
MIN_BREED = 15


def study_meta(root="."):
    m = pd.read_csv(f"{root}/runs/meta/our_studies_meta.csv", dtype={"uvh_id": str})
    sp = pd.read_csv(f"{root}/splits.csv", dtype={"uvh_id": str})
    m = m[m.uvh_id.isin(sp.uvh_id)].copy()
    bm = pd.read_csv(f"{root}/runs/subgroups/breed_map.csv")
    lab = pd.read_csv(os.path.join(root, LABELS_SRC), dtype={"UVH ID": str})[["UVH ID", "Breed"]] \
        .rename(columns={"UVH ID": "uvh_id", "Breed": "raw_breed"})
    m = m.merge(lab.merge(bm, on="raw_breed")[["uvh_id", "size", "clean_breed", "risk_group", "crossbreed"]],
                on="uvh_id", how="left")
    out = pd.DataFrame({"uvh_id": m.uvh_id.astype(int)})
    out["size3"] = m["size"].replace({"large": "large_giant", "giant": "large_giant"}).fillna("unknown").values
    out["risk_group"] = m["risk_group"].fillna("unknown").astype(str).values
    out["crossbreed"] = m["crossbreed"].fillna("unknown").astype(str).values
    out["clean_breed"] = m["clean_breed"].fillna("unknown").astype(str).values
    out["sex"] = m["Sex"].fillna("NA").values
    out["neutered"] = m["Neutered"].fillna("NA").values
    out["age"] = m["Age"].values
    out["weight_kg"] = m["History"].map(extract_weight).fillna(m["Letter 1"].map(extract_weight)).values
    h = m["History"].fillna("").str.lower()
    for k, rx in HIST_FLAGS.items():
        out[k] = np.where(h.str.contains(rx, regex=True), "yes", "no")
    out["h_missing"] = np.where(m["History"].isna(), "yes", "no")
    return out


class Encoder:
    """Fit on train studies; transform any split to integer codes (0 = unseen/missing)."""

    def fit(self, tr):
        tr = tr.copy()
        self.age_q = np.nanquantile(tr["age"], [0.25, 0.5, 0.75])
        self.w_q = np.nanquantile(tr["weight_kg"], [1 / 3, 2 / 3])
        cnt = tr["clean_breed"].value_counts()
        self.keep_breeds = set(cnt[cnt >= MIN_BREED].index)
        tr = self._derive(tr)
        self.vocab = {c: {v: i + 1 for i, v in enumerate(sorted(tr[c].unique()))} for c in GROUPS["all"]}
        return self

    def _derive(self, d):
        d = d.copy()
        d["clean_breed"] = d["clean_breed"].where(d["clean_breed"].isin(self.keep_breeds), "rare")
        d["age_bin"] = np.where(d["age"].isna(), "NA", np.digitize(d["age"], self.age_q).astype(str))
        d["weight_bin"] = np.where(d["weight_kg"].isna(), "NA", np.digitize(d["weight_kg"], self.w_q).astype(str))
        return d

    def transform(self, d, fields):
        d = self._derive(d)
        return np.column_stack([d[c].map(self.vocab[c]).fillna(0).astype(int).values for c in fields])

    def cards(self, fields):
        return [len(self.vocab[c]) + 1 for c in fields]

    def onehot(self, d, fields):
        codes = self.transform(d, fields)
        cols = []
        for j, c in enumerate(fields):
            for k in range(2, len(self.vocab[c]) + 1):   # drop first level (reference)
                cols.append((codes[:, j] == k).astype(float))
        return np.column_stack(cols) if cols else np.zeros((len(d), 0))
