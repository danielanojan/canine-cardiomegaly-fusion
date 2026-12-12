"""Breed -> clean breed / crossbreed flag / size class / conformation-risk group.

Writes runs/subgroups/breed_map.csv (one row per raw breed string, with study counts).
The CSV is the source of truth for analyse_subgroups.py: edit it by hand if a
mapping is wrong, and do NOT re-run this script afterwards (it would overwrite edits).

Size = typical adult body weight of the breed (no body weight is recorded in the data):
  toy_small <10 kg, medium 10-25 kg, large 25-45 kg, giant >45 kg.
Risk group (mutually exclusive, purebreds only, priority order as listed):
  CKCS          Cavalier King Charles Spaniel (MMVD; breed-specific VHS)
  brachycephalic  Bulldogs, French Bulldog, Pug, Boston Terrier, Shih Tzu, Pekingese, Lhasa
                  (higher reference VHS, difficult cardiac silhouette)
  DCM_large     Boxer, Dobermann, Great Dane, Irish Wolfhound, Deerhound, Newfoundland,
                Saint Bernard, Dogue de Bordeaux, Cocker Spaniel (DCM-predisposed)
  sighthound    Greyhound, Whippet, Saluki, Afghan, Lurcher (higher reference VHS)
  small_MMVD    other small breeds predisposed to mitral valve disease
  other         everything else, incl. all crossbreeds (except Lurcher)
"""
import os
import re

import pandas as pd
from cardiomegaly.paths import LABELS_SRC

OUT = "runs/subgroups/breed_map.csv"

# raw -> clean name (only where names differ for the same breed)
ALIAS = {
    "American Akita": "Akita", "Japanese Akita": "Akita",
    "American Beagle": "Beagle",
    "British Bulldog": "Bulldog", "English Bulldog": "Bulldog",
    "Coton de Tulear": "Coton De Tulear",
    "Cardigan Welsh Corgi": "Corgi", "Pembroke Welsh Corgi": "Corgi",
    "German Pointer": "German Shorthaired Pointer",
    "Hungarian Vizsla": "Vizsla",
    "Irish Red Setter": "Irish Setter", "Red Setter": "Irish Setter",
    "Irish Wolfhound": "Irish Wolfhound", "Wolfhound": "Irish Wolfhound",
    "Long Haired Chihuahua": "Chihuahua",
    "Maltese Terrier": "Maltese",
    "Miniature Jack Russell Terrier": "Jack Russell Terrier",
    "Parson Russell Terrier": "Jack Russell Terrier",
    "Miniature Yorkshire Terrier": "Yorkshire Terrier",
    "Miniature Wirehaired Dachshund": "Miniature Dachshund",
    "Pitbull": "Pit Bull Terrier",
    "Rough Coated Collie": "Rough Collie",
    "English Springer Spaniel": "Springer Spaniel",
    "Old English Bulldog": "Bulldog",
}

SIZE = {
    "toy_small": """Bichon Frise, Border Terrier, Boston Terrier, Cairn Terrier, Cavalier King Charles Spaniel,
        Chihuahua, Chinese Crested, Coton De Tulear, Dachshund, Fox Terrier, Glen of Imaal Terrier,
        Jack Russell Terrier, Jagd Terrier, Japanese Spitz, Lakeland Terrier, Lhasa Apso, Maltese,
        Miniature Dachshund, Miniature Pinscher, Miniature Poodle, Miniature Schnauzer, Norwich Terrier,
        Papillon, Patterdale Terrier, Pekingese, Pomeranian, Pug, Scottish Terrier, Sealyham Terrier,
        Shih Tzu, Skye Terrier, Tibetan Spaniel, Toy Poodle, West Highland White Terrier,
        Yorkshire Terrier, German Spitz, Terrier""",
    "medium": """Australian Cattle Dog, Basset Hound, Beagle, Bearded Collie, Border Collie, Bull Terrier,
        Bulldog, Cocker Spaniel, American Cocker Spaniel, Corgi, Finnish Spitz, French Bulldog,
        Irish Terrier, Kerry Blue Terrier, Lagotto Romagnolo, Laika, Pit Bull Terrier, Poodle,
        Schnauzer, Shar Pei, Shetland Sheepdog, Spaniel, Spitz, Springer Spaniel,
        Staffordshire Bull Terrier, Tibetan Terrier, Wheaten Terrier, Whippet, Welsh Springer Spaniel,
        Coonhound, Blue Merle, Collie, Tibetan, Bughund, Greek Harehound""",
    "large": """Afghan Hound, Alaskan Malamute, American Bulldog, Belgian Shepherd, Boxer, Curly Coated Retriever,
        Dalmatian, Dobermann, Dropper, Dutch Shepherd, English Pointer, English Setter,
        Flat Coated Retriever, Foxhound, German Shepherd, German Shepherd Dog, German Shorthaired Pointer,
        German Wirehaired Pointer, Greyhound, Rottweiler, Hovawart, Husky, Irish Setter, Labrador, Lurcher,
        Northern Inuit, Norwegian Elkhound, Old English Sheepdog, Pointer, Retriever, Rhodesian Ridgeback,
        Rough Collie, Saluki, Samoyed, Setter, Sheepdog, Standard Poodle, Vizsla, Weimaraner, Wolf,
        Giant Collie, Gaddi""",
    "giant": """Akita, Bernese Mountain Dog, Bloodhound, Bullmastiff, Cane Corso, Deerhound, Dogue De Bordeaux,
        Great Dane, Irish Wolfhound, Mastiff, Newfoundland, Saint Bernard, Tibetan Mastiff""",
}
RISK = [  # priority order
    ("CKCS", ["Cavalier King Charles Spaniel"]),
    ("brachycephalic", ["Bulldog", "French Bulldog", "Pug", "Boston Terrier", "Shih Tzu",
                        "Pekingese", "Lhasa Apso"]),
    ("DCM_large", ["Boxer", "Dobermann", "Great Dane", "Irish Wolfhound", "Deerhound",
                   "Newfoundland", "Saint Bernard", "Dogue De Bordeaux", "Cocker Spaniel",
                   "American Cocker Spaniel"]),
    ("sighthound", ["Greyhound", "Whippet", "Saluki", "Afghan Hound", "Lurcher"]),
    ("small_MMVD", ["Chihuahua", "Dachshund", "Miniature Dachshund", "Toy Poodle",
                    "Miniature Poodle", "Yorkshire Terrier", "Maltese", "Pomeranian",
                    "Miniature Schnauzer", "Bichon Frise", "Papillon", "Coton De Tulear",
                    "West Highland White Terrier", "Jack Russell Terrier", "Norwich Terrier",
                    "Border Terrier", "Cairn Terrier", "Chinese Crested", "Tibetan Spaniel"]),
]


def split(s):
    return [x.strip() for x in s.split(",") if x.strip()]


SIZE_OF = {b: k for k, v in SIZE.items() for b in split(v)}


def main():
    lab = pd.read_csv(LABELS_SRC)
    lab = lab[lab["UVH ID"].isin(pd.read_csv("splits.csv")["uvh_id"])]
    cnt = lab.groupby("Breed").agg(n_studies=("UVH ID", "size"),
                                   n_pos=("Cardiomegaly Binary", lambda s: (s == "Cardiomegaly").sum()))
    rows = []
    for raw, r in cnt.iterrows():
        cross = raw.endswith("Crossbreed") or raw == "Lurcher"
        base = re.sub(r"\s*Crossbreed$", "", raw).strip() or "Crossbreed"
        clean = ALIAS.get(base, base)
        if raw == "Crossbreed":
            size = "unknown"
        else:
            size = SIZE_OF.get(clean, "unknown")
        risk = "other"
        if not cross or raw == "Lurcher" or raw == "Lurcher Crossbreed":
            for g, members in RISK:
                if clean in members:
                    risk = g
                    break
        rows.append({"raw_breed": raw, "clean_breed": clean + (" Crossbreed" if cross and raw != "Lurcher" else ""),
                     "base_breed": clean, "crossbreed": cross, "size": size, "risk_group": risk,
                     "n_studies": int(r.n_studies), "n_pos": int(r.n_pos)})
    m = pd.DataFrame(rows).sort_values("n_studies", ascending=False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    m.to_csv(OUT, index=False)
    unk = m[m["size"] == "unknown"]
    print(f"wrote {OUT}: {len(m)} raw breeds -> {m.clean_breed.nunique()} clean, "
          f"{m.base_breed.nunique()} base breeds")
    print("size unknown:", ", ".join(f"{a} ({n})" for a, n in zip(unk.raw_breed, unk.n_studies)))
    for c in ["crossbreed", "size", "risk_group"]:
        print(m.groupby(c)[["n_studies", "n_pos"]].sum().to_string(), "\n")


if __name__ == "__main__":
    main()
