"""Generate per-image binary cardiomegaly labels from Charlie_labels.csv.

Output: labels_per_image.csv with one row per (study, view) image that exists
on disk, plus a normalized binary label column.
"""
import csv
import os
from cardiomegaly.paths import IMAGES, LABELS_SRC

SRC = LABELS_SRC
IMG_DIR = IMAGES
OUT = "labels_per_image.csv"
DUP_LOG = os.path.join("logs", "duplicates_followup.csv")

VIEW_COLS = {
    "DV": "THORAXDV",
    "LeftLat": "THORAXLEFTLAT",
    "RightLat": "THORAXRIGHTLAT",
}


def to_binary(grade: str) -> str:
    return "non_cardiomegaly" if grade.strip().lower() == "no cardiomegaly" else "cardiomegaly"


def main() -> None:
    files = set(os.listdir(IMG_DIR))
    with open(SRC, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    out_rows = []
    missing = {v: 0 for v in VIEW_COLS}
    counts = {v: {"cardiomegaly": 0, "non_cardiomegaly": 0} for v in VIEW_COLS}

    for r in rows:
        label = to_binary(r["Cardiomegaly Grade"])
        for view, col in VIEW_COLS.items():
            name = r[col].strip()
            if not name:
                continue
            fname = name + ".jpg"
            if fname not in files:
                missing[view] += 1
                continue
            out_rows.append(
                {
                    "uvh_id": r["UVH ID"],
                    "view": view,
                    "filename": fname,
                    "filepath": os.path.join(IMG_DIR, fname),
                    "grade": r["Cardiomegaly Grade"].strip(),
                    "label": label,
                    "label_int": 1 if label == "cardiomegaly" else 0,
                    "breed": r["Breed"].strip(),
                }
            )
            counts[view][label] += 1

    # Deduplicate: some studies appear in SRC under two UVH IDs, producing the
    # same image file twice within a view. Keep one copy when the labels agree;
    # drop all copies when the labels conflict (grade is unresolved). Every
    # affected row is recorded in DUP_LOG for follow-up.
    by_file = {}
    for row in out_rows:
        by_file.setdefault(row["filename"], []).append(row)

    dup_log_rows = []
    deduped_rows = []
    for row in out_rows:
        group = by_file[row["filename"]]
        if len(group) == 1:
            deduped_rows.append(row)
            continue
        labels = {g["label_int"] for g in group}
        if len(labels) > 1:
            action, reason = "removed", "conflicting_labels"
        elif row is group[0]:
            action, reason = "kept", "duplicate_identical"
            deduped_rows.append(row)
        else:
            action, reason = "removed", "duplicate_identical"
        dup_log_rows.append({**row, "action": action, "reason": reason,
                             "duplicate_uvh_ids": ";".join(g["uvh_id"] for g in group)})

    if dup_log_rows:
        os.makedirs(os.path.dirname(DUP_LOG), exist_ok=True)
        with open(DUP_LOG, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dup_log_rows[0].keys()))
            w.writeheader()
            w.writerows(dup_log_rows)
        n_removed = sum(1 for r in dup_log_rows if r["action"] == "removed")
        print(f"Duplicates: {len(dup_log_rows)} rows involved, "
              f"{n_removed} removed -> logged in {DUP_LOG}")

    out_rows = deduped_rows
    counts = {v: {"cardiomegaly": 0, "non_cardiomegaly": 0} for v in VIEW_COLS}
    for row in out_rows:
        counts[row["view"]][row["label"]] += 1

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "uvh_id", "view", "filename", "filepath",
                "grade", "label", "label_int", "breed",
            ],
        )
        w.writeheader()
        w.writerows(out_rows)

    print(f"Wrote {len(out_rows)} rows to {OUT}")
    for view in VIEW_COLS:
        c = counts[view]
        tot = c["cardiomegaly"] + c["non_cardiomegaly"]
        print(f"  {view:9s}: {tot:5d} imgs  "
              f"cardiomegaly={c['cardiomegaly']:4d}  "
              f"non={c['non_cardiomegaly']:4d}  missing={missing[view]}")


if __name__ == "__main__":
    main()
