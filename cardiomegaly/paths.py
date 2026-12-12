"""Where the raw data lives.

Defaults are relative to the repo root (every entry point runs from there), so a
checkout with the data placed or symlinked into the repo root works unchanged.
To keep the data elsewhere, set:
  CARDIO_IMAGES      folder with the radiographs   (default: Veterinarysample5)
  CARDIO_LABELS_SRC  source label sheet, CSV       (default: Charlie_labels.csv)
  THORAX_DB          Thorax_db.xlsx                (only cardiomegaly.data.map_thorax_db)
Derived files (labels_per_image.csv, splits*.csv, img_cache640/, runs/, logs/) are
always written to the repo root.
"""
import os

IMAGES = os.environ.get("CARDIO_IMAGES", "Veterinarysample5")
LABELS_SRC = os.environ.get("CARDIO_LABELS_SRC", "Charlie_labels.csv")
