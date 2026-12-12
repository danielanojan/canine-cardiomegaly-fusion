#!/bin/sh
# Labels, both split versions, breed map and the Thorax_db metadata mapping (CPU, minutes).
# Needs the radiographs ($CARDIO_IMAGES), the label sheet ($CARDIO_LABELS_SRC) and Thorax_db.xlsx ($THORAX_DB).
. "$(dirname "$(readlink -f "$0")")/common.sh"
step "labels";        $PY -m cardiomegaly.data.make_labels
step "splits";        $PY -m cardiomegaly.data.make_splits --no-exclude --out splits_pre20261127.csv   # 2,148 studies
                      $PY -m cardiomegaly.data.make_splits --out splits_current.csv                    # 2,147 studies
                      use_split current
step "breed map";     $PY -m cardiomegaly.data.make_breed_map
step "Thorax_db map"; $PY -m cardiomegaly.data.map_thorax_db
