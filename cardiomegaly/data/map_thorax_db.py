"""Map Thorax_db.xlsx ($THORAX_DB) onto the vet5 dataset.

Outputs (runs/meta/):
  our_studies_meta.csv / .xlsx  one row per study in splits.csv (the training set) + Thorax_db columns
  thorax_db_index.csv           all Thorax_db rows (no images) + in_labels / in_splits / views on disk
  map_summary.json
Run with a python that has pandas + openpyxl (e.g. vhs_baseline/d2env/bin/python -I map_thorax_db.py).
"""
import json, os, re
import openpyxl
import pandas as pd
from cardiomegaly.paths import IMAGES, LABELS_SRC

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
DB = os.environ.get('THORAX_DB', 'Thorax_db.xlsx')
OUT = os.path.join(ROOT, 'runs', 'meta')
IMG = os.path.join(ROOT, IMAGES)
VIEWS = ['THORAXDV', 'THORAXLEFTLAT', 'THORAXRIGHTLAT']
os.makedirs(OUT, exist_ok=True)

wb = openpyxl.load_workbook(DB, read_only=True, data_only=True)
rows = list(wb.worksheets[0].iter_rows(values_only=True))
hdr = list(rows[1])
db = pd.DataFrame(rows[2:], columns=hdr).iloc[:, 1:]          # col A empty
db = db.drop(columns=['THORAXDV', 'BACT5'])                    # in-cell images (#VALUE!) / empty
db = db.dropna(how='all')
db['UVH ID'] = db['UVH ID'].astype(str).str.strip()
assert db['UVH ID'].is_unique

def clean(v):
    if v is None:
        return None
    s = str(v).replace('_x000B_', '\n').strip()
    return None if s in ('', '0', '#N/A', 'Unknown', 'unknown') else s

text_cols = ['XR Report', 'ECHO Report', 'History', 'Letter 1', 'Letter 2', 'Letter 3',
             'PATH1', 'PATH2', 'PATH3', 'PATH4', 'BACT1', 'BACT2', 'BACT3', 'BACT4']
for c in text_cols:
    db[c] = db[c].map(clean)
db['Sex'] = db['Sex'].astype(str).str.strip().str.capitalize().replace({'Unknown': None})
db['Neutered'] = db['Neutered'].astype(str).str.strip().str.capitalize().replace({'Unknown': None})
db['Age'] = pd.to_numeric(db['Age'], errors='coerce')
db['Diagnostic'] = db['Diagnostic'].eq('x')
db['XR_Cardiomegaly_category'] = db['XR_Cardiomegaly_category'].replace({'#N/A': None})

files = set(os.listdir(IMG))
for v in VIEWS:
    db[f'has_{v}'] = db['Name_ID_Date'].map(lambda r: f'{r}_{v}.jpg' in files)
db['n_views_on_disk'] = db[[f'has_{v}' for v in VIEWS]].sum(axis=1)

lab = pd.read_csv(os.path.join(ROOT, LABELS_SRC), dtype=str, encoding='utf-8-sig')
spl = pd.read_csv(os.path.join(ROOT, 'splits.csv'), dtype=str)
db['in_labels'] = db['UVH ID'].isin(set(lab['UVH ID']))
db['in_splits'] = db['UVH ID'].isin(set(spl['uvh_id']))
db.to_csv(os.path.join(OUT, 'thorax_db_index.csv'), index=False)

keep = ['UVH ID', 'XR_Cardiomegaly_category', 'Diagnostic', 'Species', 'Breed', 'DOB', 'Age', 'Sex',
        'Neutered', 'Date', 'Date Acquired', 'Di Visit', 'Case Code', 'Visit Code', 'Name_ID_Date',
        'n_views_on_disk'] + text_cols
m = spl.merge(db[keep], left_on='uvh_id', right_on='UVH ID', how='left', indicator=True)
m['grade_matches_db'] = m['grade'].str.lower() == m['XR_Cardiomegaly_category'].str.lower()
m['has_echo_report'] = m['ECHO Report'].notna()
m['echo_mentions_cardiomegaly'] = m['ECHO Report'].fillna('').str.contains(
    r'cardiomegal|dilat|enlarg', flags=re.I, regex=True)
m = m.drop(columns=['UVH ID', '_merge'])
m.to_csv(os.path.join(OUT, 'our_studies_meta.csv'), index=False)
mx = m.copy()
for c in text_cols:   # Excel cell limit 32,767 chars
    mx[c] = mx[c].map(lambda s: s[:32000] if isinstance(s, str) else s)
mx.to_excel(os.path.join(OUT, 'our_studies_meta.xlsx'), index=False)

extra = db[(db.Species == 'Canine') & ~db.in_splits]
summ = {
    'db_rows': len(db),
    'splits_studies': len(spl),
    'splits_matched_in_db': int(m['Case Code'].notna().sum()),
    'grade_mismatches': m.loc[~m.grade_matches_db, ['uvh_id', 'grade', 'XR_Cardiomegaly_category']]
        .to_dict('records'),
    'our_coverage': {c: int(m[c].notna().sum()) for c in
                     ['Age', 'Sex', 'Neutered', 'DOB', 'History', 'ECHO Report', 'Letter 1', 'PATH1', 'BACT1']},
    'our_views_on_disk': m['n_views_on_disk'].value_counts().sort_index().to_dict(),
    'our_age_median_iqr': [float(m.Age.median()), float(m.Age.quantile(.25)), float(m.Age.quantile(.75))],
    'our_sex': m['Sex'].value_counts(dropna=False).to_dict(),
    'our_neutered': m['Neutered'].value_counts(dropna=False).to_dict(),
    'labels_not_in_splits': sorted(set(lab['UVH ID']) - set(spl['uvh_id'])),
    'extra_canine_not_in_splits': len(extra),
    'extra_canine_by_grade_x_views': pd.crosstab(extra['XR_Cardiomegaly_category'].fillna('NA'),
                                                 extra['n_views_on_disk']).to_dict(),
    'extra_canine_date_range': [str(extra.Date.min()), str(extra.Date.max())],
}
json.dump(summ, open(os.path.join(OUT, 'map_summary.json'), 'w'), indent=1, default=str)
print(json.dumps(summ, indent=1, default=str))
