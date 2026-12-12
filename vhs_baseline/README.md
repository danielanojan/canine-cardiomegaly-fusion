# Automated VHS / CTR baseline

Runs the published models and measurement code of Mekonnen et al. 2025 on our images
(VHS on lateral views, CTR on DV), then maps the measurements onto the study labels.

Setup (separate env; not in git):
```bash
cd vhs_baseline
mkdir -p third_party
git clone https://github.com/Habtamu-Tilahun/veterinary-cardiomegaly-assessment.git third_party/vca
git -C third_party/vca checkout 73d5e1f5117927383c55d098c6a50c5700d4360c
git clone https://github.com/facebookresearch/detectron2.git third_party/detectron2
git -C third_party/detectron2 checkout 247691a1c292654867deb35cabb27f18d75a1363
python -m venv d2env && d2env/bin/pip install torch torchvision opencv-python pandas && d2env/bin/pip install -e third_party/detectron2
# put the authors' released model weights (model_4050_512_2_5e-3.pth, model_5600_256_2_5e-3.pth) in weights/
```

Run (from `vhs_baseline/`, needs `../labels_per_image.csv`; the paper numbers on the final 2,147-study set come from `reproduce/07_final_set.sh`):
```bash
d2env/bin/python run_vhs_ctr.py --pilot 12     # sanity check, overlays in out/pilot/
d2env/bin/python run_vhs_ctr.py --workers 12   # all images -> out/vhs_ctr_per_image.csv
sh status.sh
python map_to_results.py                       # per-study VHS/CTR vs labels and vs B0
```
