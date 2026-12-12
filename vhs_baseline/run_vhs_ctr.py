"""Automated VHS / CTR baseline with the published Mekonnen et al. 2025 models.

Runs the authors' own measurement code (third_party/vca, commit in third_party/vca_commit.txt:
services/bi_service.py for VHS on lateral views, services/ctr_service.py for CTR) on every image in
../labels_per_image.csv. Only additions: per-image error capture, detection scores, overlays, parallelism.

Lateral views are used as-is (same orientation as the authors' example: head left, spine up).
DV views are rotated 90 deg counter-clockwise before CTR inference (the authors' code measures vertically
and rotates its output 90 deg clockwise for display, i.e. it expects the thorax width along the vertical axis).

Usage:
  d2env/bin/python run_vhs_ctr.py --pilot 12            # 12 studies, overlays for all, out/pilot/
  d2env/bin/python run_vhs_ctr.py --workers 12          # everything -> out/vhs_ctr_per_image.csv
"""
import argparse
import os
import sys
import time
import traceback
from multiprocessing import get_context

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
VCA = os.path.join(HERE, "third_party", "vca")
ROOT = os.path.dirname(HERE)
W = os.path.join(HERE, "weights")
# fixed output schema (chunks are appended; column order must never depend on the chunk's content)
COLS = ["uvh_id", "view", "filename", "ok", "error", "h", "w",
        "vhs", "long_axis", "short_axis", "t6", "ctr", "heart_size", "thorax_size",
        "score_heart", "n_heart", "score_t6", "n_t6", "score_carina", "n_carina", "score_thorax", "n_thorax", "sec"]


class CachingPredictor:
    """Wraps the authors' DetectronPredictor and keeps the last raw outputs (for detection scores)."""

    def __init__(self, inner):
        self.inner = inner
        self.last = None

    def __call__(self, image):
        self.last = self.inner(image)
        return self.last


def best_scores(outputs, names):
    inst = outputs["instances"].to("cpu")
    res = {}
    for cid, name in names.items():
        s = inst.scores[inst.pred_classes == cid]
        res[f"score_{name}"] = float(s.max()) if len(s) else np.nan
        res[f"n_{name}"] = int(len(s))
    return res


def draw_failure(img, outputs, names, msg):
    """Overlay of whatever the model did detect, for images where the authors' pipeline failed."""
    vis = img.copy()
    cols = [(255, 0, 0), (255, 0, 255), (0, 255, 255), (0, 255, 0)]
    if outputs is not None:
        inst = outputs["instances"].to("cpu")
        for cid, name in names.items():
            sel = (inst.pred_classes == cid).nonzero().flatten()
            if len(sel) == 0:
                continue
            best = sel[inst.scores[sel].argmax()]
            m = inst.pred_masks[best].numpy().astype("uint8")
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cs, -1, cols[cid % 4], 5)
    cv2.putText(vis, "FAILED: " + msg[:70], (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 255), 5)
    return vis


def save_overlay(vis, path, label):
    s = 1200 / max(vis.shape[:2])
    vis = cv2.resize(vis, None, fx=s, fy=s)
    cv2.putText(vis, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.imwrite(path, vis, [cv2.IMWRITE_JPEG_QUALITY, 85])


def worker(args):
    rows, gpu, out_dir, overlay_every = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    sys.path.insert(0, VCA)
    import torch  # noqa: F401  (after CUDA_VISIBLE_DEVICES)
    from predictor import DetectronPredictor
    from services.bi_service import BIService
    from services.ctr_service import CTRService
    from config import BI_MODEL, CTR_MODEL

    bi_pred = CachingPredictor(DetectronPredictor(BI_MODEL["config_path"],
                                                  os.path.join(W, "safe_model_4050_512_2_5e-3.pth"),
                                                  BI_MODEL["score_thresh"]))
    ctr_pred = CachingPredictor(DetectronPredictor(CTR_MODEL["config_path"],
                                                   os.path.join(W, "safe_model_5600_256_2_5e-3.pth"),
                                                   CTR_MODEL["score_thresh"]))
    bi, ctr = BIService(bi_pred), CTRService(ctr_pred)
    out = []
    for k, r in enumerate(rows):
        rec = {"uvh_id": r["uvh_id"], "view": r["view"], "filename": r["filename"], "ok": False, "error": ""}
        img = None
        t0 = time.time()
        try:
            bi_pred.last = ctr_pred.last = None
            img = cv2.imread(os.path.join(ROOT, r["filepath"]))
            if img is None:
                raise ValueError("cannot read image")
            rec["h"], rec["w"] = img.shape[:2]
            if r["view"] == "DV":
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                try:
                    res = ctr.predict(img)
                finally:
                    if ctr_pred.last is not None:
                        rec.update(best_scores(ctr_pred.last, CTR_MODEL["classes"]))
                rec.update(ctr=res["CTR"], heart_size=res["heart size"], thorax_size=res["thorax size"])
            else:
                try:
                    res = bi.predict(img)
                finally:
                    if bi_pred.last is not None:
                        rec.update(best_scores(bi_pred.last, BI_MODEL["classes"]))
                rec.update(vhs=res["bi"], long_axis=res["Cardiac long axis"],
                           short_axis=res["Cardiac short axis"], t6=res["T6 size"])
            rec["ok"] = True
            if overlay_every and (k % overlay_every == 0):
                lab = f"{r['uvh_id']} {r['view']} grade={r['grade']} " + (
                    f"VHS={rec['vhs']:.2f}" if r["view"] != "DV" else f"CTR={rec['ctr']:.3f}")
                save_overlay(res["image"], os.path.join(out_dir, "overlays", r["view"],
                                                         f"{r['uvh_id']}_{r['view']}.jpg"), lab)
        except Exception as e:  # keep going; record the failure
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            if not isinstance(e, ValueError):
                rec["error"] += " | " + traceback.format_exc().splitlines()[-2][:200]
            try:
                if img is not None and overlay_every:
                    dv = r["view"] == "DV"
                    vis = draw_failure(img, ctr_pred.last if dv else bi_pred.last,
                                       CTR_MODEL["classes"] if dv else BI_MODEL["classes"], rec["error"])
                    save_overlay(vis, os.path.join(out_dir, "overlays", r["view"],
                                                   f"FAILED_{r['uvh_id']}_{r['view']}.jpg"),
                                 f"{r['uvh_id']} {r['view']} grade={r['grade']} FAILED")
            except Exception:
                pass
        rec["sec"] = round(time.time() - t0, 2)
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0, help="number of random studies (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overlay-every", type=int, default=1, help="save every n-th overlay per worker (1 = all)")
    ap.add_argument("--gpu", type=int, default=1, help="single GPU used by all workers")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(ROOT, "labels_per_image.csv"))
    if a.pilot:
        rng = np.random.RandomState(0)
        ids = rng.choice(df.uvh_id.unique(), a.pilot, replace=False)
        df = df[df.uvh_id.isin(ids)]
        out_dir, a.overlay_every = os.path.join(HERE, "out", "pilot"), 1
    else:
        out_dir = os.path.join(HERE, "out")
    for v in ("DV", "LeftLat", "RightLat"):
        os.makedirs(os.path.join(out_dir, "overlays", v), exist_ok=True)
    out_csv = os.path.join(out_dir, "vhs_ctr_per_image.csv")

    done = set()
    if os.path.exists(out_csv) and not a.pilot:  # resume
        prev = pd.read_csv(out_csv)
        done = set(zip(prev.uvh_id, prev.view))
    rows = [r for r in df.to_dict("records") if (r["uvh_id"], r["view"]) not in done]
    # interleave so heavy lateral images spread evenly; chunks of 40 for resumable progress
    chunks = [rows[i:i + 40] for i in range(0, len(rows), 40)]
    jobs = [(c, a.gpu, out_dir, a.overlay_every) for c in chunks]
    print(f"{len(rows)} images to do ({len(done)} done) in {len(jobs)} chunks, {a.workers} workers", flush=True)
    t0, n = time.time(), 0
    with get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool:
        for res in pool.imap_unordered(worker, jobs):
            pd.DataFrame(res).reindex(columns=COLS).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv),
                                                           index=False)
            n += len(res)
            el = time.time() - t0
            print(f"{time.strftime('%H:%M:%S')} {n}/{len(rows)} done, "
                  f"{sum(not x['ok'] for x in res)} failed in chunk, ETA {el / n * (len(rows) - n) / 60:.0f} min",
                  flush=True)
    print("VHS CTR RUN COMPLETE", flush=True)


if __name__ == "__main__":
    main()
