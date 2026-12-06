"""Measure an existing detector on (1) AOD-4 test boxes and (2) unseen Svanström videos.

python scripts/eval_pretrained_video.py --candidate owlv2 --only aod --out reports/aod4_owlv2.json

Dataset folders come from airshield.config (override with AOD4_DIR / SVANSTROM_DIR). On Windows, short junctions
(C:\as_aod4, C:\as_sv) avoid the 260-character path limit for AOD-4 file names.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.config import AOD4, OBJECTS, REPORTS, SVANSTROM  # noqa: E402
from airshield.video import read_image  # noqa: E402

AOD = AOD4
SV = SVANSTROM / "Video_V"
# detector class name -> AirShield class (several detector classes may map to one)
PRESETS = {
    "javvanny": {"БПЛА коптер": "drone", "БПЛА самелет": "drone", "самолет": "airplane",
                 "вертолет": "helicopter", "птица": "bird"},
    "airshield": {n: n for n in OBJECTS},
}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def average_precision(preds, gts, n_gt, thr):
    """preds: [(img, conf, box)], gts: {img: [box]}. All-point interpolated AP at one IoU."""
    if n_gt == 0:
        return float("nan")
    used = {k: [False] * len(v) for k, v in gts.items()}
    tp = []
    for img, _, box in sorted(preds, key=lambda p: -p[1]):
        best, best_j = 0.0, -1
        for j, g in enumerate(gts.get(img, [])):
            o = iou(box, g)
            if o > best:
                best, best_j = o, j
        hit = best >= thr and not used[img][best_j]
        if hit:
            used[img][best_j] = True
        tp.append(hit)
    tp = np.array(tp, dtype=float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    rec, prec = np.concatenate([[0], rec, [1]]), np.concatenate([[1], prec, [0]])
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.where(rec[1:] != rec[:-1])[0]
    return float(((rec[idx + 1] - rec[idx]) * prec[idx + 1]).sum())


def predict(detector, frame, conf):
    return detector.detect(frame, conf)


def eval_aod(detector, split="test", limit=None, classes=tuple(OBJECTS)):
    files = sorted((AOD / "Images" / split).iterdir())
    if limit:  # file names sort by source, so take a seeded random sample, not the first N
        files = sorted(np.random.default_rng(42).choice(files, limit, replace=False).tolist())
        files = [Path(f) for f in files]
    preds = {c: [] for c in OBJECTS}
    gts = {c: {} for c in OBJECTS}
    n_gt = Counter()
    img_truth, img_pred = [], []
    t0 = time.time()
    for i, f in enumerate(files):
        frame = read_image(f)
        h, w = frame.shape[:2]
        lab = AOD / "Annotations" / "YOLOv8 format" / split / "labels" / (f.stem + ".txt")
        truth = []
        for line in lab.read_text().splitlines() if lab.exists() else []:
            p = line.split()
            if len(p) >= 5:
                k, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
                truth.append((OBJECTS[k], [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
        for c, b in truth:
            gts[c].setdefault(f.name, []).append(b)
            n_gt[c] += 1
        dets = predict(detector, frame, 0.001)
        for d in dets:
            preds[d["label"]].append((f.name, d["conf"], d["box"]))
        # image level: single-class images only, detections above 0.25
        classes = {c for c, _ in truth}
        if len(classes) == 1:
            strong = [d for d in dets if d["conf"] >= 0.25]
            img_truth.append(next(iter(classes)))
            img_pred.append(max(strong, key=lambda d: d["conf"])["label"] if strong else "none")
        if i % 500 == 499:
            print(f"  AOD {i + 1}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    res = {"images": len(files), "boxes": dict(n_gt), "per_class": {}}
    for c in OBJECTS:
        ap = [average_precision(preds[c], gts[c], n_gt[c], t) for t in np.arange(0.5, 0.96, 0.05)]
        res["per_class"][c] = {"AP50": ap[0], "AP50-95": float(np.mean(ap))}
    res["mAP50"] = float(np.nanmean([v["AP50"] for v in res["per_class"].values()]))
    res["mAP50-95"] = float(np.nanmean([v["AP50-95"] for v in res["per_class"].values()]))
    labels = OBJECTS + ["none"]
    cm = np.zeros((4, 5), int)
    for t, p in zip(img_truth, img_pred):
        cm[OBJECTS.index(t), labels.index(p)] += 1
    res["image_level"] = {"single_class_images": len(img_truth),
                          "accuracy": float(np.trace(cm[:, :4]) / max(1, cm.sum())),
                          "classes": labels, "confusion": cm.tolist()}
    return res


def eval_svanstrom(detector, max_frames=30):
    import cv2
    from airshield.video import sample_frames, summarise  # summarise: legacy, only for --only svanstrom
    rows, t0 = [], time.time()
    vids = sorted(SV.glob("V_*.mp4"))
    for i, v in enumerate(vids):
        truth = v.stem.split("_")[1].lower()
        if truth not in OBJECTS:
            continue
        per_frame, bright = [], []
        for _, frame in sample_frames(v, max_frames):
            dets = predict(detector, frame, 0.15)
            h, w = frame.shape[:2]
            for d in dets:
                x1, y1, x2, y2 = d["box"]
                d["area"] = (x2 - x1) * (y2 - y1) / (w * h)
            per_frame.append(dets)
            bright.append(float(frame.mean()) / 255)
        if not per_frame:
            continue
        s = summarise(per_frame, float(np.mean(bright)))
        rows.append({"file": v.name, "truth": truth, "pred": s["label"], "conf": s["confidence"]})
        if i % 50 == 49:
            print(f"  SV {i + 1}/{len(vids)} {time.time() - t0:.0f}s", flush=True)
    labels = OBJECTS + ["none"]
    cm = np.zeros((4, 5), int)
    for r in rows:
        cm[OBJECTS.index(r["truth"]), labels.index(r["pred"])] += 1
    per = {c: {"n": int(cm[i].sum()), "recall": float(cm[i, i] / max(1, cm[i].sum())),
               "precision": float(cm[i, i] / max(1, cm[:, i].sum()))} for i, c in enumerate(OBJECTS)}
    drone = OBJECTS.index("drone")
    return {"videos": len(rows), "clip_accuracy": float(np.trace(cm[:, :4]) / max(1, cm.sum())),
            "per_class": per, "classes": labels, "confusion": cm.tolist(),
            "drone_missed": int(cm[drone].sum() - cm[drone, drone]),
            "false_drone_alarms": int(cm[:, drone].sum() - cm[drone, drone])}


if __name__ == "__main__":
    from airshield.detectors import CANDIDATES, build_candidate

    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, help=f"one of {CANDIDATES}, optionally name@imgsz")
    ap.add_argument("--limit", type=int, default=None, help="random AOD-4 test images (seed 42)")
    ap.add_argument("--only", choices=["aod", "svanstrom"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    detector, covers = build_candidate(a.candidate)
    out = {"candidate": a.candidate, "covers": sorted(covers)}
    t0 = time.time()
    if a.only != "svanstrom":
        out["aod4_test"] = eval_aod(detector, limit=a.limit)
        out["aod4_test"]["seconds"] = round(time.time() - t0)
        print({c: round(v["AP50"], 3) for c, v in out["aod4_test"]["per_class"].items() if c in covers})
    if a.only != "aod":
        out["svanstrom_unseen"] = eval_svanstrom(detector)
        print({k: v for k, v in out["svanstrom_unseen"].items() if k in ("videos", "clip_accuracy")})
    REPORTS.mkdir(exist_ok=True)
    path = Path(a.out) if a.out else REPORTS / f"video_eval_{a.candidate.replace('@', '_')}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", path)
