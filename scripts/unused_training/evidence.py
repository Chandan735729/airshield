"""Run the trained detector and audio model on held-out data and store per-clip
evidence for fusion training / evaluation.

  data/processed/fusion/video_{val,test,external}.jsonl
  data/processed/fusion/audio_{val,test,external}.jsonl
python scripts/evidence.py [video|audio ...]
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.config import CLASSES, OBJECTS, PROCESSED, SEED  # noqa: E402
from airshield.video import read_image, summarise  # noqa: E402

FUS = PROCESSED / "fusion"
VID = PROCESSED / "video"


def write(name, rows):
    FUS.mkdir(parents=True, exist_ok=True)
    with open(FUS / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, len(rows), dict(Counter(r["label"] for r in rows)))


def strip(ev):
    keep = ("scores", "ratios", "areas", "brightness", "label", "confidence", "probs")
    return {k: ev[k] for k in keep if k in ev}


def image_group(name: str) -> str:
    """Images extracted from the same source video share a prefix."""
    base = name.split("_jpg.rf.")[0].split(".rf.")[0]
    return re.sub(r"[_-]?\d+$", "", base) or base


def video_evidence():
    from airshield.video import VideoDetector

    det = VideoDetector()
    rng = random.Random(SEED)
    for split in ("val", "test"):
        cache = VID / f"detections_{split}.json"
        if cache.exists():
            per_image = json.loads(cache.read_text())
        else:
            per_image = {}
            for img in tqdm(sorted((VID / split / "images").iterdir()), desc=f"detect {split}"):
                frame = read_image(img)
                if frame is None:
                    continue
                lab = VID / split / "labels" / (img.stem + ".txt")
                ids = [int(l.split()[0]) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
                truth = OBJECTS[Counter(ids).most_common(1)[0][0]] if ids else "none"
                per_image[img.name] = {"truth": truth, "dets": det.detect(frame),
                                       "brightness": float(frame.mean()) / 255}
            cache.write_text(json.dumps(per_image))
        buckets = defaultdict(list)
        for name, r in per_image.items():
            buckets[(r["truth"], image_group(name))].append(r)
        rows = []
        for (truth, group), items in buckets.items():
            # pseudo-clips of 1-8 frames from the same source sequence
            for _ in range(max(1, len(items) // 3)):
                k = min(len(items), rng.randint(1, 8))
                pick = rng.sample(items, k)
                ev = summarise([p["dets"] for p in pick], float(np.mean([p["brightness"] for p in pick])))
                rows.append({**strip(ev), "label": truth, "group": f"{truth}:{group}"})
        write(f"video_{split}.jsonl", rows)

    # external: real Svanström videos, clip-level label from the file name
    rows = []
    vids = sorted(PROCESSED.parent.glob("extracted/svanstrom/**/Video_V/*.mp4"))
    for v in tqdm(vids, desc="svanstrom videos"):
        kind = v.stem.split("_")[1].lower()  # V_DRONE_001
        if kind not in OBJECTS:
            continue
        ev = det.analyse(v, max_frames=60)
        rows.append({**strip(ev), "label": kind, "group": v.stem, "file": v.name})
    write("video_external.jsonl", rows)


def audio_evidence():
    import pandas as pd
    from airshield.audio import AudioClassifier

    clf = AudioClassifier()
    aud = PROCESSED / "audio"
    for split in ("val", "test", "external"):
        meta = pd.read_csv(aud / f"{split}.csv")
        data = np.memmap(aud / f"{split}.bin", dtype=np.int16, mode="r")
        rows = []
        for r in tqdm(list(meta.itertuples()), desc=f"audio {split}"):
            x = np.asarray(data[r.offset:r.offset + r.length], dtype=np.float32) / 32768
            ev = clf.predict(x)
            if ev is None:
                continue
            rows.append({"probs": ev["probs"], "label": r.label, "confidence": ev["confidence"],
                         "predicted": ev["label"], "group": r.group, "source": r.source})
        write(f"audio_{split}.jsonl", rows)


if __name__ == "__main__":
    which = sys.argv[1:] or ["video", "audio"]
    if "audio" in which:
        audio_evidence()
    if "video" in which:
        video_evidence()
