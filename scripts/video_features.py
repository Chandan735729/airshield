"""Per-frame, per-class detector confidence for every Svanström visible video (unseen data).

Saves reports/video_frames_<candidate>.json:  {video: {"truth": cls, "frames": [[airplane, bird, drone, helicopter], ...]}}
Clip evidence for fusion is computed from these per-frame maxima, so aggregation can be tuned offline.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.config import OBJECTS, REPORTS, SVANSTROM  # noqa: E402
from airshield.detectors import build_candidate  # noqa: E402
from airshield.video import sample_frames  # noqa: E402

SV = SVANSTROM / "Video_V"

if __name__ == "__main__":
    name = sys.argv[1]
    detector, covers = build_candidate(name)
    out, t0 = {}, time.time()
    vids = sorted(SV.glob("V_*.mp4"))
    for i, v in enumerate(vids):
        truth = v.stem.split("_")[1].lower()
        frames = []
        for _, frame in sample_frames(v, 30):
            dets = detector.detect(frame, 0.05)
            frames.append([max([d["conf"] for d in dets if d["label"] == c], default=0.0) for c in OBJECTS])
        out[v.stem] = {"truth": truth, "frames": frames}
        if i % 25 == 24:
            print(f"{name} {i + 1}/{len(vids)} {time.time() - t0:.0f}s", flush=True)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"video_frames_{name}.json").write_text(json.dumps({"covers": sorted(covers), "videos": out}))
    print("saved", name, round(time.time() - t0), "s")
