"""Video / image analysis with pretrained detectors, routed per class from the calibration file."""
from pathlib import Path

import cv2
import numpy as np

from .config import OBJECTS
from .detectors import Ensemble, build_candidate
from .fusion import clip_score

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLOURS = {"drone": (40, 40, 235), "bird": (60, 190, 60), "airplane": (235, 160, 30), "helicopter": (0, 190, 235)}


def read_image(path) -> np.ndarray | None:
    # imdecode copes with non-ASCII Windows paths; cv2.imread does not
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def sample_frames(path: Path, max_frames: int = 90):
    """Yield (time_seconds, frame) for evenly spaced frames."""
    path = Path(path)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        img = read_image(path)
        if img is None:
            raise ValueError("Could not decode image")
        yield 0.0, img
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, int(round(fps / 6)), total // max_frames if total else 1)
    index = produced = 0
    while produced < max_frames:
        if not cap.grab():
            break
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                produced += 1
                yield index / fps, frame
        index += 1
    cap.release()


class VideoAnalyzer:
    """Runs the detectors chosen for each class and turns frame detections into clip evidence."""

    def __init__(self, route: dict[str, str]):
        built, cache = {}, {}
        for cls, name in route.items():
            if name not in built:
                built[name] = build_candidate(name)[0]
            cache.setdefault(name, set()).add(cls)
        self.detector = Ensemble([(built[n], cls) for n, cls in cache.items()])
        self.ran = sorted(cache)

    def analyse(self, path: Path, max_frames: int = 60) -> dict:
        per_frame, times, dets_per_frame, brightness = [], [], [], []
        best = None
        for t, frame in sample_frames(path, max_frames):
            dets = self.detector.detect(frame, 0.15)
            per_frame.append([max([d["conf"] for d in dets if d["label"] == c], default=0.0) for c in OBJECTS])
            dets_per_frame.append(dets)
            times.append(t)
            brightness.append(float(frame.mean()) / 255.0)
            top = max((d["conf"] for d in dets), default=0.0)
            if best is None or top > best[0]:
                best = (top, frame, dets)
        if not per_frame:
            raise ValueError("No frames could be read")
        scores = np.array([clip_score([f[i] for f in per_frame]) for i in range(len(OBJECTS))])
        return {"scores": scores, "frames_analysed": len(per_frame), "best_frame": best[1],
                "best_detections": best[2], "brightness": float(np.mean(brightness)),
                "timeline": [{"t": t, "detections": d} for t, d in zip(times, dets_per_frame)]}


def draw(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    out = frame.copy()
    t = max(2, out.shape[1] // 500)
    for d in detections:
        x1, y1, x2, y2 = map(int, d["box"])
        colour = COLOURS[d["label"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, t)
        cv2.putText(out, f"{d['label']} {d['conf']:.2f}", (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, out.shape[1] / 1600), colour, t, cv2.LINE_AA)
    return out


def write_annotated_video(path: Path, timeline: list[dict], out_path: Path, max_seconds: float = 60.0):
    """Browser-playable H.264 copy with boxes (detections held between sampled frames)."""
    import imageio_ffmpeg

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, 960 / max(1, w))
    size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
    writer = imageio_ffmpeg.write_frames(str(out_path), size, fps=fps, codec="libx264",
                                         pix_fmt_in="bgr24", macro_block_size=2)
    writer.send(None)
    i = j = 0
    while i < fps * max_seconds:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        while j + 1 < len(timeline) and timeline[j + 1]["t"] <= t:
            j += 1
        held = timeline[j]["detections"] if timeline and abs(t - timeline[j]["t"]) < 1.0 else []
        writer.send(np.ascontiguousarray(cv2.resize(draw(frame, held), size)))
        i += 1
    writer.close()
    cap.release()
