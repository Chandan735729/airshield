"""End-to-end analysis of an uploaded clip using pretrained models only."""
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .audio import AudioAnalyzer, load_audio
from .config import CLASSES, OBJECTS
from .detectors import Owlv2Detector, YoloDetector
from .explain import ast_gradcam, crnn_gradcam, owlv2_map, yolo_gradcam
from .fusion import CALIBRATION, Fusion, load_calibration
from .video import IMAGE_SUFFIXES, VideoAnalyzer, draw, write_annotated_video

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_SUFFIXES = AUDIO_SUFFIXES | VIDEO_SUFFIXES | IMAGE_SUFFIXES


def save_jpg(path: Path, image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    buf.tofile(str(path))
    return path.name


def missing_models() -> list[str]:
    """Models the deployed calibration needs that are not on disk (run scripts/download_models.py)."""
    from .audio import AST_DIR, CRNN_DIR
    from .detectors import PRETRAINED
    needed = {"audio model (AST)": AST_DIR / "model.safetensors",
              "drone sound model": CRNN_DIR / "drone_classifier_aug_mixed.pt",
              "fusion calibration": CALIBRATION}
    routes = set(load_calibration()["video_route"].values()) if CALIBRATION.exists() else {"owlv2"}
    if "owlv2" in routes:
        needed["object detector (OWLv2)"] = PRETRAINED / "owlv2" / "model.safetensors"
    for r in routes - {"owlv2"}:
        needed[f"detector {r}"] = PRETRAINED / ("yolo12s.pt" if r == "coco_yolo12s" else f"{r}/best.pt")
    return [n for n, p in needed.items() if not p.exists()]


def probs_of(evidence: np.ndarray) -> dict:
    """Show calibrated sensor evidence on a 0..1 scale: 0.5 means exactly at the detection threshold."""
    return {c: float(e / (1 + e)) for c, e in zip(OBJECTS, evidence)}


class AirShield:
    def __init__(self):
        if missing := missing_models():
            raise FileNotFoundError(f"Missing: {', '.join(missing)}")
        self.cal = load_calibration()
        self.video = VideoAnalyzer(self.cal["video_route"])
        self.audio = AudioAnalyzer()
        self.fusion = Fusion(self.cal)
        self.lock = threading.Lock()  # one GPU job at a time

    def analyse(self, video_path: Path | None, audio_path: Path | None, out_dir: Path) -> dict:
        with self.lock:
            return self._analyse(video_path, audio_path, out_dir)

    def _detector_for(self, label: str):
        """The detector the calibration routed this class to."""
        for det, classes in self.video.detector.routes:
            if label in classes:
                return det
        return None

    def _analyse(self, video_path, audio_path, out_dir):
        started = time.time()
        out_dir.mkdir(parents=True, exist_ok=True)
        notes, files = [], {}
        video = audio = None
        video_scores = audio_scores = None

        if video_path:
            video = self.video.analyse(video_path)
            video_scores = video["scores"]
        source = audio_path
        if source is None and video_path and video_path.suffix.lower() not in IMAGE_SUFFIXES:
            source = video_path
        if source:
            audio = self.audio.analyse(load_audio(source))
            if audio is None:
                notes.append("No usable sound found, so the decision relies on the camera.")
            else:
                audio_scores = np.array([audio["scores"][c] for c in OBJECTS])

        decision = self.fusion.predict(video_scores, audio_scores)
        vview, aview = decision.pop("video_view"), decision.pop("audio_view")
        target = decision["label"] if decision["label"] != "none" else (
            (vview or {}).get("label", "none") if (vview or {}).get("label") != "none" else (aview or {}).get("label", "none"))

        if video:
            frame = video["best_frame"]
            files["frame"] = save_jpg(out_dir / "frame.jpg", draw(frame, video["best_detections"]))
            if target != "none":
                det = self._detector_for(target)
                cam = None
                try:
                    if isinstance(det, YoloDetector):
                        cam = yolo_gradcam(det, frame, target)
                    elif isinstance(det, Owlv2Detector):
                        cam = owlv2_map(det, frame, target)
                except Exception:  # an explanation must never break the detection result
                    notes.append("Could not draw the camera heat map for this frame.")
                if cam is not None:
                    files["video_cam"] = save_jpg(out_dir / "video_cam.jpg", cam)
                    files["video_cam_class"] = target
                    files["video_cam_kind"] = "Grad-CAM" if isinstance(det, YoloDetector) else "patch activation map"
            if video_path.suffix.lower() not in IMAGE_SUFFIXES:
                write_annotated_video(video_path, video["timeline"], out_dir / "annotated.mp4")
                files["video"] = "annotated.mp4"
        if audio:
            try:
                if target == "drone" or (target == "none" and audio_scores is not None and audio_scores.argmax() == 2):
                    i = int(np.argmax(audio["drone_timeline"]))
                    x = load_audio(source)
                    s = min(i * 8000, max(0, len(x) - 16000))
                    spec, cam = crnn_gradcam(self.audio, x[s:s + 16000])
                    files["audio_cam_kind"] = "Grad-CAM (drone sound model)"
                else:
                    cls = target if target in ("airplane", "bird", "helicopter") else max(
                        ("airplane", "bird", "helicopter"), key=lambda c: audio["scores"][c])
                    w = int(np.argmax(audio["window_scores"][cls]))
                    spec, cam = ast_gradcam(self.audio, audio["windows"][w], self.audio.groups[cls])
                    files["audio_cam_kind"] = f"Grad-CAM (AST, {cls})"
                files["spectrogram"] = save_jpg(out_dir / "spectrogram.jpg", spec)
                files["audio_cam"] = save_jpg(out_dir / "audio_cam.jpg", cam)
            except Exception:
                notes.append("Could not draw the audio heat map for this clip.")

        return {
            "decision": decision,
            "video": None if not video else {
                "label": vview["label"], "confidence": vview["confidence"], "scores": probs_of(vview["evidence"]),
                "frames_analysed": video["frames_analysed"],
                "timeline": [{"t": f["t"], "labels": {d["label"]: round(d["conf"], 3) for d in sorted(
                    f["detections"], key=lambda d: d["conf"])}} for f in video["timeline"]],
            },
            "audio": None if not audio else {
                "label": aview["label"], "confidence": aview["confidence"], "scores": probs_of(aview["evidence"]),
                "timeline": audio["timeline"], "drone_timeline": audio["drone_timeline"],
            },
            "files": files, "notes": notes, "seconds": round(time.time() - started, 2),
        }
