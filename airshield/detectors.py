"""Pretrained detectors behind one interface: detect(frame_bgr) -> [{label, conf, box}].

Nothing here is trained by AirShield. Each detector maps its own class names onto
AirShield's four object classes, and an Ensemble routes each class to the detector
that measured best for it.
"""
from pathlib import Path

import numpy as np
import torch

from .config import MODELS, OBJECTS

PRETRAINED = MODELS / "pretrained"


class YoloDetector:
    def __init__(self, weights: Path, mapping: dict[str, str], imgsz: int = 640, device=None):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.mapping, self.imgsz = mapping, imgsz
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        unknown = set(mapping) - set(self.model.names.values())
        if unknown:
            raise ValueError(f"{weights}: classes {unknown} not in {self.model.names}")

    @property
    def names(self) -> list[str]:
        return [self.model.names[i] for i in range(len(self.model.names))]

    def detect(self, frame: np.ndarray, conf: float = 0.15) -> list[dict]:
        r = self.model.predict(frame, conf=conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        out = []
        for box, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            label = self.mapping.get(self.model.names[int(k)])
            if label:
                out.append({"label": label, "conf": float(c), "box": box})
        return out


class Owlv2Detector:
    """Open-vocabulary detector driven by text prompts."""

    PROMPTS = {"a drone": "drone", "a quadcopter": "drone", "a bird": "bird",
               "an airplane": "airplane", "a helicopter": "helicopter"}

    def __init__(self, path: Path = PRETRAINED / "owlv2", prompts: dict[str, str] | None = None, device=None):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32  # fp16 only on GPU
        self.processor = Owlv2Processor.from_pretrained(path)
        self.model = Owlv2ForObjectDetection.from_pretrained(path, torch_dtype=self.dtype).to(self.device).eval()
        self.prompts = prompts or self.PROMPTS
        self.texts = list(self.prompts)

    @torch.inference_mode()
    def detect(self, frame: np.ndarray, conf: float = 0.1) -> list[dict]:
        from PIL import Image

        h, w = frame.shape[:2]
        image = Image.fromarray(frame[:, :, ::-1])
        inputs = self.processor(text=[self.texts], images=image, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        outputs = self.model(**inputs)
        side = max(h, w)  # OWLv2 pads the image to a square, boxes are relative to that square
        res = self.processor.post_process_grounded_object_detection(
            outputs, threshold=conf, target_sizes=torch.tensor([[side, side]], device=self.device))[0]
        out = []
        for box, s, k in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
            box = [max(0, min(box[0], w)), max(0, min(box[1], h)), max(0, min(box[2], w)), max(0, min(box[3], h))]
            if box[2] > box[0] and box[3] > box[1]:
                out.append({"label": self.prompts[self.texts[k]], "conf": float(s), "box": box})
        return out


    @torch.inference_mode()
    def heatmap(self, frame: np.ndarray, label: str) -> np.ndarray:
        """Per-patch text-match probability for `label` (OWLv2 predicts class scores for every patch)."""
        from PIL import Image

        h, w = frame.shape[:2]
        inputs = self.processor(text=[self.texts], images=Image.fromarray(frame[:, :, ::-1]),
                                return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        logits = self.model(**inputs).logits[0].float()  # (patches, prompts)
        cols = [i for i, t in enumerate(self.texts) if self.prompts[t] == label]
        grid = int(round(logits.shape[0] ** 0.5))
        m = torch.sigmoid(logits[:, cols]).max(dim=1).values.reshape(grid, grid).cpu().numpy()
        side = max(h, w)  # the image sits top-left in a padded square
        return m[: int(np.ceil(h / side * grid)), : int(np.ceil(w / side * grid))]


def _iou(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def nms(dets: list[dict], thr: float = 0.5) -> list[dict]:
    keep = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        if all(k["label"] != d["label"] or _iou(k["box"], d["box"]) < thr for k in keep):
            keep.append(d)
    return keep


class Ensemble:
    """routes: [(detector, {classes it is trusted for})]. Detections for other classes are dropped."""

    def __init__(self, routes):
        self.routes = routes

    def detect(self, frame: np.ndarray, conf: float = 0.15) -> list[dict]:
        out = []
        for det, allowed in self.routes:
            out += [d for d in det.detect(frame, conf) if d["label"] in allowed]
        return nms(out)


def class_names() -> list[str]:
    return list(OBJECTS)


# Candidate pretrained detectors, each trusted only for the classes it can produce.
RUSSIAN = {"БПЛА коптер": "drone", "БПЛА самелет": "drone", "самолет": "airplane",
           "вертолет": "helicopter", "птица": "bird"}


def build_candidate(name: str):
    """Return (detector, classes_it_covers). 'name@1024' sets the YOLO input size."""
    name, _, size = name.partition("@")
    imgsz = int(size) if size else 640
    if name == "javvanny":
        return YoloDetector(PRETRAINED / "javvanny" / "best.pt", RUSSIAN, imgsz), set(RUSSIAN.values())
    if name == "coco_yolo12s":
        return YoloDetector(PRETRAINED / "yolo12s.pt", {"airplane": "airplane", "bird": "bird"}, imgsz), {"airplane", "bird"}
    if name in ("skyguard", "rujuta", "doguilmak_x"):
        return YoloDetector(PRETRAINED / name / "best.pt", {"drone": "drone"}, imgsz), {"drone"}
    if name == "owlv2":
        return Owlv2Detector(), set(OBJECTS)
    raise KeyError(name)


CANDIDATES = ["javvanny", "coco_yolo12s", "skyguard", "rujuta", "doguilmak_x", "owlv2"]
