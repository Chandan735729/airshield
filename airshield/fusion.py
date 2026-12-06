"""Audio-visual fusion without any model training.

Each sensor gives per-class evidence (0 to 1). Calibration divides it by a per-class threshold, so
1.0 means "at the level that gave about 10% false alarms on non-matching clips". The PyTorch module
below combines the two sensors as a product of those calibrated odds (a sum of log-odds) and
compares every class to "nothing there" (logit 0). Its weights are set analytically from the
calibration file, not learned by gradient descent.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import CLASSES, MODELS, OBJECTS

CALIBRATION = MODELS / "fusion" / "calibration.json"
EPS = 0.03

DEFAULT = {
    "video_threshold": {c: 0.3 for c in OBJECTS},
    "audio_threshold": {c: 0.3 for c in OBJECTS},
    "video_weight": 1.0, "audio_weight": 1.0, "temperature": 1.0, "none_bias": 0.0,
    "min_confidence": 0.70, "min_margin": 0.25, "drone_alert": 0.50,
    "video_route": {"airplane": "owlv2", "bird": "owlv2", "helicopter": "owlv2", "drone": "skyguard"},
}


def load_calibration(path: Path = CALIBRATION) -> dict:
    cal = json.loads(path.read_text()) if path.exists() else {}
    return {**DEFAULT, **cal}


def clip_score(per_frame: list[float], floor: float = 0.15) -> float:
    """One class's clip-level video evidence from its per-frame best confidences.
    Mean of the strongest quarter of frames that have a detection, times a support term so a single
    stray frame cannot trigger the class."""
    hits = sorted((c for c in per_frame if c >= floor), reverse=True)
    if not hits:
        return 0.0
    top = hits[:max(1, int(np.ceil(len(hits) / 4)))]
    return float(np.mean(top) * min(1.0, len(hits) / max(1.0, min(5.0, len(per_frame)))))


class FusionNet(nn.Module):
    """logits[c] = wv * log(video_c / Tv_c) + wa * log(audio_c / Ta_c);  logit['none'] = none_bias (0 by default)."""

    def __init__(self, cal: dict):
        super().__init__()
        self.register_buffer("tv", torch.tensor([cal["video_threshold"][c] for c in OBJECTS]))
        self.register_buffer("ta", torch.tensor([cal["audio_threshold"][c] for c in OBJECTS]))
        self.register_buffer("w", torch.tensor([cal["video_weight"], cal["audio_weight"]]))
        self.temperature = float(cal["temperature"])
        self.none_bias = float(cal.get("none_bias", 0.0))

    def forward(self, v: torch.Tensor, a: torch.Tensor, has_v: torch.Tensor, has_a: torch.Tensor):
        """v, a: (B, 4) evidence; has_*: (B,) 1.0 if that sensor produced a result."""
        lv = torch.log((v / self.tv).clamp(min=EPS)) * self.w[0] * has_v[:, None]
        la = torch.log((a / self.ta).clamp(min=EPS)) * self.w[1] * has_a[:, None]
        logits = torch.cat([lv + la, torch.full((len(v), 1), self.none_bias, device=v.device)], dim=1)
        return logits / self.temperature


def decide(probs: np.ndarray, video: dict | None, audio: dict | None, cal: dict) -> dict:
    """Apply the uncertainty rules. Uncertain cases are flagged for a human instead of guessed."""
    order = np.argsort(probs)[::-1]
    label, confidence = CLASSES[order[0]], float(probs[order[0]])
    reasons = []
    if confidence < cal["min_confidence"]:
        reasons.append(f"Fused confidence {confidence:.0%} is below the {cal['min_confidence']:.0%} threshold.")
    if confidence - float(probs[order[1]]) < cal["min_margin"]:
        reasons.append(f"Close call between {label} and {CLASSES[order[1]]}.")
    if video and audio and video["label"] in OBJECTS and audio["label"] in OBJECTS \
            and video["label"] != audio["label"]:
        reasons.append(f"Sensors disagree: camera says {video['label']}, microphone says {audio['label']}.")
    if video is None and audio is None:
        reasons.append("No usable video or audio signal.")

    d = OBJECTS.index("drone")
    drone_p = float(probs[CLASSES.index("drone")])
    sensor_drone = bool((video and video["evidence"][d] >= 1.5) or (audio and audio["evidence"][d] >= 1.5))
    uncertain = bool(reasons)
    if (label == "drone" and not uncertain) or drone_p >= max(cal["drone_alert"], 0.85):
        alert = "DRONE"
    elif sensor_drone or drone_p >= cal["drone_alert"]:
        alert = "POSSIBLE_DRONE"
        if not uncertain:
            uncertain = True
            reasons.append("One sensor reports a drone that the fused result does not confirm.")
    else:
        alert = "REVIEW" if uncertain else "CLEAR"
    return {"label": label, "confidence": confidence, "uncertain": uncertain, "reasons": reasons,
            "alert": alert, "probs": {c: float(p) for c, p in zip(CLASSES, probs)}}


def sensor_view(scores: np.ndarray, threshold: dict, weight_name: str) -> dict:
    """Describe one sensor's own opinion: best class if it clears its threshold, else none."""
    ev = np.array([scores[i] / threshold[c] for i, c in enumerate(OBJECTS)])
    best = int(ev.argmax())
    return {"scores": dict(zip(OBJECTS, map(float, scores))), "evidence": ev.tolist(),
            "label": OBJECTS[best] if ev[best] >= 1 else "none",
            "confidence": float(ev[best] / (1 + ev[best]))}


class Fusion:
    def __init__(self, cal: dict | None = None):
        self.cal = cal or load_calibration()
        self.net = FusionNet(self.cal).eval()

    @torch.inference_mode()
    def predict(self, video_scores: np.ndarray | None, audio_scores: np.ndarray | None) -> dict:
        v = torch.tensor(video_scores if video_scores is not None else np.zeros(4), dtype=torch.float32)[None]
        a = torch.tensor(audio_scores if audio_scores is not None else np.zeros(4), dtype=torch.float32)[None]
        hv = torch.tensor([float(video_scores is not None)])
        ha = torch.tensor([float(audio_scores is not None)])
        probs = torch.softmax(self.net(v, a, hv, ha), dim=1)[0].numpy()
        vv = sensor_view(video_scores, self.cal["video_threshold"], "video") if video_scores is not None else None
        aa = sensor_view(audio_scores, self.cal["audio_threshold"], "audio") if audio_scores is not None else None
        out = decide(probs, vv, aa, self.cal)
        out["video_view"], out["audio_view"] = vv, aa
        return out
