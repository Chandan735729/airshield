"""Draw the result figures used by the README from the measured files in reports/.

python scripts/make_figures.py        # writes docs/images/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.config import CLASSES, OBJECTS, REPORTS  # noqa: E402
from airshield.fusion import clip_score  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
BLUE, GREEN, ORANGE, RED, GREY = "#2f6fdb", "#2e9e6b", "#e08a1e", "#d64545", "#8a94a6"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fused():
    s = json.loads((REPORTS / "fusion_results.json").read_text())["held_out_summary"]
    rows = [("Overall accuracy", "accuracy", BLUE), ("Both sensors", "accuracy_both", BLUE),
            ("Camera only", "accuracy_video_only", GREY), ("Microphone only", "accuracy_audio_only", GREY),
            ("Not flagged for review", "accepted_accuracy", GREEN), ("Drone alert recall", "drone_alert_recall", ORANGE),
            ("False drone alerts", "drone_false_alarm_rate", RED), ("Flagged for review", "flagged_for_review", GREY)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [100 * s[k]["mean"] for _, k, _ in rows], xerr=[100 * s[k]["sd"] for _, k, _ in rows],
            color=[c for *_, c in rows], capsize=3)
    for yi, (_, k, _) in zip(y, rows):
        ax.text(100 * s[k]["mean"] + 100 * s[k]["sd"] + 1.5, yi, f"{100 * s[k]['mean']:.1f}%", va="center")
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 112); ax.set_xlabel("% (mean ± sd over 20 held-out splits)")
    ax.set_title("Fused system, held-out test pairs")
    save(fig, "fused_metrics.png")

    rec = json.loads((REPORTS / "fusion_results.json").read_text())["held_out_summary"]["per_class_recall"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    names = list(CLASSES)
    ax.bar(names, [100 * rec[c] for c in names], color=[BLUE, GREEN, RED, ORANGE, GREY])
    for i, c in enumerate(names):
        ax.text(i, 100 * rec[c] + 1.5, f"{100 * rec[c]:.0f}%", ha="center")
    ax.set_ylim(0, 105); ax.set_ylabel("recall (%)"); ax.set_title("Fused system: recall per class")
    save(fig, "per_class_recall.png")


def video():
    j = json.loads((REPORTS / "video_frames_owlv2.json").read_text())["videos"]
    names = sorted(j)
    truth = np.array([j[n]["truth"] for n in names])
    s = np.array([[clip_score([f[i] for f in j[n]["frames"]]) for i in range(4)] for n in names])
    pred = np.array(OBJECTS)[s.argmax(1)]
    cm = np.array([[int(((truth == t) & (pred == p)).sum()) for p in OBJECTS] for t in OBJECTS])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for k in range(4):
            ax.text(k, i, cm[i, k], ha="center", va="center", color="white" if cm[i, k] / cm[i].sum() > .5 else "black")
    ax.set_xticks(range(4), OBJECTS, rotation=30); ax.set_yticks(range(4), OBJECTS)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Camera: {100 * np.trace(cm) / cm.sum():.1f}% of {cm.sum()} unseen videos correct")
    ax.spines[:].set_visible(False)
    save(fig, "camera_confusion.png")

    rows = []
    for d, label in (("owlv2", "OWLv2"), ("coco_yolo12s", "YOLOv12-s"), ("skyguard", "YOLO11n drone")):
        p = REPORTS / f"aod4_{d}.json"
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            rows.append((label, {c: r["aod4_test"]["per_class"][c]["AP50"] for c in r["covers"]}))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.26
    for k, (label, d) in enumerate(rows):
        xs = [OBJECTS.index(c) + (k - 1) * w for c in d]
        ax.bar(xs, list(d.values()), w, label=label, color=[BLUE, GREEN, ORANGE][k])
    ax.set_xticks(range(4), OBJECTS); ax.set_ylabel("AP at IoU 0.5"); ax.set_ylim(0, 1)
    ax.set_title("Camera detectors on the AOD-4 test split (2,241 images)"); ax.legend(frameon=False)
    save(fig, "camera_ap.png")


def audio():
    df = pd.read_csv(REPORTS / "audio_features.csv")
    y, s = df["label"].to_numpy(), df[OBJECTS].to_numpy()
    auc = [roc_auc_score(y == c, s[:, i]) for i, c in enumerate(OBJECTS)]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(OBJECTS, auc, color=[BLUE, GREEN, RED, ORANGE])
    for i, a in enumerate(auc):
        ax.text(i, a + 0.01, f"{a:.3f}", ha="center")
    ax.set_ylim(0.5, 1.05); ax.set_ylabel("AUC (one vs rest)")
    ax.set_title(f"Microphone models on {len(df)} unseen clips")
    save(fig, "audio_auc.png")


if __name__ == "__main__":
    fused(); video(); audio()
