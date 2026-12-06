"""Build docs/RESULTS.md from the measured files in reports/ (no numbers are typed by hand).

python scripts/make_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.config import CLASSES, OBJECTS, REPORTS  # noqa: E402
from airshield.fusion import clip_score, load_calibration  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"owlv2": "OWLv2 (zero-shot)", "coco_yolo12s": "YOLOv12-s (COCO)", "skyguard": "YOLO11n drone (SkyGuardAI)",
         "javvanny": "YOLO drone/bird/heli/plane (Javvanny)"}


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def pm(d):
    return f"{100 * d['mean']:.1f} ± {100 * d['sd']:.1f}%"


def video_section():
    lines = ["## 1. Camera (video) detectors — all pretrained, none trained here\n"]
    # (a) AOD-4 box detection
    rows = []
    for d in ("owlv2", "coco_yolo12s", "skyguard"):
        p = REPORTS / f"aod4_{d}.json"
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            pc = j["aod4_test"]["per_class"]
            rows.append([NAMES[d]] + [f"{pc[c]['AP50']:.3f}" if c in j["covers"] else "–" for c in OBJECTS]
                        + [str(j["aod4_test"].get("images", ""))])
    if rows:
        lines += ["### 1a. Object detection on the AOD-4 test split (boxes, AP at IoU 0.5)\n",
                  table(["Detector"] + OBJECTS + ["images"], rows),
                  "\nDetectors were never fitted to AOD-4. “–” = the detector has no such class.\n"]
    # (b) Svanström clip-level
    vs, truth = {}, None
    for d in NAMES:
        p = REPORTS / f"video_frames_{d}.json"
        if p.exists():
            j = json.loads(p.read_text())
            names = sorted(j["videos"])
            truth = np.array([j["videos"][n]["truth"] for n in names])
            vs[d] = (np.array([[clip_score([f[i] for f in j["videos"][n]["frames"]]) for i in range(4)] for n in names]),
                     set(j["covers"]))
    rows = []
    for d, (s, cov) in vs.items():
        rows.append([NAMES[d]] + [f"{roc_auc_score(truth == c, s[:, i]):.3f}" if c in cov else "–"
                                  for i, c in enumerate(OBJECTS)])
    lines += [f"### 1b. Clip-level ranking quality on {len(truth)} unseen Svanström videos (AUC, 1.0 = perfect)\n",
              table(["Detector"] + OBJECTS, rows), ""]
    s, _ = vs["owlv2"]
    pred = np.array(OBJECTS)[s.argmax(1)]
    acc = float((pred == truth).mean())
    lines += [f"### 1c. OWLv2 clip classification (highest-scoring class per video): **{pct(acc)}** accuracy "
              f"on {len(truth)} unseen videos\n"]
    conf = [[int(((truth == t) & (pred == p)).sum()) for p in OBJECTS] for t in OBJECTS]
    lines += [table(["true \\ predicted"] + OBJECTS, [[t] + r for t, r in zip(OBJECTS, conf)]), ""]
    return "\n".join(lines)


def audio_section():
    df = pd.read_csv(REPORTS / "audio_features.csv")
    y, s = df["label"].to_numpy(), df[OBJECTS].to_numpy()
    rows = []
    for i, c in enumerate(OBJECTS):
        rows.append([c, int((y == c).sum()), f"{roc_auc_score(y == c, s[:, i]):.3f}"])
    lines = ["## 2. Microphone (audio) detectors — AST (AudioSet) and drone CRNN, no training\n",
             f"{len(df)} clips never used to fit anything but a threshold: Svanström drone / helicopter / background "
             "recordings and ESC-50 airplane / helicopter / bird / other-sound clips.\n",
             table(["Class", "clips", "AUC (one-vs-rest)"], rows), ""]
    return "\n".join(lines)


def fusion_section():
    f = json.loads((REPORTS / "fusion_results.json").read_text())
    s = f["held_out_summary"]
    cal = load_calibration()
    lines = [f"## 3. Fused system (camera + microphone + uncertainty flag)\n",
             f"Evaluated {f['repetitions']} times on random 50/50 splits of {f['videos']} videos and {f['audio_clips']} "
             "audio clips; thresholds were fitted on one half and scored on the other half (mean ± sd). "
             "3,000 test pairs per repetition, composed from same-class clips (no public dataset has synchronised "
             "video and audio for all four classes).\n",
             table(["Metric", "Result"], [
                 ["Overall accuracy (5 classes incl. “nothing”)", pm(s["accuracy"])],
                 ["Balanced accuracy", pm(s["balanced_accuracy"])],
                 ["Accuracy on pairs with both sensors", pm(s["accuracy_both"])],
                 ["Accuracy, camera only", pm(s["accuracy_video_only"])],
                 ["Accuracy, microphone only", pm(s["accuracy_audio_only"])],
                 ["Drone alert recall (DRONE or POSSIBLE_DRONE)", pm(s["drone_alert_recall"])],
                 ["Confirmed-drone recall (DRONE only)", pm(s["drone_strict_recall"])],
                 ["False drone alerts on non-drone clips", pm(s["drone_false_alarm_rate"])],
                 ["Flagged for manual review", pm(s["flagged_for_review"])],
                 ["Accuracy of the predictions that were not flagged", pm(s["accepted_accuracy"])],
             ]), "",
             "Per-class recall: " + ", ".join(f"{c} {pct(s['per_class_recall'][c])}" for c in CLASSES) + ".\n",
             f"Deployed calibration: detector per class = {cal['video_route']}, temperature {cal['temperature']}, "
             f"review thresholds confidence ≥ {cal['min_confidence']:.2f}, margin ≥ {cal['min_margin']:.2f}.\n"]
    return "\n".join(lines)


def main():
    text = ["# AirShield — measured results (pretrained models only, no training)\n",
            "Generated by `scripts/make_report.py` from the files in `reports/`. Every number was measured on data the "
            "models were not tuned on; see Limitations.\n",
            video_section(), audio_section(), fusion_section(),
            "## 4. Limitations (please state these when presenting)\n",
            "- No model was trained or fine-tuned. Only thresholds, a temperature and review limits were calibrated.\n"
            "- Video and audio test pairs are composed from separate recordings of the same class; real synchronised "
            "footage would behave differently (usually better, since the sensors then see the same event).\n"
            "- The camera data are visible-light clips of small, distant objects; drone detection from video is the "
            "weakest part, which is why audio and the manual-review flag matter.\n"
            "- AudioSet has no drone class; drone sound uses a separate CRNN trained by its authors on other data.\n"
            "- Published numbers for related work (e.g. 96% for a trained binary drone-sound CNN) come from "
            "in-distribution test sets and are not comparable with these unseen-data figures.\n"]
    out = ROOT / "docs" / "RESULTS.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(text), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
