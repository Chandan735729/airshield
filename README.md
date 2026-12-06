# AirShield — Drone and Aerial Object Detection using Video and Audio

Upload a video, image or audio clip. AirShield finds **drones, birds, helicopters and airplanes**, says how
sure it is, raises a **drone alert**, and flags uncertain cases for **manual review**. It shows *why* with
heat maps over the frame and over the sound spectrogram.

**No model was trained for this project.** It combines published pretrained models and calibrates only a few
numbers (thresholds, a temperature, review limits). Measured results: [docs/RESULTS.md](docs/RESULTS.md).

## How it works

| Stage | Model (pretrained) | Explanation shown |
|---|---|---|
| Camera | OWLv2 open-vocabulary detector (text prompts: drone, quadcopter, bird, airplane, helicopter); YOLO detectors are supported as alternatives | patch-activation heat map |
| Microphone | Audio Spectrogram Transformer fine-tuned on AudioSet (airplane / helicopter / bird) + drone-sound CRNN | Grad-CAM on the spectrogram |
| Fusion | small PyTorch module: sum of calibrated log-odds of both sensors, "nothing there" as reference | probabilities for all 5 outcomes |
| Uncertainty | low confidence, close call, or camera/microphone disagreement → *review*; a one-sensor drone report is never dropped (*POSSIBLE_DRONE*) | reasons listed in the UI |

Alert levels: `DRONE`, `POSSIBLE_DRONE`, `REVIEW`, `CLEAR`.

## Run the demo (Windows, Python 3.11)

```powershell
.\.venv\Scripts\python.exe -m app.server
```

Open http://127.0.0.1:5000, choose a file (optionally a separate audio recording) and press **Analyse**.
A GPU is used when available (a clip takes ≈ 8 s on an RTX-class laptop GPU).

## Reproduce the measurements

```powershell
.\.venv\Scripts\python.exe scripts\video_features.py owlv2        # per-frame evidence (also: skyguard, coco_yolo12s, javvanny)
.\.venv\Scripts\python.exe scripts\audio_features.py              # per-clip audio evidence
.\.venv\Scripts\python.exe scripts\calibrate_fusion.py --reps 20  # fusion calibration + held-out results
.\.venv\Scripts\python.exe scripts\make_report.py                 # writes docs/RESULTS.md
.\.venv\Scripts\python.exe -m pytest tests -q
```

Datasets (Svanström drone detection, AOD-4, ESC-50) and weights are fetched by `scripts/download_data.py`.

## Layout

`airshield/` core library · `app/` Flask web app · `scripts/` evaluation and calibration ·
`models/` weights and `fusion/calibration.json` · `reports/` raw measurements · `docs/` results and related work ·
`scripts/unused_training/` earlier training scripts, not used.

## Licences and cautions

Some weights are AGPL (Ultralytics YOLO) and the AeroSonicDB data set is non-commercial; check before any
commercial use. This is a research prototype, not a certified safety system.
