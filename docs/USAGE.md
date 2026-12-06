# Usage guide

## 1. Install on a laptop

Follow the **Quick start** in the [README](../README.md). In short: create a virtual environment, install PyTorch
(CUDA build for an NVIDIA GPU, CPU build otherwise), `pip install -r requirements.txt`, then
`python scripts/download_models.py`.

| Hardware | Speed per clip | Notes |
|---|---|---|
| NVIDIA laptop GPU (4 GB+) | ≈ 8 s | models run in half precision |
| CPU only | ≈ 1 – 2 min | works everywhere; close other heavy programs |

`python -m app.server` reports missing models on the page and at `/api/health`; fix them with
`python scripts/download_models.py`.

## 2. Inputs

| Input | Formats |
|---|---|
| Video (camera + its soundtrack) | `.mp4 .avi .mov .mkv .webm` |
| Image (camera only) | `.jpg .jpeg .png .bmp .webp` |
| Audio (microphone only) | `.wav .mp3 .flac .ogg .m4a .aac` |
| Video plus a separate recording | choose both in the web form, or `--audio` on the command line |

Uploads up to 200 MB. Up to 60 frames per video are analysed, evenly spaced.

## 3. Reading the result

| Field | Meaning |
|---|---|
| `decision.alert` | `DRONE`, `POSSIBLE_DRONE`, `REVIEW` or `CLEAR` |
| `decision.label` / `confidence` | most likely outcome (airplane, bird, drone, helicopter, none) and its fused probability |
| `decision.uncertain` / `reasons` | true when a human should look, with the reasons |
| `decision.probs` | probability of all five outcomes |
| `video.scores`, `audio.scores` | each sensor’s own evidence on a 0–1 scale (0.5 = at its detection threshold) |
| `files` | generated images / annotated video, served at `/results/<job id>/<file>` |

Example (abridged):

```json
{
  "decision": {"alert": "DRONE", "label": "drone", "confidence": 0.93, "uncertain": false, "reasons": [],
               "probs": {"airplane": 0.008, "bird": 0.000, "drone": 0.931, "helicopter": 0.005, "none": 0.055}},
  "video": {"label": "drone", "confidence": 0.62, "frames_analysed": 60},
  "audio": {"label": "drone", "confidence": 0.97},
  "files": {"frame": "frame.jpg", "video_cam": "video_cam.jpg", "spectrogram": "spectrogram.jpg", "audio_cam": "audio_cam.jpg"}
}
```

A finished analysis can be reopened with `http://127.0.0.1:5000/#<job id>`.

## 4. HTTP API

| Method and path | Purpose |
|---|---|
| `POST /api/analyse` (form fields `media`, optional `audio`) | start a job → `{"id": "..."}` |
| `GET /api/jobs/<id>` | `{"status": "queued|running|done|error", "result": {...}}` |
| `GET /api/history` | recent analyses |
| `GET /api/health` | `{"ready": true}` or the list of missing models |

```bash
curl -F "media=@clip.mp4" -F "audio=@clip.wav" http://127.0.0.1:5000/api/analyse
```

## 5. Python

```python
from pathlib import Path
from airshield.pipeline import AirShield

engine = AirShield()
result = engine.analyse(video_path=Path("clip.mp4"), audio_path=None, out_dir=Path("out"))
```

Pass `video_path=None` with an audio file for microphone-only analysis.

## 6. Re-calibrating on your own data

`scripts/video_features.py` and `scripts/audio_features.py` write per-clip evidence to `reports/`;
`scripts/calibrate_fusion.py` turns it into `models/fusion/calibration.json` and measures held-out accuracy.
Adapt the data readers in those scripts to your folder layout.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| “Models not ready” on the page | `python scripts/download_models.py` |
| `CUDA out of memory` | close other GPU programs, or run on CPU: `CUDA_VISIBLE_DEVICES="" python -m app.server` (PowerShell: `$env:CUDA_VISIBLE_DEVICES=""`) |
| Slow first request | models load on first use, later requests are faster |
| Audio missing from a video | the video has no audio track; the decision then relies on the camera |
| Windows “path too long” when extracting datasets | clone the repository to a short path such as `C:\airshield` |
