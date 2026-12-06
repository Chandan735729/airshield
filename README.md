<div align="center">

# 🛡️ AirShield

**Drone and aerial object detection using video and audio**

Finds **drones, birds, helicopters and airplanes** in video, images and sound, raises a **drone alert**,
sends uncertain cases to **manual review**, and shows **why** with heat maps.

[Showcase page](https://airshield-sainichandan930941-7547s-projects.vercel.app) ·
[Results](docs/RESULTS.md) ·
[Models](docs/MODELS.md) ·
[Architecture](docs/ARCHITECTURE.md) ·
[Usage guide](docs/USAGE.md)

</div>

![AirShield result page: drone alert, per-sensor probabilities, camera and sound heat maps](docs/images/app_result.png)

## Highlights

| | |
|---|---|
| **74.0 %** | overall accuracy of the fused camera + microphone system on unseen data (5 outcomes) |
| **76.5 %** | camera-only accuracy on 285 unseen videos (4 classes) |
| **0.91 – 0.996** | microphone AUC per class on 602 unseen clips |
| **79.9 %** | drone alert recall; unsure cases are flagged for a human instead of guessed |

All numbers are measured on data kept apart from calibration. Full tables and method: [docs/RESULTS.md](docs/RESULTS.md).

## What it does

1. **Camera.** Analyses an image or up to 60 frames of a video with a trained open-vocabulary detector (OWLv2).
2. **Microphone.** Analyses the soundtrack or a separate recording with a trained audio-spectrogram transformer (AST) for airplane, helicopter and bird, plus a dedicated drone-sound model.
3. **Fusion.** A small PyTorch module combines both sensors into probabilities for *airplane, bird, drone, helicopter, nothing*.
4. **Uncertainty.** Low confidence, a close call, or camera/microphone disagreement sends the clip to **manual review**. A drone reported by only one sensor is never dropped (`POSSIBLE_DRONE`).
5. **Explanations.** Grad-CAM heat maps over the spectrogram and a patch-activation map over the frame show what drove the decision.

Alert levels: `DRONE` · `POSSIBLE_DRONE` · `REVIEW` · `CLEAR`.

## Results

<table>
<tr>
<td><img src="docs/images/fused_metrics.png" alt="Fused system metrics"></td>
<td><img src="docs/images/camera_confusion.png" alt="Camera confusion matrix"></td>
</tr>
<tr>
<td><img src="docs/images/audio_auc.png" alt="Microphone AUC per class"></td>
<td><img src="docs/images/camera_ap.png" alt="Camera detectors on AOD-4"></td>
</tr>
</table>

Fused system (mean ± sd over 20 random 50/50 splits, 3,000 test pairs each):

| Metric | Result |
|---|---|
| Overall accuracy (5 outcomes incl. “nothing”) | 74.0 ± 1.6 % |
| Both sensors available | 75.8 ± 2.5 % |
| Camera only / microphone only | 66.4 ± 3.9 % / 74.9 ± 2.3 % |
| Drone alert recall | 79.9 ± 9.3 % |
| False drone alerts on non-drone clips | 17.6 ± 5.2 % |
| Flagged for manual review | 28.6 ± 3.2 % |
| Accuracy of predictions that were not flagged | 79.2 ± 1.6 % |

Datasets: [Svanström drone detection](https://github.com/DroneDetectionThesis/Drone-detection-dataset) (285 videos, 90 audio clips),
[AOD-4](https://data.mendeley.com/datasets/cd5z895tr2) (2,241 test images), [ESC-50](https://github.com/karolpiczak/ESC-50) (audio).
Video and audio test pairs are composed from separate same-class recordings, because no public dataset has
synchronised footage of all four classes. Details and limitations: [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

**Requirements:** Windows, Linux or macOS · Python 3.11 (tested) · about 4 GB of disk for the app, 8 GB more to reproduce the results · an NVIDIA GPU is optional
(≈ 8 s per clip on a laptop GPU, roughly 1 – 2 minutes on CPU).

```bash
# 1. get the code
git clone https://github.com/Chandan735729/airshield.git
cd airshield

# 2. create an environment
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 3. install PyTorch (pick ONE line)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu     # CPU only

# 4. install the rest
pip install -r requirements.txt

# 5. download the models (about 1 GB, one time)
python scripts/download_models.py
```

### Run the web app

```bash
python -m app.server
```

Open <http://127.0.0.1:5000>, choose a video, image or audio file (optionally a separate audio recording) and press **Analyse**.

![Upload page](docs/images/app_home.png)

### Analyse from the command line

```bash
python -m airshield.cli my_clip.mp4 --out results/my_clip
python -m airshield.cli my_clip.mp4 --audio my_clip.wav --out results/my_clip
```

This prints the alert and writes `result.json`, the annotated frame, spectrogram and heat maps to the output folder.

### Use it in your own code

```python
from pathlib import Path
from airshield.pipeline import AirShield

engine = AirShield()                                   # loads the models once
result = engine.analyse(Path("clip.mp4"), None, Path("out"))
print(result["decision"]["alert"], result["decision"]["label"], result["decision"]["confidence"])
```

More options, supported formats and the result format: [docs/USAGE.md](docs/USAGE.md).

## Repository layout

```
airshield/        core library: detectors, audio, fusion, explanations, pipeline, CLI
app/              Flask web application (upload, job queue, results, history)
scripts/          model download, data download, evaluation, calibration, report and figure generation
models/fusion/    calibration.json (the deployed fusion calibration)
reports/          raw measurements the results are built from
docs/             results, models, architecture, usage, related work, figures
tests/            unit and web-app tests (pytest)
```

## Reproduce the results

```bash
python scripts/download_models.py --extras         # comparison detectors
python scripts/download_data.py svanstrom.zip aod4.zip esc50.zip   # datasets (about 2.9 GB)
python scripts/extract.py svanstrom aod4 esc50
python scripts/eval_pretrained_video.py --candidate owlv2 --only aod --out reports/aod4_owlv2.json  # AOD-4 detection
python scripts/video_features.py owlv2           # per-frame camera evidence
python scripts/audio_features.py                 # per-clip microphone evidence
python scripts/calibrate_fusion.py --reps 20     # fusion calibration and held-out evaluation
python scripts/make_report.py                    # docs/RESULTS.md
python scripts/make_figures.py                   # docs/images/*.png
python -m pytest tests -q
```

## Models and credits

AirShield builds on published, openly licensed models; see [docs/MODELS.md](docs/MODELS.md) for sources, licences and
how each is used. Please keep the attribution when you redistribute.

## Limitations

- Drone detection in visible-light video of small, distant objects is the hardest part; this is why the microphone and the manual-review flag matter.
- Fusion was evaluated on pairs composed from separate recordings, not synchronised footage.
- Research prototype; not a certified safety or security system.

## Contributing, citing, licence

See [CONTRIBUTING.md](CONTRIBUTING.md). Cite via [CITATION.cff](CITATION.cff) (GitHub’s “Cite this repository”).
Code is released under the [MIT licence](LICENSE); models and datasets keep their own licences ([docs/MODELS.md](docs/MODELS.md)).
