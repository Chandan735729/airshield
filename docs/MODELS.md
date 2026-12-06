# Models, datasets and licences

## Models used by the application

`python scripts/download_models.py` downloads these into `models/pretrained/` (about 1 GB).

| Role | Model | Source | Licence | Size |
|---|---|---|---|---|
| Camera: finds drone, bird, airplane, helicopter from text prompts | OWLv2 (base, patch 16, ensemble) | [google/owlv2-base-patch16-ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble) | Apache-2.0 | 620 MB |
| Microphone: airplane, helicopter, bird sounds | Audio Spectrogram Transformer fine-tuned on AudioSet | [MIT/ast-finetuned-audioset-10-10-0.4593](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | BSD-3-Clause | 346 MB |
| Microphone: drone sound | CRNN drone-sound classifier | [AntoineNaccache/drone-audio-detector](https://huggingface.co/AntoineNaccache/drone-audio-detector) | MIT | 8 MB |
| Fusion | Calibrated log-odds fusion (PyTorch module) | this repository, `models/fusion/calibration.json` | MIT | < 1 KB |

How they are used:

- **OWLv2** is queried with the prompts *a drone, a quadcopter, a bird, an airplane, a helicopter*.
- **AST** scores 10-second windows (5-second hop). AudioSet labels map to classes: airplane = fixed-wing aircraft, jet engine, aircraft; helicopter = helicopter; bird = bird, bird vocalization, chirp/tweet, crow, caw, owl, bird flight.
- **Drone-sound CRNN** scores 1-second chunks; the strongest chunks give the clip score.

## Optional comparison detectors (`--extras`)

Used only by the evaluation scripts to produce the comparison tables in [RESULTS.md](RESULTS.md).

| Model | Source | Licence |
|---|---|---|
| YOLOv12-s (COCO) | [Ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| YOLO11n drone detector | [SkyGuardAI/drone-detection-yolov11](https://huggingface.co/SkyGuardAI/drone-detection-yolov11) | MIT |
| YOLOv8-m flying objects | [Javvanny/yolov8m_flying_objects_detection](https://huggingface.co/Javvanny/yolov8m_flying_objects_detection) | MIT |

## Datasets (evaluation and calibration only)

| Dataset | Used for | Source | Licence |
|---|---|---|---|
| Svanström drone detection | unseen video and audio of drones, helicopters, airplanes, birds, background | [GitHub](https://github.com/DroneDetectionThesis/Drone-detection-dataset) | CC0 |
| AOD-4 | camera detection on 2,241 test images | [Mendeley Data](https://data.mendeley.com/datasets/cd5z895tr2) | see dataset page |
| ESC-50 | airplane, helicopter, bird and other-sound clips | [GitHub](https://github.com/karolpiczak/ESC-50) | CC BY-NC 3.0 |

Datasets are not redistributed in this repository.

## Licence notes

- AirShield's own code is MIT. The application downloads the models above from their original sources; each keeps its own licence.
- ESC-50 is non-commercial. YOLO weights from Ultralytics are AGPL-3.0. Check the licences before any commercial use.

## Verified downloads

Weights are loaded with safe formats (`safetensors`, or PyTorch checkpoints loaded with `weights_only=True`).
`scripts/scan_pickle.py` lists every global in a `.pt` file and flags dangerous ones; run it on any checkpoint you add.
