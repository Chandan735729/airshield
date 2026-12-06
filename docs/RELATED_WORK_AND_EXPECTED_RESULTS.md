# AirShield: related work and expected results

Research date: 2026-12-06. "Reported" numbers come from the sources linked below. "Estimate" means my own
reasoning from those numbers, not a measurement. Nothing here has been measured on AirShield yet.

## 1. Comparable projects and what they report

### Video: drone / bird / airplane / helicopter detection

| Work | Data | Model | Reported result | How far to trust it |
|---|---|---|---|---|
| [Real-Time Flying Object Detection with YOLOv8](https://arxiv.org/html/2305.09972v2) (Georgia Tech) | Generalized: 15,064 images, 40 classes | YOLOv8-m, COCO-pretrained, 163 epochs | mAP50 79.2%, mAP50-95 68.5%, about 50 fps at 1080p | Validation split only, no test split |
| Same paper, refined model | 11,998 images, drone / helicopter / airplane (birds unlabelled) | YOLOv8-m, 199 epochs | mAP50 99.1%, mAP50-95 83.5%, precision 98.7%, recall 98.8% | Optimistic. Few distinct backgrounds, birds excluded, authors state this limitation |
| [Javvanny/yolov8m_flying_objects_detection](https://huggingface.co/Javvanny/yolov8m_flying_objects_detection) (MIT, same 4 classes) | Not stated | YOLOv8-m | Class accuracy: airplane 99%, drone 85%, bird 68%, helicopter 67%. Bird and helicopter confuse each other | Self-reported confusion matrix, no dataset or mAP given |
| [Svanström et al., Drones 2022](https://arxiv.org/abs/2207.01927) | Own airport recordings | YOLOv2 | F1 0.78 visible, 0.76 infrared | Older detector; full paper not readable here |
| [AOD-4 dataset paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11372627/) | 22,516 images, 31,600 boxes | none | No benchmark published | n/a |

Pattern: airplane is easy, drone is good, bird and helicopter are the weak pair. Scores near 99% come from narrow data.

### Audio: drone and aircraft sound classification

| Work | Reported result | Evaluation | Trust |
|---|---|---|---|
| [Al-Emadi et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8348319) | Binary: CNN 96.4%, CRNN 94.7%, RNN 75.0%. Multiclass: CNN 92.9%. **Unseen drone type: about 49% (54% with GAN data)** | Random 70/30 split; small indoor set | Low for field use. The unseen-drone figure is the honest one |
| [AUDRON 2025](https://arxiv.org/html/2512.20407v2) | 98.5% binary, 97.1% multiclass | Same validation set used to pick the checkpoint, no external test | Optimistic |
| [HF drone-audio-detector](https://huggingface.co/AntoineNaccache/drone-audio-detector) (CRNN, DADS data) | 99.9% accuracy, recall 0.996 down to 0 dB wind noise | Held-out split of its own dataset; drone vs not-drone only; not tested on helicopters or aircraft | Ceiling, not field performance |
| [Berg et al. 2025](https://arxiv.org/html/2505.23782v1) | AST 96.3%, CNN 95.4% (5-fold); AST with only the classifier head trained: 97.8% | Private 9-class set, random splits | Small data; shows AST needs little training |
| [Reuter et al. 2026, Fraunhofer IDMT](https://arxiv.org/html/2605.31329) | AudioSet-pretrained detector, drone recall at 1% false alarms: 0.92 same session, **0.89 unseen session, 0.78 to 0.83 different sites and microphones**. Training from scratch: 0.86 / 0.82 / 0.70. Range: 0.99 at 0-50 m, 0.81 at 50-100 m, 0.52-0.58 at 100-150 m, about 0 beyond 200 m | Separate unseen sessions and sites, 10 seeds | **Best evidence available.** Pretraining is the main factor |
| [AeroSonicDB](https://arxiv.org/abs/2311.06368) | Baselines exist but numbers not retrieved | n/a | Helicopter audio is only a few minutes |

Pattern: same-dataset scores are 96 to 99.9%. On unseen recordings they fall to roughly 50 to 90%. Pretraining narrows the gap.

### Audio-visual fusion

| Work | Reported result | Trust |
|---|---|---|
| [Svanström et al.](https://arxiv.org/abs/2111.01888) | Audio alone F1 0.93; visible camera 0.78; fusion reduces false alarms (fused number not retrieved) | Same airport data |
| [WAVE-DETR](https://arxiv.org/html/2509.09859v1) | Adding audio to RGB: +3 to 6% mAP overall, **+11 to 15% on small/far drones**, 2 to 8% on medium and large | Own dataset; baseline and initialisation differ, so some gain is confounded |
| [Multimodal Transformer 2025](https://arxiv.org/html/2511.15312v1) | 98.1% accuracy on airplane / background / bird / drone / helicopter (audio + RGB + IR + radar) | About 160 test samples from pooled data, resampled to 200 per modality. Weak evidence |
| [Alla et al., WiSec 2024](https://researchr.org/publication/AllaOLL24) (your reference 3) | CRNN + YOLOv5 fusion; numbers not retrieved | n/a |

Pattern: fusion helps most when the object is small or far, and cuts false alarms. No paper tests on genuinely unseen data.

## 2. Estimates for AirShield (my reasoning, not measurements)

| Component | Same-source test set | Unseen data (e.g. Svanström) | Basis |
|---|---|---|---|
| Video, YOLOv12-s, mAP50 | 0.85 to 0.93 | clip accuracy about 75 to 88% | Between the 79% (many classes) and 99% (narrow) YOLOv8 results; AOD-4 mixes YouTube, Anti-UAV and Roboflow images |
| Video, weakest classes | bird and helicopter, 70 to 85% | lower | Javvanny confusion matrix |
| Audio, AST fine-tuned, 5 classes | 95 to 98% | 80 to 92% for drone / helicopter / background | AST 96 to 98% in Berg; Fraunhofer shows the unseen drop |
| Audio, bird and airplane | weaker than drone | uncertain | Bird audio mostly from one source; AeroSonicDB helicopter data is tiny |
| Fusion, composed pairs | 92 to 97% | 88 to 95% | Better than either alone when one sensor misses; capped by the weaker sensor |
| Drone alert recall | 93 to 98% | 85 to 95% | Alert fires on a strong cue from either sensor |
| Drone false alarms | 1 to 5% | 3 to 10% | Fraunhofer FPR 1 to 5% on unseen noise |

Caveat on the fusion row: public data has no synchronised video and audio for all four classes, so our fusion
network is trained and tested on pairs composed by class from separate sources. That measures the combining logic,
not real-world sensor agreement. State this in the report.

## 3. Using existing trained models instead of training

| Option | Cost | What it gives |
|---|---|---|
| Javvanny YOLOv8-m 4-class weights (MIT) | Download, evaluate | A working 4-class detector today; we measure it ourselves on AOD-4 and Svanström |
| YOLOv12-s fine-tuned briefly (about 10 to 15 epochs, batch 8) | A few hours on the RTX 3050 | Matches your abstract's model; this is a time estimate, not measured |
| AST with only the classifier head trained | About 30 to 60 minutes | 97.8% in Berg et al.; backbone already pretrained |
| HF CRNN drone detector | Download | Drone vs not-drone only; useful as a second opinion for the drone alert |

Recommended: evaluate pretrained weights first, fine-tune only where the measured gap is large, and always report
numbers on the held-out Svanström data rather than the same-dataset split.
