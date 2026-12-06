# Architecture

```
                 ┌────────────── camera ──────────────┐
 video / image → │ sample ≤ 60 frames → OWLv2 prompts │ → per-class clip evidence ─┐
                 └────────────────────────────────────┘                            │
                                                                                   ├→ Fusion → probabilities → decision
                 ┌────────────── microphone ──────────┐                            │      (5 outcomes)         (alert, review flag,
 audio / video → │ AST (10 s windows) + drone CRNN    │ → per-class clip evidence ─┘                            reasons)
                 └────────────────────────────────────┘
                                   ↓
                    explanations: Grad-CAM (spectrogram), patch activation map (frame)
```

| Module | Responsibility |
|---|---|
| `airshield/video.py` | frame sampling, detector routing, clip-level evidence, annotated video |
| `airshield/detectors.py` | OWLv2 and YOLO wrappers, box merging (NMS), per-class routing |
| `airshield/audio.py` | audio loading, AST window scoring, drone-sound CRNN scoring |
| `airshield/fusion.py` | evidence → calibrated log-odds → probabilities; uncertainty and alert rules |
| `airshield/explain.py` | Grad-CAM for AST, CRNN and YOLO; patch-activation map for OWLv2 |
| `airshield/pipeline.py` | `AirShield.analyse()` — runs everything and returns the result JSON |
| `airshield/cli.py` | command-line entry point |
| `app/server.py` | Flask + waitress web app: upload, one-at-a-time job queue, results, history, security headers |

## Clip evidence

For each class, the per-frame (camera) or per-window (microphone) confidence is reduced to one number: the mean of
the strongest quarter of detections, scaled down when fewer than five frames support it, so one stray frame cannot
trigger a class.

## Fusion

Each sensor’s evidence is divided by a per-class threshold from calibration (1.0 = the level that gave a small
false-alarm rate on non-matching clips). The PyTorch module `FusionNet` computes

```
logit[c] = w_camera · log(camera_c / T_camera_c) + w_mic · log(mic_c / T_mic_c)      logit[nothing] = bias
probabilities = softmax(logits / temperature)
```

A sensor that produced no result contributes nothing, so audio-only, image-only and video-only inputs all work.
Thresholds, weights, bias and temperature are in `models/fusion/calibration.json` and are produced by
`scripts/calibrate_fusion.py` on held-out data.

## Uncertainty and alerts

A clip is flagged for **manual review** when the top probability is below the confidence limit, the top two classes
are within the margin, or the camera and microphone name different objects. Alerts:

| Alert | Meaning |
|---|---|
| `DRONE` | fused result is drone and not uncertain, or drone probability is very high |
| `POSSIBLE_DRONE` | one sensor reports a drone (or drone probability ≥ 0.5) but the fused result does not confirm it |
| `REVIEW` | uncertain, no drone cue |
| `CLEAR` | confident “nothing” or a confident non-drone object |

## Security notes

Uploads are type-checked, size-limited and stored under random job ids; result files are served only from validated
job folders; PyTorch checkpoints load with `weights_only=True`; the server binds to `127.0.0.1` by default.
