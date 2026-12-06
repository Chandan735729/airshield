"""Download the model weights AirShield runs on (about 1 GB) into models/pretrained/.

python scripts/download_models.py            # the three models the app needs
python scripts/download_models.py --extras   # also the comparison detectors used by scripts/eval_*.py
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

PRETRAINED = Path(__file__).resolve().parents[1] / "models" / "pretrained"

REQUIRED = [
    # (Hugging Face repo, folder, files)
    ("google/owlv2-base-patch16-ensemble", "owlv2", None),
    ("MIT/ast-finetuned-audioset-10-10-0.4593", "ast", ["config.json", "preprocessor_config.json", "model.safetensors"]),
    ("AntoineNaccache/drone-audio-detector", "drone_crnn",
     ["drone_classifier_aug_mixed.pt", "model.py", "config.yaml", "README.md"]),
]
EXTRAS = [("SkyGuardAI/drone-detection-yolov11", "skyguard", ["best.pt"]),
          ("Javvanny/yolov8m_flying_objects_detection", "javvanny", None)]


def get(repo, folder, files):
    print(f"[get ] {repo} -> models/pretrained/{folder}", flush=True)
    snapshot_download(repo, local_dir=PRETRAINED / folder, allow_patterns=files)


if __name__ == "__main__":
    for item in REQUIRED + (EXTRAS if "--extras" in sys.argv else []):
        get(*item)
    print("Done. Start the app with: python -m app.server")
