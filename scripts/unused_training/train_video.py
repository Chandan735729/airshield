"""Fine-tune YOLOv12 on the prepared aerial-object dataset.

python scripts/train_video.py [--model yolo12s.pt] [--epochs 60] [--batch 16] [--resume]
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.config import MODELS, PROCESSED, ROOT, SEED, VIDEO_WEIGHTS  # noqa: E402

RUN = ROOT / "runs" / "video"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo12s.pt")
    p.add_argument("--epochs", type=int, default=60)
    # RTX 3050 6 GB: batch 8 peaks at 2.7 GiB; batch 16 peaks at 5.35 GiB and spills to system RAM (5x slower)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--name", default="yolo12s")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    from ultralytics import YOLO

    if a.resume:
        model = YOLO(str(RUN / a.name / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        (MODELS / "pretrained").mkdir(parents=True, exist_ok=True)
        model = YOLO(str(MODELS / "pretrained" / a.model) if (MODELS / "pretrained" / a.model).exists() else a.model)
        model.train(
            data=str(PROCESSED / "video" / "data.yaml"),
            epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, fraction=a.fraction,
            device=0, workers=4, cache=False,  # 16 GB RAM: each Windows worker loads its own torch copy amp=True, seed=SEED, deterministic=False,
            project=str(RUN), name=a.name, exist_ok=True,
            optimizer="AdamW", lr0=0.001, cos_lr=True, warmup_epochs=2, patience=12,
            # aerial targets: keep small objects, add flips/scale, no vertical flips (sky is up)
            mosaic=1.0, close_mosaic=8, mixup=0.05, scale=0.5, fliplr=0.5, flipud=0.0,
            hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, degrees=5.0,
            plots=True, verbose=True,
        )
    best = RUN / a.name / "weights" / "best.pt"
    VIDEO_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, VIDEO_WEIGHTS)
    print(f"Saved {VIDEO_WEIGHTS}")


if __name__ == "__main__":
    main()
