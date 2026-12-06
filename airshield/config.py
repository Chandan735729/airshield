from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
EXTRACTED = DATA / "extracted"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

# One class order shared by every component. "none" = nothing of interest.
OBJECTS = ["airplane", "bird", "drone", "helicopter"]
CLASSES = OBJECTS + ["none"]

VIDEO_WEIGHTS = MODELS / "video" / "best.pt"
AUDIO_DIR = MODELS / "audio"
AST_PRETRAINED = MODELS / "pretrained" / "ast"
FUSION_WEIGHTS = MODELS / "fusion" / "fusion.pt"

SAMPLE_RATE = 16000
WINDOW_SECONDS = 5.0
HOP_SECONDS = 2.5
SEED = 42
