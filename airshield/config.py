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

SAMPLE_RATE = 16000


def _dataset(env: str, *candidates: Path) -> Path:
    """Dataset folder: $ENV override, else the first candidate that exists, else the last candidate."""
    import os
    if os.environ.get(env):
        return Path(os.environ[env])
    return next((c for c in candidates if c.exists()), candidates[-1])


# Short junction paths (e.g. C:/as_sv) avoid the Windows 260-character path limit; plain paths work elsewhere.
_sv = sorted((EXTRACTED / "svanstrom").glob("*/Data"))
SVANSTROM = _dataset("SVANSTROM_DIR", Path("C:/as_sv/Data"), *_sv, EXTRACTED / "svanstrom" / "Data")
AOD4 = _dataset("AOD4_DIR", Path("C:/as_aod4"), EXTRACTED / "aod4" / "AOD 4")
ESC50 = _dataset("ESC50_DIR", EXTRACTED / "esc50" / "ESC-50-master")
