"""Extract downloaded archives into data/extracted/<name>/ (skips finished ones)."""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.config import EXTRACTED, RAW  # noqa: E402


def extract(name: str) -> Path:
    src = RAW / f"{name}.zip"
    dest = EXTRACTED / name
    marker = dest / ".done"
    if marker.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        root = dest.resolve()
        for m in z.infolist():
            if not (dest / m.filename).resolve().is_relative_to(root):  # zip-slip guard
                raise ValueError(f"unsafe path in {src.name}: {m.filename}")
        # \\?\ prefix lifts Windows' 260-character path limit (AOD-4 file names are very long)
        long_dest = "\\\\?\\" + str(root) if sys.platform == "win32" else str(root)
        z.extractall(long_dest)
    marker.touch()
    print(f"extracted {name}")
    return dest


if __name__ == "__main__":
    for n in sys.argv[1:]:
        extract(n)
