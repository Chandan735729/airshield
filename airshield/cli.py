"""Command-line analysis.   python -m airshield.cli clip.mp4 [--audio sound.wav] [--out results/clip1]"""
import argparse
import json
from pathlib import Path

from .pipeline import AirShield


def main():
    ap = argparse.ArgumentParser(description="Analyse a video / image / audio file with AirShield.")
    ap.add_argument("media", type=Path, help="video, image or audio file")
    ap.add_argument("--audio", type=Path, help="separate audio recording (optional)")
    ap.add_argument("--out", type=Path, default=Path("results"), help="folder for result.json, frames and heat maps")
    a = ap.parse_args()
    suffix = a.media.suffix.lower()
    from .pipeline import AUDIO_SUFFIXES
    video, audio = (None, a.media) if suffix in AUDIO_SUFFIXES else (a.media, a.audio)
    result = AirShield().analyse(video, audio, a.out)
    (a.out / "result.json").write_text(json.dumps(result, indent=2))
    d = result["decision"]
    print(f"{d['alert']}: {d['label']} ({d['confidence']:.1%})" + (" - flagged for review" if d["uncertain"] else ""))
    for r in d["reasons"]:
        print("  -", r)
    print("Details and heat maps in", a.out.resolve())


if __name__ == "__main__":
    main()
