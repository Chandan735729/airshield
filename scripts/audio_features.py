"""Run the pretrained audio models over labelled clips and save per-clip evidence to CSV.

Sources (all unseen by AirShield, no training involved):
  svanstrom  90 airport clips: drone / helicopter / background
  esc50      airplane / helicopter / bird (chirping_birds, crow) / every other class = none
"""
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.audio import AudioAnalyzer, load_audio  # noqa: E402
from airshield.config import REPORTS  # noqa: E402

SV = Path("C:/as_sv/Data/Audio")
ESC = Path("data/extracted/esc50/ESC-50-master")


def items():
    rows = []
    for p in sorted(SV.glob("*.wav")):
        k = p.stem.split("_")[0].upper()
        rows.append((p, {"DRONE": "drone", "HELICOPTER": "helicopter", "BACKGROUND": "none"}[k], "svanstrom", p.stem))
    meta = pd.read_csv(ESC / "meta" / "esc50.csv")
    mapping = {"airplane": "airplane", "helicopter": "helicopter", "chirping_birds": "bird", "crow": "bird"}
    skip = {"rooster", "hen"}
    none = meta[~meta.category.isin(list(mapping) + list(skip))].groupby("category").head(8)  # 8 clips per other class
    for r in pd.concat([meta[meta.category.isin(mapping)], none]).itertuples():
        rows.append((ESC / "audio" / r.filename, mapping.get(r.category, "none"), "esc50", f"{r.category}/{r.filename}"))
    return rows


if __name__ == "__main__":
    a = AudioAnalyzer()
    out = []
    for path, label, source, name in tqdm(items(), desc="audio"):
        x = load_audio(path)
        ev = a.analyse(x)
        if ev is None:
            continue
        out.append({"name": name, "source": source, "label": label, **ev["scores"]})
    REPORTS.mkdir(exist_ok=True)
    df = pd.DataFrame(out)
    df.to_csv(REPORTS / "audio_features.csv", index=False)
    print(df.groupby(["source", "label"]).size())
    print(df.groupby(["source", "label"])[["airplane", "bird", "helicopter", "drone"]].mean().round(3))
