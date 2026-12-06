"""Build the 5-class audio dataset (airplane, bird, drone, helicopter, none).

Every clip is decoded to mono 16 kHz int16 and appended to
data/processed/audio/<split>.bin with an index in <split>.csv.
Splits are made by recording group (never by window) so no recording is in
two splits. Svanström airport recordings are a held-out external test set.
"""
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from airshield.audio import _to_mono_16k  # noqa: E402
from airshield.config import EXTRACTED, PROCESSED, RAW, SAMPLE_RATE, SEED  # noqa: E402
from extract import extract  # noqa: E402

OUT = PROCESSED / "audio"
MAX_SECONDS = 20
MIN_SECONDS = 0.5
rng = np.random.default_rng(SEED)


def split_of(group: str, val=0.1, test=0.1) -> str:
    h = int(hashlib.md5(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


def cap(rows, n):
    if len(rows) <= n:
        return rows
    idx = rng.choice(len(rows), n, replace=False)
    return [rows[i] for i in sorted(idx)]


# ----- sources: each returns rows {load, label, group, split, source} -----

def esc50():
    root = extract("esc50") / "ESC-50-master"
    meta = pd.read_csv(root / "meta" / "esc50.csv")
    mapping = {"airplane": "airplane", "helicopter": "helicopter", "chirping_birds": "bird", "crow": "bird"}
    skip = {"rooster", "hen"}  # birds, but farmyard calls not relevant to aerial monitoring
    rows = []
    for r in meta.itertuples():
        if r.category in skip:
            continue
        rows.append({"load": root / "audio" / r.filename, "label": mapping.get(r.category, "none"),
                     "group": f"esc:{r.src_file}", "source": "esc50",
                     "split": {4: "val", 5: "test"}.get(r.fold, "train")})
    return rows


def dads():
    rows = []
    for f in sorted(RAW.glob("dads_*.parquet")):
        df = pd.read_parquet(f)
        for i, r in enumerate(df.itertuples()):
            a = r.audio
            path = (a.get("path") or f"{f.stem}_{i}") if isinstance(a, dict) else f"{f.stem}_{i}"
            # group by recording: strip trailing segment numbers from the file name
            stem = Path(path).stem.rstrip("0123456789_-. ")
            group = f"dads:{Path(path).parent.name}/{stem or path}"
            rows.append({"load": a["bytes"], "label": "drone" if r.label == 1 else "none",
                         "group": group, "source": "dads", "split": split_of(group)})
    return rows


def ff1010():
    root = extract("ff1010bird")
    wavs = {p.stem: p for p in root.rglob("*.wav")}
    labels = pd.read_csv(RAW / "ff1010bird_labels.csv")
    rows = []
    for r in labels.itertuples():
        p = wavs.get(str(r.itemid))
        if p is not None:
            g = f"ff:{r.itemid}"
            rows.append({"load": p, "label": "bird" if r.hasbird == 1 else "none", "group": g,
                         "source": "ff1010bird", "split": split_of(g)})
    return rows


def aerosonic():
    meta = pd.read_csv(RAW / "aerosonic_meta.csv")
    roots = [extract("aerosonic_audio"), extract("aerosonic_env")]
    wavs = {p.name: p for r in roots for p in r.rglob("*.wav")}
    rows = []
    for r in meta.to_dict("records"):
        p = wavs.get(r["filename"])
        if p is None:
            continue
        if int(r["class"]) == 1:
            label = "helicopter" if str(r.get("subclass", "")).strip().lower().startswith("heli") or \
                str(r.get("engtype", "")).lower() in {"rotor", "helicopter"} else "airplane"
            group = f"aero:{r.get('hex_id', r['filename'])}:{r.get('date', '')}"
        else:
            label, group = "none", f"aeroenv:{r['filename'][:12]}"
        rows.append({"load": p, "label": label, "group": group, "source": "aerosonic",
                     "split": split_of(group)})
    return rows


def svanstrom():
    root = extract("svanstrom")
    mapping = {"DRONE": "drone", "HELICOPTER": "helicopter", "BACKGROUND": "none"}
    rows = []
    for p in sorted(root.rglob("*.wav")):
        kind = p.stem.split("_")[0].upper()
        if kind in mapping:
            rows.append({"load": p, "label": mapping[kind], "group": f"sv:{p.stem}",
                         "source": "svanstrom", "split": "external"})
    return rows


CAPS = {  # per (source, label, split=train) to keep the classes balanced and the build quick
    ("dads", "drone"): 6000, ("dads", "none"): 2500,
    ("ff1010bird", "bird"): 2500, ("ff1010bird", "none"): 2000,
    ("aerosonic", "none"): 2500,
}


def load(src) -> np.ndarray:
    if isinstance(src, (bytes, bytearray)):
        x, sr = sf.read(io.BytesIO(src), dtype="float32")
    else:
        x, sr = sf.read(str(src), dtype="float32", frames=int(MAX_SECONDS * 48000))
    x = _to_mono_16k(x, sr)[:MAX_SECONDS * SAMPLE_RATE]
    peak = np.abs(x).max() if len(x) else 0
    if peak > 1:
        x = x / peak
    return (x * 32767).astype(np.int16)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for fn in (esc50, dads, ff1010, aerosonic, svanstrom):
        try:
            got = fn()
        except FileNotFoundError as e:
            print(f"skip {fn.__name__}: {e}")
            continue
        print(f"{fn.__name__}: {len(got)} clips")
        rows += got
    df = pd.DataFrame(rows)
    kept = []
    for (source, label, split), g in df.groupby(["source", "label", "split"]):
        recs = g.to_dict("records")
        limit = CAPS.get((source, label))
        if limit:
            limit = limit if split == "train" else max(200, limit // 8)
            recs = cap(recs, limit)
        kept += recs

    summary = []
    for split in ("train", "val", "test", "external"):
        recs = [r for r in kept if r["split"] == split]
        offset, index = 0, []
        with open(OUT / f"{split}.bin", "wb") as f:
            for r in recs:
                try:
                    x = load(r["load"])
                except Exception as e:  # corrupt file in a public dataset
                    print("skip", r["group"], e)
                    continue
                if len(x) < MIN_SECONDS * SAMPLE_RATE:
                    continue
                f.write(x.tobytes())
                index.append({"offset": offset, "length": len(x), "label": r["label"],
                              "source": r["source"], "group": r["group"]})
                offset += len(x)
        idx = pd.DataFrame(index)
        idx.to_csv(OUT / f"{split}.csv", index=False)
        counts = idx.groupby(["label", "source"]).size().rename(split)
        summary.append(counts)
        print(split, len(idx), "clips,", round(offset / SAMPLE_RATE / 3600, 2), "hours")
    table = pd.concat(summary, axis=1).fillna(0).astype(int)
    print(table)
    table.to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    main()
