"""Download every public dataset / pretrained model AirShield needs.

Some hosts (Mendeley, Zenodo, archive.org) throttle each connection, so large
files are fetched as many parallel byte ranges. Interrupted downloads resume.
Usage: python scripts/download_data.py [name ...]
"""
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CHUNK = 2 * 1024 * 1024
UA = {"User-Agent": "airshield-downloader/1.0"}

ZEN = "https://zenodo.org/records"
FILES = {
    "aod4.zip": "https://data.mendeley.com/public-files/datasets/cd5z895tr2/files/fb36418a-ca4d-4628-8e42-c6e5b2575ac2/file_downloaded",
    "svanstrom.zip": f"{ZEN}/5500576/files/DroneDetectionThesis/Drone-detection-dataset-v1.0.0.zip?download=1",
    "aerosonic_audio.zip": f"{ZEN}/10215080/files/audio.zip?download=1",
    "aerosonic_env.zip": f"{ZEN}/10215080/files/env_audio.zip?download=1",
    "aerosonic_meta.csv": f"{ZEN}/10215080/files/sample_meta.csv?download=1",
    "aerosonic_env_classes.csv": f"{ZEN}/10215080/files/environment_class_mappings.csv?download=1",
    "esc50.zip": "https://codeload.github.com/karolpiczak/ESC-50/zip/refs/heads/master",
    "ff1010bird.zip": "https://archive.org/download/ff1010bird/ff1010bird_wav.zip",
    "ff1010bird_labels.csv": "https://ndownloader.figshare.com/files/10853303",
}
DADS = "https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples/resolve/main/data/train-{:05d}-of-00039.parquet"
for i in (0, 2, 3):
    FILES[f"dads_{i:02d}.parquet"] = DADS.format(i)


def open_url(url, start=None, end=None, timeout=60):
    headers = dict(UA)
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def probe(url):
    """Return (final_url, size or None if ranges unsupported)."""
    with open_url(url, 0, 0) as r:
        final = r.geturl()
        cr = r.headers.get("Content-Range")
        if r.status == 206 and cr and "/" in cr and cr.split("/")[1].isdigit():
            return final, int(cr.split("/")[1])
    return final, None


def simple(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open_url(url, timeout=120) as r, open(tmp, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    tmp.replace(dest)


def ranged(url, dest, size, workers):
    part, state_file = dest.with_suffix(dest.suffix + ".part"), dest.with_suffix(dest.suffix + ".chunks")
    done = set(json.loads(state_file.read_text())) if state_file.exists() and part.exists() else set()
    if not part.exists():
        with open(part, "wb") as f:
            f.truncate(size)
    todo = [i for i in range((size + CHUNK - 1) // CHUNK) if i not in done]
    lock = threading.Lock()
    got = [len(done) * CHUNK]
    t0 = time.time()

    def fetch(i):
        start, end = i * CHUNK, min(size, (i + 1) * CHUNK) - 1
        for attempt in range(30):
            try:
                with open_url(url, start, end) as r:
                    data = r.read()
                if len(data) != end - start + 1:
                    raise IOError("short read")
                with lock:
                    with open(part, "r+b") as f:
                        f.seek(start)
                        f.write(data)
                    done.add(i)
                    got[0] += len(data)
                    if len(done) % 10 == 0:
                        state_file.write_text(json.dumps(sorted(done)))
                return
            except Exception:
                time.sleep(min(30, 2 + attempt * 2))
        raise IOError(f"chunk {i} failed")

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(fetch, i) for i in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            fut.result()
            if n % 50 == 0:
                rate = (got[0] - (size - len(todo) * CHUNK)) / max(1, time.time() - t0) / 1e6
                print(f"   {dest.name}: {got[0] / size:5.1%}  {rate:.1f} MB/s", flush=True)
    part.replace(dest)
    state_file.unlink(missing_ok=True)


def fetch(name, url, workers=64):
    dest = RAW / name
    if dest.exists():
        print(f"[skip] {name}", flush=True)
        return True
    try:
        final, size = probe(url)
        print(f"[get ] {name} ({size / 1e6:.0f} MB)" if size else f"[get ] {name}", flush=True)
        if size and size > 3 * CHUNK:
            ranged(final, dest, size, workers)
        else:
            simple(url, dest)
        print(f"[ok  ] {name} {dest.stat().st_size / 1e6:.0f} MB", flush=True)
        return True
    except Exception as e:
        print(f"[FAIL] {name}: {e}", flush=True)
        return False


def fetch_models():
    from huggingface_hub import snapshot_download
    snapshot_download("MIT/ast-finetuned-audioset-10-10-0.4593",
                      local_dir=ROOT / "models" / "pretrained" / "ast",
                      allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
    print("[ok  ] AST weights", flush=True)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")] or list(FILES)
    failed = [n for n in wanted if n in FILES and not fetch(n, FILES[n])]
    if "models" in wanted or (not sys.argv[1:] or "--models" in sys.argv):
        fetch_models()
    print("FAILED: " + " ".join(failed) if failed else "All downloads complete.", flush=True)
    sys.exit(1 if failed else 0)
