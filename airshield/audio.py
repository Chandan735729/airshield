"""Audio analysis from existing pretrained models. AirShield does not train any audio model.

* AST fine-tuned on AudioSet (MIT/ast-finetuned-audioset-10-10-0.4593) recognises helicopter,
  fixed-wing aircraft and birds. AudioSet has no drone class.
* A small public CRNN (AntoineNaccache/drone-audio-detector) detects drones.
"""
import importlib.util
import io
import subprocess
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from .config import CLASSES, MODELS, OBJECTS, SAMPLE_RATE

AST_DIR = MODELS / "pretrained" / "ast"
CRNN_DIR = MODELS / "pretrained" / "drone_crnn"
SILENCE_RMS = 1e-4

# AudioSet labels that count as evidence for each AirShield class
AUDIOSET_MAP = {
    "airplane": ["Fixed-wing aircraft, airplane", "Jet engine", "Aircraft"],
    "helicopter": ["Helicopter"],
    "bird": ["Bird", "Bird vocalization, bird call, bird song", "Chirp, tweet", "Crow", "Caw", "Owl",
             "Bird flight, flapping wings"],
}


def _to_mono_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g)
    return np.clip(x, -1, 1).astype(np.float32)


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_audio(source) -> np.ndarray:
    """Path or bytes -> mono 16 kHz float32. Uses ffmpeg for videos and compressed formats.
    Returns an empty array when the file has no audio track."""
    try:
        x, sr = sf.read(io.BytesIO(source) if isinstance(source, bytes) else str(source), dtype="float32")
        return _to_mono_16k(x, sr)
    except (sf.LibsndfileError, RuntimeError):
        if isinstance(source, bytes):
            raise
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(Path(source).resolve()),
                        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), str(wav)], capture_output=True)
        if not wav.exists():
            return np.zeros(0, dtype=np.float32)
        x, sr = sf.read(str(wav), dtype="float32")
    return _to_mono_16k(x, sr)


def tile_to(x: np.ndarray, n: int) -> np.ndarray:
    """Repeat short audio to length n (zero padding would hand the model a duration cue)."""
    if len(x) == 0:
        return np.zeros(n, dtype=np.float32)
    return np.tile(x, int(np.ceil(n / len(x))))[:n] if len(x) < n else x[:n]


def split(x: np.ndarray, length: int, hop: int, max_windows: int = 40) -> list[np.ndarray]:
    if len(x) <= length:
        return [tile_to(x, length)]
    starts = list(range(0, len(x) - length + 1, hop))
    if starts[-1] + length < len(x):
        starts.append(len(x) - length)
    if len(starts) > max_windows:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_windows).astype(int)]
    return [x[s:s + length] for s in starts]


def _load_crnn():
    spec = importlib.util.spec_from_file_location("drone_crnn_model", CRNN_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.DroneClassifier()
    state = torch.load(CRNN_DIR / "drone_classifier_aug_mixed.pt", map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    net.load_state_dict(state, strict=False)
    return net.eval()


class AudioAnalyzer:
    def __init__(self, device: str | None = None):
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        import torchaudio.transforms as T

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.extractor = ASTFeatureExtractor.from_pretrained(AST_DIR)
        self.ast = ASTForAudioClassification.from_pretrained(AST_DIR, torch_dtype=self.dtype).to(self.device).eval()
        names = self.ast.config.id2label
        index = {n: int(i) for i, n in names.items()}
        self.groups = {c: [index[n] for n in labels] for c, labels in AUDIOSET_MAP.items()}
        self.crnn = _load_crnn().to(self.device)
        self.mel = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=512, hop_length=160, n_mels=64,
                                    f_min=50, f_max=5500).to(self.device)
        self.to_db = T.AmplitudeToDB().to(self.device)

    @torch.inference_mode()
    def ast_windows(self, wins: list[np.ndarray], batch: int = 4) -> np.ndarray:
        """-> (n_windows, 527) AudioSet sigmoid probabilities."""
        out = []
        for i in range(0, len(wins), batch):
            feats = self.extractor(wins[i:i + batch], sampling_rate=SAMPLE_RATE, return_tensors="pt")["input_values"]
            logits = self.ast(input_values=feats.to(self.device, self.dtype)).logits.float()
            out.append(torch.sigmoid(logits).cpu())
        return torch.cat(out).numpy()

    @torch.inference_mode()
    def drone_chunks(self, x: np.ndarray) -> np.ndarray:
        """CRNN drone probability for 1 s chunks with 50% overlap."""
        chunks = split(x, SAMPLE_RATE, SAMPLE_RATE // 2, max_windows=120)
        wav = torch.from_numpy(np.stack(chunks)).to(self.device)
        logmel = (self.to_db(self.mel(wav)) + 40) / 40
        return torch.sigmoid(self.crnn(logmel.unsqueeze(1))).squeeze(1).cpu().numpy()

    def analyse(self, x: np.ndarray) -> dict | None:
        """Per-class evidence (0 to 1) for a clip, or None when there is no usable audio."""
        if len(x) < SAMPLE_RATE // 2 or float(np.sqrt(np.mean(x ** 2))) < SILENCE_RMS:
            return None
        win = 10 * SAMPLE_RATE
        wins = split(x, win, win // 2)
        p = self.ast_windows(wins)  # (n, 527)
        per_window = {c: p[:, idx].max(axis=1) for c, idx in self.groups.items()}
        drone_chunks = self.drone_chunks(x)

        def top(v, frac=0.25):  # mean of the strongest windows: a brief event still counts
            v = np.sort(np.asarray(v))[::-1]
            return float(v[:max(1, int(np.ceil(len(v) * frac)))].mean())

        scores = {c: top(per_window[c], 0.5) for c in ("airplane", "bird", "helicopter")}
        scores["drone"] = top(drone_chunks)
        scores["drone_fraction"] = float((drone_chunks > 0.5).mean())
        return {"scores": scores, "seconds": len(x) / SAMPLE_RATE,
                "timeline": [{"start": i * 5.0, **{c: float(per_window[c][i]) for c in per_window}}
                             for i in range(len(wins))],
                "drone_timeline": [float(v) for v in drone_chunks],
                "windows": wins, "window_scores": per_window}
