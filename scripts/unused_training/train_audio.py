"""Fine-tune the AudioSet-pretrained Audio Spectrogram Transformer on 5 classes.

Input: data/processed/audio/{train,val,test}.npy (int16, 16 kHz, clips concatenated)
       data/processed/audio/{split}.csv (offset,length,label,source,group)
python scripts/train_audio.py [--epochs 6] [--batch 12]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.audio import WINDOW, fill_window, normalise  # noqa: E402
from airshield.config import AST_PRETRAINED, AUDIO_DIR, CLASSES, PROCESSED, REPORTS, SAMPLE_RATE, SEED  # noqa: E402

AUD = PROCESSED / "audio"
MAX_FRAMES = 512  # 5.12 s of 10 ms frames


class Clips:
    def __init__(self, split):
        self.meta = pd.read_csv(AUD / f"{split}.csv")
        self.data = np.memmap(AUD / f"{split}.bin", dtype=np.int16, mode="r")
        self.y = self.meta["label"].map(CLASSES.index).to_numpy()

    def clip(self, i) -> np.ndarray:
        o, n = int(self.meta.offset[i]), int(self.meta.length[i])
        return np.asarray(self.data[o:o + n], dtype=np.float32) / 32768.0


class TrainSet(Dataset):
    """Random 5 s crops with background mixing, gain and pitch-free time shifts."""

    def __init__(self, clips: Clips, extractor):
        self.c, self.ex = clips, extractor
        self.none_idx = np.where(clips.y == CLASSES.index("none"))[0]

    def __len__(self):
        return len(self.c.y)

    def crop(self, x):
        if len(x) > WINDOW:
            s = random.randint(0, len(x) - WINDOW)
            x = x[s:s + WINDOW]
        else:
            x = np.roll(fill_window(x), random.randint(0, WINDOW))
        return x

    def __getitem__(self, i):
        x = normalise(self.crop(self.c.clip(i)))
        y = int(self.c.y[i])
        if random.random() < 0.6:  # real scenes are noisy: mix in a background recording
            bg = normalise(self.crop(self.c.clip(int(random.choice(self.none_idx)))))
            snr = random.uniform(-3, 20) if y != CLASSES.index("none") else random.uniform(-5, 5)
            x = x + bg * 10 ** (-snr / 20)
        if random.random() < 0.3:  # cheap microphone colouration: random first-order filter
            a = random.uniform(-0.9, 0.9)
            x = np.append(x[0], x[1:] - a * x[:-1]).astype(np.float32)
        x = normalise(x)
        feat = self.ex(x, sampling_rate=SAMPLE_RATE, return_tensors="pt")["input_values"][0]
        # SpecAugment
        for _ in range(2):
            w = random.randint(0, 20)
            f0 = random.randint(0, feat.shape[1] - w)
            feat[:, f0:f0 + w] = 0
            w = random.randint(0, 60)
            t0 = random.randint(0, feat.shape[0] - w)
            feat[t0:t0 + w, :] = 0
        return feat, y


class EvalSet(Dataset):
    """Deterministic: the first 5 s window plus up to 2 more evenly spaced ones per clip."""

    def __init__(self, clips: Clips, extractor):
        self.c, self.ex = clips, extractor
        self.items = []
        for i in range(len(clips.y)):
            n = int(clips.meta.length[i])
            starts = [0] if n <= WINDOW else list(np.linspace(0, n - WINDOW, min(3, math.ceil(n / WINDOW))).astype(int))
            self.items += [(i, int(s)) for s in starts]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, s = self.items[k]
        x = normalise(fill_window(self.c.clip(i)[s:s + WINDOW]))
        return self.ex(x, sampling_rate=SAMPLE_RATE, return_tensors="pt")["input_values"][0], i


def build_model():
    from transformers import ASTConfig, ASTForAudioClassification

    model = ASTForAudioClassification.from_pretrained(AST_PRETRAINED)
    old = model.audio_spectrogram_transformer.embeddings.position_embeddings.data  # (1, 2+12*101, 768)
    cfg = model.config
    f_dim = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
    t_old = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
    t_new = (MAX_FRAMES - cfg.patch_size) // cfg.time_stride + 1
    grid = old[:, 2:].reshape(1, f_dim, t_old, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(f_dim, t_new), mode="bilinear", align_corners=False)
    new_pos = torch.cat([old[:, :2], grid.permute(0, 2, 3, 1).reshape(1, f_dim * t_new, -1)], dim=1)

    new_cfg = ASTConfig.from_dict({**cfg.to_dict(), "max_length": MAX_FRAMES, "num_labels": len(CLASSES),
                                   "id2label": dict(enumerate(CLASSES)),
                                   "label2id": {c: i for i, c in enumerate(CLASSES)}})
    fresh = ASTForAudioClassification(new_cfg)
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("classifier.")}
    state["audio_spectrogram_transformer.embeddings.position_embeddings"] = new_pos
    missing, unexpected = fresh.load_state_dict(state, strict=False)
    assert all(k.startswith("classifier.") for k in missing) and not unexpected, (missing, unexpected)
    return fresh


@torch.inference_mode()
def predict(model, loader, n_clips, device):
    model.eval()
    logits = torch.zeros(n_clips, len(CLASSES))
    count = torch.zeros(n_clips)
    for feats, idx in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(input_values=feats.to(device)).logits.float().cpu()
        logits.index_add_(0, idx, out)
        count.index_add_(0, idx, torch.ones(len(idx)))
    return logits / count[:, None]


def fit_temperature(logits, y):
    t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)
    yt = torch.as_tensor(y)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.exp())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--steps-per-epoch", type=int, default=1500)
    p.add_argument("--lr", type=float, default=3e-5)
    a = p.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    from transformers import ASTFeatureExtractor

    device = "cuda"
    ex = ASTFeatureExtractor.from_pretrained(AST_PRETRAINED, max_length=MAX_FRAMES)
    train, val = Clips("train"), Clips("val")
    counts = np.bincount(train.y, minlength=len(CLASSES))
    print("train clips per class:", dict(zip(CLASSES, counts.tolist())))
    weights = 1.0 / counts[train.y]  # class-balanced sampling
    sampler = WeightedRandomSampler(weights, a.steps_per_epoch * a.batch, replacement=True)
    tl = DataLoader(TrainSet(train, ex), batch_size=a.batch, sampler=sampler, num_workers=4,
                    persistent_workers=True, drop_last=True)
    vset = EvalSet(val, ex)
    vl = DataLoader(vset, batch_size=24, num_workers=2)

    model = build_model().to(device)
    head = [p_ for n, p_ in model.named_parameters() if n.startswith("classifier.")]
    body = [p_ for n, p_ in model.named_parameters() if not n.startswith("classifier.")]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr * 20}], weight_decay=0.01)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 300) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler()

    best, history = -1.0, []
    for epoch in range(a.epochs):
        model.train()
        t0, run = time.time(), 0.0
        for step, (feats, y) in enumerate(tl):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(input_values=feats.to(device)).logits.float(), y.to(device),
                                       label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            if step % 250 == 249:
                print(f"epoch {epoch + 1} step {step + 1} loss {run / 250:.4f} {time.time() - t0:.0f}s", flush=True)
                run = 0.0
        logits = predict(model, vl, len(val.y), device)
        pred = logits.argmax(1).numpy()
        recalls = [float((pred[val.y == c] == c).mean()) for c in range(len(CLASSES))]
        bal = float(np.mean(recalls))
        history.append({"epoch": epoch + 1, "val_balanced_acc": bal,
                        "recall": dict(zip(CLASSES, recalls))})
        print(f"epoch {epoch + 1}: val balanced acc {bal:.4f} recall {dict(zip(CLASSES, np.round(recalls, 3)))}",
              flush=True)
        if bal > best:
            best = bal
            model.save_pretrained(AUDIO_DIR)
            ex.save_pretrained(AUDIO_DIR)

    # calibrate the best model on the validation set
    from transformers import ASTForAudioClassification
    model = ASTForAudioClassification.from_pretrained(AUDIO_DIR).to(device)
    logits = predict(model, vl, len(val.y), device)
    temperature = fit_temperature(logits, val.y)
    (AUDIO_DIR / "airshield.json").write_text(json.dumps({"temperature": temperature, "classes": CLASSES}))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "audio_training.json").write_text(json.dumps({"history": history, "best_val_balanced_acc": best,
                                                             "temperature": temperature}, indent=2))
    print(f"best val balanced acc {best:.4f}; temperature {temperature:.3f}; saved to {AUDIO_DIR}")


if __name__ == "__main__":
    main()
