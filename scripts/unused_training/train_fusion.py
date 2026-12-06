"""Train the audio-visual fusion network and choose the uncertainty thresholds.

Reads per-clip evidence made by scripts/evidence.py from held-out data only:
  data/processed/fusion/{video,audio}_{val,test}.jsonl
The detector and audio model never saw these clips. "val" evidence is split by
recording group into fusion-train (70%) and calibration (30%); "test" evidence is
used only for the final report.

There is no public dataset with synchronised video+audio for all four classes,
so pairs are composed from same-class clips, including realistic cases where
one sensor misses the object (out of frame / too far to hear) or is absent.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.config import CLASSES, FUSION_WEIGHTS, PROCESSED, REPORTS, SEED  # noqa: E402
from airshield.fusion import DEFAULT_POLICY, FusionNet, build_features, decide  # noqa: E402

FUS = PROCESSED / "fusion"
NONE = CLASSES.index("none")


def load(kind, split):
    rows = [json.loads(l) for l in (FUS / f"{kind}_{split}.jsonl").read_text().splitlines() if l.strip()]
    return rows


def by_group_split(rows, frac, seed):
    groups = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(groups)
    cut = set(groups[:int(len(groups) * frac)])
    return [r for r in rows if r["group"] in cut], [r for r in rows if r["group"] not in cut]


def pools(rows):
    p = {c: [] for c in CLASSES}
    for r in rows:
        p[r["label"]].append(r)
    return p


def compose(video_pool, audio_pool, n, rng, scenarios=None):
    """Return list of (video_evidence|None, audio_evidence|None, label, scenario)."""
    out = []
    scenarios = scenarios or {"both": 0.6, "video_only": 0.2, "audio_only": 0.2}
    names, probs = list(scenarios), list(scenarios.values())
    for _ in range(n):
        c = rng.choice(CLASSES)
        s = rng.choices(names, probs)[0]
        if not audio_pool[c] and s != "video_only":
            s = "video_only"
        if not video_pool[c] and s != "audio_only":
            s = "audio_only"
        v = a = None
        if s in ("both", "video_only"):
            v = rng.choice(video_pool[c])
        if s in ("both", "audio_only"):
            a = rng.choice(audio_pool[c])
        if s == "both" and c != "none":
            r = rng.random()
            if r < 0.12:      # object out of frame / hidden by cloud: camera sees empty sky
                v = rng.choice(video_pool["none"])
            elif r < 0.27:    # object too far to hear: only background sound
                a = rng.choice(audio_pool["none"])
        out.append((v, a, CLASSES.index(c), s))
    return out


def tensors(pairs):
    x = np.stack([build_features(v, a) for v, a, _, _ in pairs])
    y = np.array([lab for _, _, lab, _ in pairs])
    return torch.from_numpy(x), torch.from_numpy(y)


def train(x, y, xv, yv, hidden=64, epochs=200):
    torch.manual_seed(SEED)
    net = FusionNet(hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    best, best_state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 256):
            idx = perm[i:i + 256]
            xb = x[idx].clone()
            xb[:, :19] += 0.02 * torch.randn_like(xb[:, :19]) * (xb[:, :19] > 0)  # evidence jitter
            loss = F.cross_entropy(net(xb), y[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = F.cross_entropy(net(xv), yv).item()
        if vl < best - 1e-4:
            best, best_state, stale = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            stale += 1
            if stale > 25:
                break
    net.load_state_dict(best_state)
    return net.eval()


def temperature(logits, y):
    t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.exp())


def choose_policy(probs, y, pairs, target=0.97, max_flag=0.35):
    """Pick the smallest thresholds whose accepted predictions reach the target accuracy."""
    best = None
    for mc in np.arange(0.40, 0.96, 0.025):
        for mm in (0.0, 0.1, 0.2, 0.3):
            pol = {**DEFAULT_POLICY, "min_confidence": float(mc), "min_margin": mm}
            dec = [decide(p, v, a, pol) for p, (v, a, _, _) in zip(probs, pairs)]
            acc_mask = np.array([not d["uncertain"] for d in dec])
            if acc_mask.sum() == 0:
                continue
            acc = float((probs.argmax(1)[acc_mask] == y[acc_mask]).mean())
            flag = 1 - acc_mask.mean()
            if acc >= target and flag <= max_flag and (best is None or flag < best[1]):
                best = (pol, flag, acc)
    if best is None:
        print("target accuracy not reachable within flag budget; using defaults")
        return dict(DEFAULT_POLICY)
    print(f"policy: min_confidence {best[0]['min_confidence']:.3f} margin {best[0]['min_margin']} "
          f"-> accepted accuracy {best[2]:.3f}, flagged {best[1]:.3f}")
    return best[0]


def evaluate(net, pol, pairs):
    x, y = tensors(pairs)
    with torch.no_grad():
        probs = torch.softmax(net(x) / pol["temperature"], 1).numpy()
    y = y.numpy()
    dec = [decide(p, v, a, pol) for p, (v, a, _, _) in zip(probs, pairs)]
    pred = probs.argmax(1)
    accepted = np.array([not d["uncertain"] for d in dec])
    res = {"n": int(len(y)), "accuracy_all": float((pred == y).mean()),
           "accepted_accuracy": float((pred[accepted] == y[accepted]).mean()) if accepted.any() else None,
           "flagged_for_review": float(1 - accepted.mean())}
    drone = CLASSES.index("drone")
    alerts = np.array([d["alert"] in ("DRONE", "POSSIBLE_DRONE") for d in dec])
    res["drone_alert_recall"] = float(alerts[y == drone].mean())
    res["drone_alert_false_rate"] = float(alerts[y != drone].mean())
    # single-sensor baselines on the same pairs (argmax of each sensor alone)
    for name, idx in (("video", 0), ("audio", 1)):
        m = [i for i, p in enumerate(pairs) if p[idx] is not None]
        if not m:
            continue
        if name == "video":
            sp = [CLASSES.index(pairs[i][0]["label"]) for i in m]
        else:
            sp = [int(np.argmax(pairs[i][1]["probs"])) for i in m]
        res[f"{name}_alone_accuracy"] = float((np.array(sp) == y[m]).mean())
        res[f"fused_accuracy_on_{name}_subset"] = float((pred[m] == y[m]).mean())
    both = [i for i, p in enumerate(pairs) if p[3] == "both"]
    res["fused_accuracy_both_sensors"] = float((pred[both] == y[both]).mean())
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    res["confusion"] = {"classes": CLASSES, "matrix": cm.tolist()}
    return res


def main():
    rng = random.Random(SEED)
    vtrain, vcal = by_group_split(load("video", "val"), 0.7, SEED)
    atrain, acal = by_group_split(load("audio", "val"), 0.7, SEED + 1)
    train_pairs = compose(pools(vtrain), pools(atrain), 30000, rng)
    cal_pairs = compose(pools(vcal), pools(acal), 6000, rng)
    test_pairs = compose(pools(load("video", "test")), pools(load("audio", "test")), 10000, random.Random(7))

    x, y = tensors(train_pairs)
    xc, yc = tensors(cal_pairs)
    net = train(x, y, xc, yc)
    with torch.no_grad():
        t = temperature(net(xc), yc)
        cal_probs = torch.softmax(net(xc) / t, 1).numpy()
    policy = choose_policy(cal_probs, yc.numpy(), cal_pairs)
    policy["temperature"] = t

    FUSION_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "hidden": 64, "policy": policy}, FUSION_WEIGHTS)
    report = {"policy": policy, "test": evaluate(net, policy, test_pairs),
              "calibration": evaluate(net, policy, cal_pairs)}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "fusion_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
