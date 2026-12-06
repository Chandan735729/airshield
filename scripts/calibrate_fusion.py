"""Calibrate thresholds for the pretrained detectors and measure the fused system on held-out data.

No model is trained. The only things fitted are a few numbers: which detector serves each class,
per-class evidence thresholds, a confidence temperature, and the review thresholds.

Evidence comes from unseen recordings:
  video  reports/video_frames_<detector>.json   285 Svanström visible videos (airplane/bird/drone/helicopter)
  audio  reports/audio_features.csv             Svanström + ESC-50 clips (airplane/bird/drone/helicopter/none)
There is no public data with synchronised video and audio for all classes, so test pairs are composed from
same-class clips of the two sources. Every repetition splits videos and audio clips 50/50: thresholds are
fitted on one half and scored on the other.

python scripts/calibrate_fusion.py [--reps 20]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airshield.config import CLASSES, OBJECTS, REPORTS  # noqa: E402
from airshield.fusion import CALIBRATION, DEFAULT, Fusion, clip_score  # noqa: E402

DETECTORS = ["owlv2", "coco_yolo12s", "javvanny", "skyguard"]


def load_video():
    """-> names, truth, {detector: (n_videos, 4) clip scores}, {detector: covered classes}"""
    scores, covers, names, truth = {}, {}, None, None
    for d in DETECTORS:
        p = REPORTS / f"video_frames_{d}.json"
        if not p.exists():
            continue
        j = json.loads(p.read_text())
        vids = j["videos"]
        names = sorted(vids)
        truth = np.array([vids[n]["truth"] for n in names])
        scores[d] = np.array([[clip_score([f[i] for f in vids[n]["frames"]]) for i in range(4)] for n in names])
        covers[d] = set(j["covers"])
    return names, truth, scores, covers


def audio_pools():
    df = pd.read_csv(REPORTS / "audio_features.csv")
    return df, df["label"].to_numpy(), df[OBJECTS].to_numpy()


def auc(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return roc_auc_score(y, np.r_[pos, neg]) if len(pos) and len(neg) else 0.5


QUANTILE = 0.80
TARGET = 0.95
MAX_FLAG = 0.35


def fit(v_idx, vt, vs, covers, a_idx, at, a_s):
    """Fit routes and thresholds on the given videos / audio clips."""
    route, tv = {}, {}
    for i, c in enumerate(OBJECTS):
        best = None
        for d, cov in covers.items():
            if c in cov:
                m = vt[v_idx] == c
                a = auc(vs[d][v_idx][m, i], vs[d][v_idx][~m, i])
                if best is None or a > best[0]:
                    best = (a, d)
        route[c] = best[1]
        m = vt[v_idx] == c
        tv[c] = max(0.02, float(np.quantile(vs[best[1]][v_idx][~m, i], QUANTILE)))
    ta = {}
    for i, c in enumerate(OBJECTS):
        m = at[a_idx] == c
        ta[c] = max(0.02, float(np.quantile(a_s[a_idx][~m, i], QUANTILE)))
    return route, tv, ta


def compose(rng, n, v_idx, vt, vs, route, a_idx, at, a_s, weights=(0.6, 0.2, 0.2)):
    """Pairs (video scores|None, audio scores|None, truth, scenario)."""
    vpool = {c: [i for i in v_idx if vt[i] == c] for c in OBJECTS}
    apool = {c: [i for i in a_idx if at[i] == c] for c in CLASSES}
    pairs = []
    for _ in range(n):
        c = rng.choice(CLASSES)
        scen = "audio_only" if c == "none" else rng.choices(["both", "video_only", "audio_only"], weights)[0]
        if not apool[c]:
            scen = "video_only"
        v = a = None
        if scen in ("both", "video_only"):
            i = rng.choice(vpool[c])
            v = np.array([vs[route[k]][i, j] for j, k in enumerate(OBJECTS)])
        if scen in ("both", "audio_only"):
            a = a_s[rng.choice(apool[c])]
        if scen == "both" and c != "none":
            r = rng.random()
            if r < 0.12:      # object out of frame / too small: camera sees nothing
                v = np.zeros(4)
            elif r < 0.27:    # object too far to hear: only background noise
                a = a_s[rng.choice(apool["none"])]
        pairs.append((v, a, c, scen))
    return pairs


def run(fusion, pairs):
    return [fusion.predict(v, a) for v, a, _, _ in pairs]


def metrics(pairs, outs):
    truth = np.array([p[2] for p in pairs])
    pred = np.array([o["label"] for o in outs])
    scen = np.array([p[3] for p in pairs])
    acc = pred == truth
    flagged = np.array([o["uncertain"] for o in outs])
    alert = np.array([o["alert"] in ("DRONE", "POSSIBLE_DRONE") for o in outs])
    strict = np.array([o["alert"] == "DRONE" for o in outs])
    d = truth == "drone"
    res = {"n": len(pairs), "accuracy": float(acc.mean()),
           "balanced_accuracy": float(np.mean([acc[truth == c].mean() for c in CLASSES if (truth == c).any()])),
           "accepted_accuracy": float(acc[~flagged].mean()) if (~flagged).any() else None,
           "flagged_for_review": float(flagged.mean()),
           "drone_alert_recall": float(alert[d].mean()), "drone_strict_recall": float(strict[d].mean()),
           "drone_false_alarm_rate": float(alert[~d].mean()),
           "per_class_recall": {c: float(acc[truth == c].mean()) for c in CLASSES if (truth == c).any()}}
    for s in ("both", "video_only", "audio_only"):
        if (scen == s).any():
            res[f"accuracy_{s}"] = float(acc[scen == s].mean())
    return res


def tune_review(fusion_cal, pairs, target=None, max_flag=None):
    target, max_flag = target or TARGET, max_flag or MAX_FLAG
    """Smallest review thresholds whose accepted predictions reach the target accuracy."""
    best = fallback = None
    for mc in np.arange(0.4, 0.96, 0.05):
        for mm in (0.0, 0.1, 0.2, 0.3):
            f = Fusion({**fusion_cal, "min_confidence": float(mc), "min_margin": mm})
            m = metrics(pairs, run(f, pairs))
            if not m["accepted_accuracy"]:
                continue
            if m["accepted_accuracy"] >= target and m["flagged_for_review"] <= max_flag:
                if best is None or m["flagged_for_review"] < best[0]:
                    best = (m["flagged_for_review"], float(mc), mm)
            utility = m["accepted_accuracy"] - 0.7 * m["flagged_for_review"]  # target unreachable: best trade-off
            if fallback is None or utility > fallback[0]:
                fallback = (utility, float(mc), mm)
    pick = best or fallback
    return (pick[1], pick[2]) if pick else (DEFAULT["min_confidence"], DEFAULT["min_margin"])


def fit_temperature(fusion_cal, pairs):
    truth = np.array([CLASSES.index(p[2]) for p in pairs])
    best = None
    for t in (0.5, 0.7, 1, 1.4, 2, 3, 4, 6):
        f = Fusion({**fusion_cal, "temperature": t})
        P = np.array([[o["probs"][c] for c in CLASSES] for o in run(f, pairs)])
        nll = -np.log(P[np.arange(len(P)), truth] + 1e-9).mean()
        if best is None or nll < best[0]:
            best = (nll, t)
    return best[1]


def build_cal(route, tv, ta, v_idx, vt, vs, a_idx, at, a_s, rng):
    """Pick video/audio weights and the 'nothing there' bias by accuracy on calibration pairs (no gradient training)."""
    base = {**DEFAULT, "video_route": route, "video_threshold": tv, "audio_threshold": ta}
    cal_pairs = compose(rng, 2000, v_idx, vt, vs, route, a_idx, at, a_s)
    truth = np.array([p[2] for p in cal_pairs])
    best = None
    for wv in (0.5, 1.0):
        for wa in (0.5, 1.0, 1.5):
            for nb in (-1.5, -1.0, -0.5, 0.0, 0.5):
                c = {**base, "video_weight": wv, "audio_weight": wa, "none_bias": nb}
                a = float(np.mean(np.array([o["label"] for o in run(Fusion(c), cal_pairs)]) == truth))
                if best is None or a > best[0]:
                    best = (a, c)
    cal = best[1]
    cal["temperature"] = fit_temperature(cal, cal_pairs)
    cal["min_confidence"], cal["min_margin"] = tune_review(cal, cal_pairs)
    return cal


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--quantile", type=float, default=0.80)
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--max-flag", type=float, default=0.35)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    QUANTILE, TARGET, MAX_FLAG = a.quantile, a.target, a.max_flag
    names, vt, vs, covers = load_video()
    df, at, a_s = audio_pools()
    print("detectors:", list(vs), "| videos", len(names), "| audio clips", len(df))

    results, routes = [], []
    for rep in range(a.reps):
        r = random.Random(rep)
        vi = list(range(len(names))); r.shuffle(vi)
        ai = list(range(len(df))); r.shuffle(ai)
        vc, vtest = np.array(vi[:len(vi) // 2]), np.array(vi[len(vi) // 2:])
        ac, atest = np.array(ai[:len(ai) // 2]), np.array(ai[len(ai) // 2:])
        route, tv, ta = fit(vc, vt, vs, covers, ac, at, a_s)
        cal = build_cal(route, tv, ta, vc, vt, vs, ac, at, a_s, r)
        fusion = Fusion(cal)
        pairs = compose(random.Random(1000 + rep), 3000, vtest, vt, vs, route, atest, at, a_s)
        m = metrics(pairs, run(fusion, pairs))
        # each sensor alone, on its own test half (clip level, no fusion)
        vm = {}
        for i, c in enumerate(OBJECTS):
            pos = vs[route[c]][vtest][vt[vtest] == c, i]
            vm[c] = float((pos / tv[c] >= 1).mean())
        m["video_clip_recall_at_threshold"] = vm
        m["audio_clip_accuracy"] = float(np.mean([
            (np.array(OBJECTS + ["none"])[np.r_[a_s[j] / np.array([ta[c] for c in OBJECTS]), [[1.0]][0]].argmax()] == at[j])
            for j in atest]))
        results.append(m)
        routes.append(route)
        print(f"rep {rep}: acc {m['accuracy']:.3f} bal {m['balanced_accuracy']:.3f} "
              f"accepted {m['accepted_accuracy']:.3f} flagged {m['flagged_for_review']:.2f} "
              f"drone recall {m['drone_alert_recall']:.3f} false alarm {m['drone_false_alarm_rate']:.3f}", flush=True)

    def agg(key):
        v = [m[key] for m in results if m.get(key) is not None]
        return {"mean": float(np.mean(v)), "sd": float(np.std(v))}

    keys = ["accuracy", "balanced_accuracy", "accepted_accuracy", "flagged_for_review", "drone_alert_recall",
            "drone_strict_recall", "drone_false_alarm_rate", "accuracy_both", "accuracy_video_only",
            "accuracy_audio_only", "audio_clip_accuracy"]
    summary = {k: agg(k) for k in keys}
    summary["per_class_recall"] = {c: float(np.mean([m["per_class_recall"][c] for m in results])) for c in CLASSES}
    summary["video_clip_recall_at_threshold"] = {c: float(np.mean([m["video_clip_recall_at_threshold"][c] for m in results])) for c in OBJECTS}
    summary["routes_chosen"] = {c: {d: sum(r[c] == d for r in routes) for d in set(r[c] for r in routes)} for c in OBJECTS}

    # deployment calibration: fitted on everything
    allv, alla = np.arange(len(names)), np.arange(len(df))
    route, tv, ta = fit(allv, vt, vs, covers, alla, at, a_s)
    cal = build_cal(route, tv, ta, allv, vt, vs, alla, at, a_s, random.Random(0))
    if a.no_save:
        print(json.dumps({k: summary[k] for k in ("accuracy","accepted_accuracy","flagged_for_review","drone_alert_recall","drone_false_alarm_rate")})); sys.exit()
    CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION.write_text(json.dumps(cal, indent=2))
    out = {"repetitions": a.reps, "videos": len(names), "audio_clips": len(df), "held_out_summary": summary}
    (REPORTS / "fusion_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))
    print("saved", CALIBRATION)
