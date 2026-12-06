import io
import time

import numpy as np
import pytest

from airshield.audio import split, tile_to
from airshield.config import CLASSES, OBJECTS
from airshield.fusion import DEFAULT, Fusion, clip_score, decide


def ev(**kw):
    """Evidence vector (score / threshold): 1.0 = exactly at the detection threshold."""
    v = np.zeros(4)
    for k, x in kw.items():
        v[OBJECTS.index(k)] = x
    return v


@pytest.fixture
def fusion():
    return Fusion(dict(DEFAULT))


def thr(x):  # sensor scores that equal `x` times the default threshold (0.3)
    return x * 0.3


def test_tile_and_split_cover_clip():
    assert len(tile_to(np.ones(1000, np.float32), 16000)) == 16000
    assert tile_to(np.ones(10, np.float32), 100).min() == 1  # tiled, not zero padded
    x = np.random.randn(16000 * 12).astype(np.float32)
    wins = split(x, 16000 * 10, 16000 * 5)
    assert all(len(w) == 16000 * 10 for w in wins) and np.array_equal(wins[-1], x[-16000 * 10:])


def test_clip_score_needs_support_from_several_frames():
    assert clip_score([0.0] * 30) == 0.0
    single = clip_score([0.9] + [0.0] * 29)
    steady = clip_score([0.9] * 10 + [0.0] * 20)
    assert single < 0.3 < steady


def test_both_sensors_agree_on_drone_raises_alert(fusion):
    out = fusion.predict(ev(drone=thr(4)), ev(drone=thr(4)))
    assert out["label"] == "drone" and out["alert"] == "DRONE" and not out["uncertain"]


def test_nothing_detected_is_clear(fusion):
    out = fusion.predict(np.zeros(4), np.zeros(4))
    assert out["label"] == "none" and out["alert"] == "CLEAR" and not out["uncertain"]


def test_borderline_evidence_is_flagged_not_guessed(fusion):
    out = fusion.predict(ev(bird=thr(1.4), airplane=thr(1.3)), None)
    assert out["uncertain"] and out["reasons"]


def test_sensor_disagreement_is_flagged(fusion):
    out = fusion.predict(ev(bird=thr(5)), ev(helicopter=thr(5)))
    assert out["uncertain"] and any("disagree" in r for r in out["reasons"])


def test_single_sensor_drone_is_never_dropped(fusion):
    out = fusion.predict(ev(bird=thr(6)), ev(drone=thr(4)))
    assert out["alert"] in ("DRONE", "POSSIBLE_DRONE")


def test_missing_sensors_are_handled(fusion):
    assert "No usable video or audio signal." in fusion.predict(None, None)["reasons"]
    assert fusion.predict(ev(airplane=thr(8)), None)["label"] == "airplane"
    assert fusion.predict(None, ev(bird=thr(8)))["label"] == "bird"


def test_probabilities_sum_to_one(fusion):
    out = fusion.predict(ev(drone=thr(3)), ev(bird=thr(2)))
    assert sum(out["probs"].values()) == pytest.approx(1.0, abs=1e-5) and set(out["probs"]) == set(CLASSES)


def test_decide_reports_alert_levels():
    cal = dict(DEFAULT)
    p = np.array([0.05, 0.02, 0.9, 0.02, 0.01])
    v = {"label": "drone", "evidence": [0, 0, 3, 0]}
    assert decide(p, v, None, cal)["alert"] == "DRONE"


# ---------- web app (with a fake engine, so no models are needed) ----------

class FakeEngine:
    def analyse(self, video, audio, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        d = decide(np.array([0, 0, 0.95, 0, 0.05]), None, None, dict(DEFAULT))
        return {"decision": d, "video": None, "audio": None, "files": {}, "notes": [], "seconds": 0.01}


@pytest.fixture
def client(tmp_path):
    from app.server import create_app
    return create_app(FakeEngine, tmp_path).test_client()


def wav_bytes():
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.zeros(16000, np.float32), 16000, format="WAV")
    buf.seek(0)
    return buf


def test_upload_and_poll(client):
    r = client.post("/api/analyse", data={"media": (wav_bytes(), "clip.wav")}, content_type="multipart/form-data")
    assert r.status_code == 202
    job = r.get_json()["id"]
    for _ in range(100):
        s = client.get(f"/api/jobs/{job}").get_json()
        if s["status"] == "done":
            break
        time.sleep(0.05)
    assert s["status"] == "done" and s["result"]["decision"]["label"] == "drone"
    assert client.get("/api/history").get_json()[0]["id"] == job


def test_rejects_bad_type_and_empty_and_traversal(client):
    r = client.post("/api/analyse", data={"media": (io.BytesIO(b"x"), "evil.exe")}, content_type="multipart/form-data")
    assert r.status_code == 400
    assert client.post("/api/analyse", data={}, content_type="multipart/form-data").status_code == 400
    assert client.get("/api/jobs/../../etc").status_code == 404
    assert client.get("/results/" + "a" * 32 + "/result.json").status_code == 404
