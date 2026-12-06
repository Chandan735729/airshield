"""AirShield web application.   python -m app.server"""
import json
import logging
import queue
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from airshield.config import ROOT
from airshield.pipeline import ALLOWED_SUFFIXES, AUDIO_SUFFIXES, AirShield, missing_models

RUNS = ROOT / "runs" / "web"
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
log = logging.getLogger("airshield")


def create_app(engine_factory=AirShield, runs_dir: Path = RUNS) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
    runs_dir.mkdir(parents=True, exist_ok=True)
    jobs: dict[str, dict] = {}
    pending: queue.Queue = queue.Queue(maxsize=8)
    state = {"engine": None}

    def worker():
        while True:
            job_id, video, audio = pending.get()
            job, folder = jobs[job_id], runs_dir / job_id
            job["status"] = "running"
            try:
                if state["engine"] is None:
                    state["engine"] = engine_factory()
                result = state["engine"].analyse(video, audio, folder)
                result.update(id=job_id, name=job["name"], created=job["created"])
                (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
                job["status"] = "done"
            except (ValueError, FileNotFoundError) as e:
                job.update(status="error", error=str(e))
            except Exception:
                log.exception("analysis failed")
                job.update(status="error", error="Analysis failed. See the server log.")
            finally:
                for path in (video, audio):
                    if path:
                        path.unlink(missing_ok=True)

    threading.Thread(target=worker, daemon=True).start()

    def save_upload(field: str, folder: Path, allowed: set[str]) -> Path | None:
        f = request.files.get(field)
        if not f or not f.filename:
            return None
        suffix = Path(f.filename).suffix.lower()
        if suffix not in allowed:
            raise ValueError(f"Unsupported file type '{suffix}'.")
        path = folder / f"input_{field}{suffix}"  # never trust the client's filename
        f.save(path)
        return path

    @app.after_request
    def headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Content-Security-Policy"] = "default-src 'self'"
        return resp

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        missing = missing_models()
        return jsonify(ready=not missing, missing=missing)

    @app.post("/api/analyse")
    def analyse():
        job_id = uuid.uuid4().hex
        folder = runs_dir / job_id
        folder.mkdir()
        try:
            media = save_upload("media", folder, ALLOWED_SUFFIXES)
            audio = save_upload("audio", folder, AUDIO_SUFFIXES)
            if media and media.suffix in AUDIO_SUFFIXES:
                audio, media = audio or media, None
            if not media and not audio:
                raise ValueError("Choose a video, image or audio file.")
            upload = request.files.get("media") or request.files.get("audio")
            name = Path(upload.filename).name[:120]
            jobs[job_id] = {"status": "queued", "name": name,
                            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            pending.put_nowait((job_id, media, audio))
        except ValueError as e:
            shutil.rmtree(folder, ignore_errors=True)
            return jsonify(error=str(e)), 400
        except queue.Full:
            jobs.pop(job_id, None)
            shutil.rmtree(folder, ignore_errors=True)
            return jsonify(error="Server is busy. Try again shortly."), 503
        return jsonify(id=job_id), 202

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id):
        if not JOB_ID.match(job_id):
            abort(404)
        result = runs_dir / job_id / "result.json"
        if result.exists():
            return jsonify(status="done", result=json.loads(result.read_text(encoding="utf-8")))
        if job_id not in jobs:
            abort(404)
        return jsonify(status=jobs[job_id]["status"], error=jobs[job_id].get("error"))

    @app.get("/api/history")
    def history():
        items = []
        for path in runs_dir.glob("*/result.json"):
            r = json.loads(path.read_text(encoding="utf-8"))
            d = r["decision"]
            items.append({"id": r["id"], "name": r["name"], "created": r["created"], "label": d["label"],
                          "confidence": d["confidence"], "alert": d["alert"]})
        return jsonify(sorted(items, key=lambda i: i["created"], reverse=True)[:20])

    @app.get("/results/<job_id>/<path:name>")
    def result_file(job_id, name):
        if not JOB_ID.match(job_id) or Path(name).suffix not in {".jpg", ".mp4"}:
            abort(404)
        return send_from_directory(runs_dir / job_id, name)

    @app.errorhandler(413)
    def too_large(_e):
        return jsonify(error="File is larger than 200 MB."), 413

    return app


if __name__ == "__main__":
    from waitress import serve

    logging.basicConfig(level=logging.INFO)
    print("AirShield running at http://127.0.0.1:5000")
    serve(create_app(), host="127.0.0.1", port=5000, threads=8, max_request_body_size=210 * 1024 * 1024)
