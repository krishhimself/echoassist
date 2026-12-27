# api.py - EchoAssist backend. Serves the API and the website together.
# Run:  python -m uvicorn api:app --port 8080     then open http://localhost:8080
import base64
import ctypes
import io
import logging
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path

# Linux gives each thread its own pool of memory. A web server has many threads, so the pools
# add up until a 512 MB server is killed. Two are plenty. No effect on Windows or macOS.
if sys.platform == "linux":
    with suppress(AttributeError):
        ctypes.CDLL(None).mallopt(-8, 2)   # -8 is M_ARENA_MAX

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from predict import SR, ModelNotReady, _load_model, analyze
from report_generator import build_report_html

log = logging.getLogger("uvicorn.error")

BASE_DIR     = Path(__file__).resolve().parent
SAMPLES_DIR  = BASE_DIR / "samples"
FRONTEND_DIR = BASE_DIR / "frontend"
MAX_UPLOAD   = 50 * 1024 * 1024
PLAYBACK_SR  = 16000   # 4 kHz audio is outside what some browsers will play

SAMPLES = [
    {"label": "Normal — patient 210",  "file": "normal_patient210_Al.wav",  "class": "normal"},
    {"label": "Normal — patient 112",  "file": "normal_patient112_Ar.wav",  "class": "normal"},
    {"label": "Crackle — patient 223", "file": "crackle_patient223_Lr.wav", "class": "crackle"},
    {"label": "Crackle — patient 205", "file": "crackle_patient205_Ar.wav", "class": "crackle"},
    {"label": "Wheeze — patient 223",  "file": "wheeze_patient223_Ar.wav",  "class": "wheeze"},
    {"label": "Wheeze — patient 206",  "file": "wheeze_patient206_Pl.wav",  "class": "wheeze"},
    {"label": "Both — patient 156",    "file": "both_patient156_Pr.wav",    "class": "both"},
    {"label": "Silent (edge case)",    "file": "silent.wav",                "class": None},
    {"label": "Too short (edge case)", "file": "short.wav",                 "class": None},
]

app = FastAPI(title="EchoAssist API", version="2.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],   # lets the website read the report's file name
)


# ── helpers ───────────────────────────────────────────────────────────────────
def _sample_path(name: str) -> Path:
    """Only the curated files are served, so a crafted name cannot reach anything else."""
    if name not in {s["file"] for s in SAMPLES} or not (SAMPLES_DIR / name).exists():
        raise HTTPException(404, f"Sample not found: {name}")
    return SAMPLES_DIR / name


@contextmanager
def _saved_upload(file: UploadFile):
    """Keep an upload on disk only while it is being analysed."""
    if (file.size or 0) > MAX_UPLOAD:
        raise HTTPException(413, "This file is larger than 50 MB. Please use a shorter recording.")
    suffix = Path(file.filename or "").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)   # in small pieces, never the whole file in memory
    try:
        yield tmp.name
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _run(path) -> dict:
    """analyze(), with failures turned into messages the website can show."""
    try:
        return analyze(str(path))
    except ModelNotReady as exc:
        raise HTTPException(503, str(exc))
    except Exception:
        log.exception("Analysis failed")
        raise HTTPException(500, "Something went wrong while analysing this recording.")


def _wav_bytes(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, librosa.resample(y, orig_sr=SR, target_sr=PLAYBACK_SR), PLAYBACK_SR, format="WAV")
    return buf.getvalue()


def _to_json(result: dict) -> JSONResponse:
    out = {k: v.tolist() if isinstance(v, np.ndarray) else v
           for k, v in result.items() if k != "salient_clip"}
    if "salient_clip" in result:   # sent with the answer, so uploads can be played back too
        clip = base64.b64encode(_wav_bytes(result["salient_clip"])).decode()
        out["salient_audio"] = f"data:audio/wav;base64,{clip}"
    return JSONResponse(out)


def _report(path, name: str) -> HTMLResponse:
    result = _run(path)
    if "error" in result:
        raise HTTPException(422, f"No report for this recording. {result['error']}")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem).strip("_") or "recording"
    return HTMLResponse(build_report_html(result, name), headers={
        "Content-Disposition": f'attachment; filename="echoassist_report_{slug}.html"'})


# ── routes ────────────────────────────────────────────────────────────────────
# Plain "def" on purpose: FastAPI then runs each request in a worker thread, so one
# long analysis does not freeze the site for everyone else.
@app.get("/api/health")
def health():
    try:
        _load_model()
    except ModelNotReady as exc:
        return {"status": "ok", "model_ready": False, "model_error": str(exc)}
    return {"status": "ok", "model_ready": True, "model_error": None}


@app.get("/api/samples")
def list_samples():
    """List available curated sample files."""
    return [s for s in SAMPLES if (SAMPLES_DIR / s["file"]).exists()]


@app.post("/api/analyze")
def analyze_upload(file: UploadFile = File(...)):
    """Analyse an uploaded audio file. Returns full prediction dict."""
    with _saved_upload(file) as path:
        return _to_json(_run(path))


@app.get("/api/analyze/sample/{name}")
def analyze_sample(name: str):
    """Analyse one of the curated gallery samples by filename."""
    return _to_json(_run(_sample_path(name)))


@app.get("/api/salient-audio/{name}")
def salient_audio(name: str, t0: float = 0.0, t1: float = 1.0):
    """Return part of a sample (normalised volume) as a WAV file."""
    y, _ = librosa.load(str(_sample_path(name)), sr=SR)
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    segment = y[max(0, int(t0 * SR)) : max(0, int(t1 * SR))]
    if len(segment) == 0:
        raise HTTPException(422, "That time range is outside the recording.")
    return Response(_wav_bytes(segment), media_type="audio/wav")


@app.get("/api/report/{name}")
def report_for_sample(name: str):
    """Downloadable HTML report for a sample file."""
    return _report(_sample_path(name), name)


@app.post("/api/report")
def report_for_upload(file: UploadFile = File(...)):
    """Downloadable HTML report for an uploaded file."""
    with _saved_upload(file) as path:
        return _report(path, file.filename or "recording")


# ── website ───────────────────────────────────────────────────────────────────
class FreshStaticFiles(StaticFiles):
    """Ask browsers to re-check the page on every visit, so an update is never hidden by the cache."""
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# Mounted last so the API routes take priority
if FRONTEND_DIR.exists():
    app.mount("/", FreshStaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
