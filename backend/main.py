"""FastAPI application for SynAura — Multimodal Cognitive Affect & Prosody–Semantics AI."""

from contextlib import asynccontextmanager
import csv
import io
import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel
from scipy.io import wavfile

from backend.database import (
    clear_speaker_baseline,
    delete_analysis,
    get_analysis,
    get_speaker_baseline,
    init_db,
    list_analyses,
    save_analysis,
    save_speaker_baseline,
    update_audio_path,
)
from ml.asr import is_asr_available, transcribe_audio_bytes
from ml.audio_features import (
    SAMPLE_RATE,
    analyze_speech_activity,
    extract_speaker_baseline,
    load_audio_bytes,
)
from ml.inference import ARTIFACTS_DIR, ENGINE
from ml.reporting import generate_pdf_report
from ml.taxonomy import COGNITIVE_PROFILES, EMOTION_LABELS


ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ARTIFACTS_DIR / "samples"
UPLOADS_DIR = ARTIFACTS_DIR / "uploads"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        ENGINE.ensure_loaded()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title="SynAura",
    description="Cross-Modal Deep Learning Framework for Cognitive Emotion Recognition & Dissonance Analysis",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _save_normalized_wav(raw_bytes: bytes, filename: str, record_id: int) -> str:
    try:
        wav = load_audio_bytes(raw_bytes, filename=filename, target_sr=SAMPLE_RATE)
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = UPLOADS_DIR / f"run_{record_id}.wav"
        pcm16 = np.int16(np.clip(wav, -1.0, 1.0) * 32767.0)
        wavfile.write(str(out_path), SAMPLE_RATE, pcm16)
        return str(out_path)
    except Exception:
        return ""


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "brand": "SynAura",
        "models_loaded": ENGINE.loaded,
        "device": str(ENGINE.device),
        "asr_available": is_asr_available(),
        "emotions": EMOTION_LABELS,
    }


@app.get("/api/metrics")
def get_metrics() -> dict:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found. Run ml.train first.")
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    data["taxonomy"] = {
        k: {
            "label": v.label,
            "display_en": v.display_en,
            "display_ar": v.display_ar,
            "cognitive_state": v.cognitive_state,
            "valence": v.valence,
            "arousal": v.arousal,
            "accent_hex": v.accent_hex,
        }
        for k, v in COGNITIVE_PROFILES.items()
    }
    return data


@app.get("/api/latent-map")
def get_latent_map() -> dict:
    latent_path = ARTIFACTS_DIR / "latent_map.json"
    if not latent_path.exists():
        return {"points": [], "explained_variance_ratio": []}
    lm = json.loads(latent_path.read_text(encoding="utf-8"))
    return {
        "points": lm.get("points", []),
        "explained_variance_ratio": lm.get("explained_variance_ratio", []),
    }


@app.get("/api/samples")
def list_samples() -> dict:
    manifest_path = SAMPLES_DIR / "samples_manifest.json"
    if not manifest_path.exists():
        return {"samples": []}
    samples = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"samples": samples}


@app.get("/api/samples/{sample_id}/audio")
def get_sample_audio(sample_id: str):
    safe_id = Path(sample_id).name
    wav_path = SAMPLES_DIR / f"{safe_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Sample audio not found.")
    return FileResponse(str(wav_path), media_type="audio/wav", filename=wav_path.name)


@app.get("/api/samples/{sample_id}/face")
def get_sample_face(sample_id: str):
    manifest_path = SAMPLES_DIR / "samples_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Samples manifest missing.")
    samples = json.loads(manifest_path.read_text(encoding="utf-8"))
    match = next((s for s in samples if s["id"] == sample_id), None)
    if not match or not match.get("face_filename"):
        raise HTTPException(status_code=404, detail="Sample face image not found.")
    img_path = SAMPLES_DIR / match["face_filename"]
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Sample face file missing.")
    return FileResponse(str(img_path), media_type="image/jpeg", filename=img_path.name)


@app.post("/api/transcribe")
async def transcribe_upload(file: UploadFile = File(...)) -> dict:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file.")
    text = transcribe_audio_bytes(raw_bytes, filename=file.filename or "audio.webm")
    return {
        "asr_available": is_asr_available(),
        "transcript": text or "",
    }


@app.get("/api/speaker-calibration")
def speaker_calibration_status() -> dict:
    profile = get_speaker_baseline()
    return profile or {"calibrated": False, "f0_mean_hz": 0.0, "log_rms": 0.0, "centroid_hz": 0.0}


@app.post("/api/speaker-calibration")
async def calibrate_speaker(file: UploadFile = File(...)) -> dict:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty calibration audio.")
    wav = load_audio_bytes(raw_bytes, filename=file.filename or "calibration.webm", target_sr=SAMPLE_RATE)
    vad = analyze_speech_activity(wav, sr=SAMPLE_RATE)
    if not vad["voice_detected"]:
        raise HTTPException(status_code=400, detail="No active speech detected for calibration. Speak a calm 2-3s sentence.")
    stats = extract_speaker_baseline(wav, sr=SAMPLE_RATE)
    return save_speaker_baseline(
        f0_mean_hz=stats["f0_mean_hz"],
        log_rms=stats["log_rms"],
        centroid_hz=stats["centroid_hz"],
    )


@app.delete("/api/speaker-calibration")
def reset_speaker_calibration() -> dict:
    clear_speaker_baseline()
    return {"calibrated": False}


@app.post("/api/samples/{sample_id}/analyze")
def analyze_sample(
    sample_id: str,
    transcript: Optional[str] = Form(default=None),
    mode: str = Form(default="auto"),
    noise_snr_db: Optional[float] = Form(default=None),
    include_face: bool = Form(default=True),
) -> dict:
    manifest_path = SAMPLES_DIR / "samples_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Samples manifest missing.")
    samples = json.loads(manifest_path.read_text(encoding="utf-8"))
    match = next((s for s in samples if s["id"] == sample_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail="Sample ID not found.")
    wav_path = SAMPLES_DIR / match["filename"]
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Sample WAV missing.")

    face_bytes: Optional[bytes] = None
    if include_face and match.get("face_filename"):
        fp = SAMPLES_DIR / match["face_filename"]
        if fp.exists():
            face_bytes = fp.read_bytes()

    text_to_use = (
        transcript
        if transcript is not None
        else match.get("suggested_text", match.get("spoken_transcript", ""))
    )
    result = ENGINE.analyze(
        audio_bytes=wav_path.read_bytes(),
        filename=match["filename"],
        transcript=text_to_use,
        face_bytes=face_bytes,
        mode=mode,
        noise_snr_db=noise_snr_db,
    )
    record_id = save_analysis(
        source_type="sample",
        filename=match["filename"],
        result=result,
        audio_path=str(wav_path),
    )
    result["id"] = record_id
    result["sample_id"] = sample_id
    result["true_emotion"] = match["true_emotion"]
    result["source"] = match["source"]
    result["audio_url"] = f"/api/history/{record_id}/audio"
    return result


@app.post("/api/analyze")
async def analyze_upload(
    file: Optional[UploadFile] = File(default=None),
    face_file: Optional[UploadFile] = File(default=None),
    face_files: Optional[List[UploadFile]] = File(default=None),
    transcript: str = Form(default=""),
    fallback_transcript: str = Form(default=""),
    text_source: str = Form(default="manual"),
    mode: str = Form(default="auto"),
    source_type: str = Form(default="upload"),
    auto_transcribe: bool = Form(default=False),
    noise_snr_db: Optional[float] = Form(default=None),
) -> dict:
    raw_bytes: Optional[bytes] = None
    fname = "text_only.txt"
    if file is not None:
        raw_bytes = await file.read()
        fname = file.filename or "recording.webm"
        if len(raw_bytes) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio file too large (max 25 MB).")

    face_frames_list: List[bytes] = []
    if face_file is not None:
        fb = await face_file.read()
        if fb:
            face_frames_list.append(fb)
            if fname == "text_only.txt":
                fname = face_file.filename or "webcam_frame.jpg"
    if face_files:
        for ff in face_files[:6]:
            fb = await ff.read()
            if fb:
                face_frames_list.append(fb)
                if fname == "text_only.txt":
                    fname = ff.filename or "webcam_burst.jpg"
    face_bytes: Optional[bytes] = face_frames_list[0] if face_frames_list else None

    effective_transcript = (transcript or "").strip()
    effective_fallback = (fallback_transcript or "").strip()
    effective_text_source = "asr" if (text_source or "").lower() == "asr" else "manual"
    transcribed_by_asr = False
    if auto_transcribe and raw_bytes and not effective_transcript and mode not in ("text", "face"):
        asr_text = transcribe_audio_bytes(raw_bytes, filename=fname)
        if asr_text:
            effective_transcript = asr_text
            effective_text_source = "asr"
            transcribed_by_asr = True
        elif effective_fallback:
            effective_transcript = effective_fallback
            effective_text_source = "asr"

    baseline = get_speaker_baseline()
    try:
        result = ENGINE.analyze(
            audio_bytes=raw_bytes,
            filename=fname,
            transcript=effective_transcript,
            face_bytes=face_bytes,
            face_frames=face_frames_list,
            mode=mode,
            noise_snr_db=noise_snr_db,
            text_source=effective_text_source,
            speaker_baseline=baseline,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    result["transcribed_by_asr"] = transcribed_by_asr
    record_id = save_analysis(source_type=source_type, filename=fname, result=result)
    if raw_bytes and mode not in ("text", "face"):
        saved_wav = _save_normalized_wav(raw_bytes, fname, record_id)
        if saved_wav:
            update_audio_path(record_id, saved_wav)
            result["audio_url"] = f"/api/history/{record_id}/audio"
    result["id"] = record_id
    return result


@app.post("/api/analyze/causal-xai")
async def causal_xai(
    file: Optional[UploadFile] = File(default=None),
    face_file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    record_id: Optional[int] = Form(default=None),
    transcript: str = Form(default=""),
    text_source: str = Form(default="manual"),
    mode: str = Form(default="auto"),
    noise_snr_db: Optional[float] = Form(default=None),
) -> dict:
    raw_bytes: Optional[bytes] = None
    face_bytes: Optional[bytes] = None
    fname = "clip.wav"
    if file is not None:
        raw_bytes = await file.read()
        fname = file.filename or "clip.wav"
    elif sample_id:
        safe_id = Path(sample_id).name
        wav_path = SAMPLES_DIR / f"{safe_id}.wav"
        if wav_path.exists():
            raw_bytes = wav_path.read_bytes()
            fname = wav_path.name
        manifest_path = SAMPLES_DIR / "samples_manifest.json"
        if manifest_path.exists():
            samples = json.loads(manifest_path.read_text(encoding="utf-8"))
            match = next((s for s in samples if s["id"] == sample_id), None)
            if match and match.get("face_filename"):
                fp = SAMPLES_DIR / match["face_filename"]
                if fp.exists():
                    face_bytes = fp.read_bytes()
    elif record_id is not None:
        row = get_analysis(record_id)
        if row and row.get("audio_path"):
            p = Path(row["audio_path"])
            if p.exists():
                raw_bytes = p.read_bytes()
                fname = p.name

    if face_file is not None:
        face_bytes = await face_file.read()

    try:
        return ENGINE.causal_perturbation(
            audio_bytes=raw_bytes,
            filename=fname,
            transcript=transcript,
            face_bytes=face_bytes,
            mode=mode,
            noise_snr_db=noise_snr_db,
            text_source=text_source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class BatchTextItem(BaseModel):
    transcript: str


class BatchTextRequest(BaseModel):
    items: List[BatchTextItem]


@app.post("/api/analyze/batch-text")
def analyze_batch_text(payload: BatchTextRequest) -> dict:
    if not payload.items:
        raise HTTPException(status_code=400, detail="Provide at least one transcript.")
    results = []
    for idx, item in enumerate(payload.items[:50]):
        txt = item.transcript.strip()
        if not txt:
            continue
        res = ENGINE.analyze(audio_bytes=None, transcript=txt, mode="text")
        results.append(
            {
                "index": idx,
                "filename": f"text_{idx+1}",
                "transcript": txt,
                "predicted_emotion": res["predicted_emotion"],
                "confidence": res["confidence"],
                "valence": res["cognitive_profile"]["valence"],
                "arousal": res["cognitive_profile"]["arousal"],
                "cognitive_state": res["cognitive_profile"]["cognitive_state"],
                "word_attentions": res["xai"]["word_attentions"],
            }
        )
    return {"count": len(results), "results": results}


@app.post("/api/analyze/batch-csv")
async def analyze_batch_csv(file: UploadFile = File(...)) -> dict:
    raw = (await file.read()).decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    results = []
    for idx, row in enumerate(reader):
        if idx >= 50:
            break
        txt = (row.get("transcript") or row.get("text") or row.get("sentence") or "").strip()
        if not txt:
            continue
        res = ENGINE.analyze(audio_bytes=None, transcript=txt, mode="text")
        results.append(
            {
                "index": idx,
                "filename": f"row_{idx+1}",
                "transcript": txt,
                "expected": (row.get("emotion") or row.get("label") or "").strip().lower(),
                "predicted_emotion": res["predicted_emotion"],
                "confidence": res["confidence"],
                "cognitive_state": res["cognitive_profile"]["cognitive_state"],
                "valence": res["cognitive_profile"]["valence"],
                "arousal": res["cognitive_profile"]["arousal"],
            }
        )
    return {"count": len(results), "results": results}


@app.post("/api/analyze/batch-audio")
async def analyze_batch_audio(files: List[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Provide at least one audio file.")
    results = []
    for idx, f in enumerate(files[:25]):
        raw_bytes = await f.read()
        if not raw_bytes:
            continue
        fname = f.filename or f"clip_{idx+1}.wav"
        res = ENGINE.analyze(audio_bytes=raw_bytes, filename=fname, transcript="", mode="audio")
        results.append(
            {
                "index": idx,
                "filename": fname,
                "transcript": f"Audio-only ({res['telemetry']['duration_sec']}s)",
                "predicted_emotion": res["predicted_emotion"],
                "confidence": res["confidence"],
                "cognitive_state": res["cognitive_profile"]["cognitive_state"],
                "valence": res["cognitive_profile"]["valence"],
                "arousal": res["cognitive_profile"]["arousal"],
            }
        )
    return {"count": len(results), "results": results}


@app.get("/api/history")
def get_history(limit: int = 40) -> dict:
    items = list_analyses(limit=limit)
    for it in items:
        if it.get("has_audio"):
            it["audio_url"] = f"/api/history/{it['id']}/audio"
    return {"items": items}


@app.get("/api/history/{record_id}/audio")
def get_history_audio(record_id: int):
    row = get_analysis(record_id)
    if row is None or not row.get("audio_path"):
        raise HTTPException(status_code=404, detail="Audio not found for this record.")
    wav_path = Path(row["audio_path"])
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Audio file missing on disk.")
    return FileResponse(str(wav_path), media_type="audio/wav", filename=wav_path.name)


@app.get("/api/history/{record_id}/report.pdf")
def export_history_pdf(record_id: int):
    row = get_analysis(record_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Record not found.")
    pdf_bytes = generate_pdf_report(row)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="SynAura_Report_{record_id}.pdf"'},
    )


@app.get("/api/history/{record_id}/report.json")
def export_history_json(record_id: int):
    row = get_analysis(record_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Record not found.")
    payload = json.dumps(row, indent=2, ensure_ascii=False).encode("utf-8")
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="SynAura_Report_{record_id}.json"'},
    )


@app.delete("/api/history/{record_id}")
def remove_history(record_id: int) -> dict:
    deleted = delete_analysis(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Record not found.")
    return {"deleted": True, "id": record_id}


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    brand_dir = FRONTEND_DIST / "brand"
    if brand_dir.exists():
        app.mount("/brand", StaticFiles(directory=str(brand_dir)), name="brand")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str, request: Request):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "Not found"}, status_code=404)
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_relative_to(FRONTEND_DIST.resolve()) and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        index_file = FRONTEND_DIST / "index.html"
        html = index_file.read_text(encoding="utf-8")
        proto = request.headers.get("x-forwarded-proto", request.url.scheme or "http").split(",")[0].strip()
        host = request.headers.get("x-forwarded-host", request.headers.get("host", "127.0.0.1:8092")).split(",")[0].strip()
        return HTMLResponse(content=html.replace("__PUBLIC_ORIGIN__", f"{proto}://{host}"))
