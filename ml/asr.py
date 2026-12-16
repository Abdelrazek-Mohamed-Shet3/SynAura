"""Offline local Whisper ASR bridge (via Apple Silicon MLX Whisper if available)."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Optional


OMNI_PYTHON = Path("/Users/a.sheta/Documents/PROJECTS/arabic-omni-agent/.venv/bin/python")
WHISPER_REPO = "mlx-community/whisper-large-v3-turbo"


def is_asr_available() -> bool:
    if OMNI_PYTHON.exists():
        return True
    try:
        import mlx_whisper  # noqa: F401
        return True
    except Exception:
        return False


_HALLUCINATIONS = {
    "thank you.", "thank you", "thanks for watching.", "thanks for watching!",
    "thanks for watching", "you", "bye.", "bye", "...", ".", "mbc",
}


def _clean_whisper_result(res: dict) -> str:
    segs = res.get("segments") or []
    if segs:
        # Use 0.85 threshold so soft syllables or accented proper names are not clipped out
        kept = [
            (seg.get("text") or "").strip()
            for seg in segs
            if float(seg.get("no_speech_prob", 0.0)) < 0.85
        ]
        txt = " ".join(k for k in kept if k).strip()
        if not txt:
            txt = (res.get("text") or "").strip()
    else:
        txt = (res.get("text") or "").strip()
    if txt.lower() in _HALLUCINATIONS:
        return ""
    return txt


def _run_mlx_in_subprocess(python_bin: str, wav_path: str) -> Optional[str]:
    script = (
        "import json, sys, mlx_whisper; "
        "path = sys.argv[1]; "
        f"repo = {WHISPER_REPO!r}; "
        "res = mlx_whisper.transcribe(path, path_or_hf_repo=repo, task='transcribe', condition_on_previous_text=False); "
        "lang = (res.get('language') or 'en').lower(); "
        "out = {'text': res.get('text', ''), 'language': lang, 'segments': res.get('segments', [])}; "
        "tr = mlx_whisper.transcribe(path, path_or_hf_repo=repo, task='translate', condition_on_previous_text=False) if lang != 'en' else None; "
        "out['translated_text'] = (tr.get('text', '') if tr else ''); "
        "out['translated_segments'] = (tr.get('segments', []) if tr else []); "
        "print(json.dumps(out))"
    )
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    proc = subprocess.run(
        [python_bin, "-c", script, wav_path],
        capture_output=True,
        text=True,
        timeout=45,
        env=env,
    )
    if proc.returncode != 0:
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return ""
    try:
        payload = json.loads(lines[-1])
        primary = _clean_whisper_result(payload)
        if payload.get("language", "en") != "en":
            translated = _clean_whisper_result(
                {"text": payload.get("translated_text", ""), "segments": payload.get("translated_segments", [])}
            )
            return translated or primary
        return primary
    except Exception:
        return lines[-1]


def transcribe_audio_bytes(raw_bytes: bytes, filename: str = "recording.webm") -> Optional[str]:
    """Transcribe speech audio locally offline. Returns None if ASR backend is unavailable."""
    if not raw_bytes:
        return None

    python_bin = str(OMNI_PYTHON) if OMNI_PYTHON.exists() else None
    suffix = Path(filename).suffix.lower() or ".webm"

    with tempfile.NamedTemporaryFile(suffix=suffix) as src_tmp, \
         tempfile.NamedTemporaryFile(suffix=".wav") as wav_tmp:
        src_tmp.write(raw_bytes)
        src_tmp.flush()

        # Normalize to 16kHz mono WAV with slight edge pad so initial/final syllables are preserved
        conv = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src_tmp.name, "-ac", "1", "-ar", "16000", "-f", "wav", wav_tmp.name],
            capture_output=True,
            text=True,
        )
        if conv.returncode != 0:
            return None

        if python_bin is not None:
            return _run_mlx_in_subprocess(python_bin, wav_tmp.name)

        try:
            import mlx_whisper
            res = mlx_whisper.transcribe(
                wav_tmp.name,
                path_or_hf_repo=WHISPER_REPO,
                task="transcribe",
                condition_on_previous_text=False,
            )
            primary = _clean_whisper_result(res)
            if (res.get("language") or "en").lower() != "en":
                tr = mlx_whisper.transcribe(
                    wav_tmp.name,
                    path_or_hf_repo=WHISPER_REPO,
                    task="translate",
                    condition_on_previous_text=False,
                )
                return _clean_whisper_result(tr) or primary
            return primary
        except Exception:
            return None
