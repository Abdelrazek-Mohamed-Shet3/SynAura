"""Offline local Whisper ASR bridge (via Apple Silicon MLX Whisper if available)."""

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
        kept = [
            (seg.get("text") or "").strip()
            for seg in segs
            if float(seg.get("no_speech_prob", 0.0)) < 0.65
        ]
        txt = " ".join(k for k in kept if k).strip()
    else:
        txt = (res.get("text") or "").strip()
    if txt.lower() in _HALLUCINATIONS:
        return ""
    return txt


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

        # Normalize to 16kHz mono WAV first so Whisper always gets clean PCM
        conv = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src_tmp.name, "-ac", "1", "-ar", "16000", "-f", "wav", wav_tmp.name],
            capture_output=True,
            text=True,
        )
        if conv.returncode != 0:
            return None

        if python_bin is not None:
            script = (
                "import json, sys, mlx_whisper; "
                f"res = mlx_whisper.transcribe(sys.argv[1], path_or_hf_repo={WHISPER_REPO!r}, task='translate', condition_on_previous_text=False); "
                "print(json.dumps({'text': res.get('text', ''), 'language': res.get('language', 'en'), 'segments': res.get('segments', [])}))"
            )
            env = dict(os.environ)
            env["HF_HUB_OFFLINE"] = "1"
            proc = subprocess.run(
                [python_bin, "-c", script, wav_tmp.name],
                capture_output=True,
                text=True,
                timeout=35,
                env=env,
            )
            if proc.returncode == 0:
                import json
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                if not lines:
                    return ""
                try:
                    return _clean_whisper_result(json.loads(lines[-1]))
                except Exception:
                    return lines[-1]
            return None

        try:
            import mlx_whisper
            res = mlx_whisper.transcribe(
                wav_tmp.name,
                path_or_hf_repo=WHISPER_REPO,
                task="translate",
                condition_on_previous_text=False,
            )
            return _clean_whisper_result(res)
        except Exception:
            return None
