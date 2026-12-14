"""Automated API, Tri-Modal (Audio + Text + Face), Grad-CAM, SNR & Export tests for SynAura."""

import io
import math
from pathlib import Path
import struct
import wave

import cv2
from fastapi.testclient import TestClient
import numpy as np

from backend.main import app


def _make_sine_wav(freq: float = 260.0, duration_sec: float = 1.6, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(int(sr * duration_sec)):
            val = int(12000 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _make_dummy_face_jpg() -> bytes:
    face_sample = Path("/Users/a.sheta/Documents/PROJECTS/SynAura/artifacts/samples/face_happy_0.jpg")
    if face_sample.exists():
        return face_sample.read_bytes()
    img = np.full((64, 64, 3), 180, dtype=np.uint8)
    cv2.circle(img, (32, 32), 20, (210, 190, 175), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_blank_wall_jpg() -> bytes:
    img = np.full((128, 128, 3), 155, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_silent_wav(duration_sec: float = 1.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * int(sr * duration_sec))
    return buf.getvalue()


def test_health_metrics_and_latent_map():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["brand"] == "SynAura"
        assert body["models_loaded"] is True

        m = client.get("/api/metrics")
        assert m.status_code == 200
        assert "face_only" in m.json()["models"]
        assert "multimodal_fusion" in m.json()["models"]

        lm = client.get("/api/latent-map")
        assert lm.status_code == 200
        assert len(lm.json()["points"]) > 100


def test_trimodal_xai_snr_causal_pdf_and_audio():
    with TestClient(app) as client:
        wav_bytes = _make_sine_wav()
        face_bytes = _make_dummy_face_jpg()
        r = client.post(
            "/api/analyze",
            data={
                "transcript": "I am so excited and happy today",
                "mode": "auto",
                "source_type": "test",
                "auto_transcribe": "false",
                "noise_snr_db": "5",
            },
            files=[
                ("file", ("test.wav", wav_bytes, "audio/wav")),
                ("face_file", ("face.jpg", face_bytes, "image/jpeg")),
            ],
        )
        assert r.status_code == 200
        res = r.json()
        assert res["mode"] == "tri_modal"
        assert res["noise_snr_db"] == 5.0
        assert res["latent_point"] is not None
        assert res["face_telemetry"]["gradcam_overlay"].startswith("data:image/png;base64,")
        assert "face_only" in res["model_comparison"]
        assert "pitch_mean_hz" in res["telemetry"]
        assert len(res["xai"]["temporal_attention"]) == 100
        assert len(res["xai"]["cross_attention_matrix"]["matrix"]) == 10
        assert len(res["timeline"]) >= 1

        rec_id = res["id"]

        cx = client.post(
            "/api/analyze/causal-xai",
            data={
                "record_id": str(rec_id),
                "transcript": "I am so excited and happy today",
                "mode": "auto",
            },
        )
        assert cx.status_code == 200
        assert len(cx.json()["word_impacts"]) >= 4
        assert len(cx.json()["audio_impacts"]) == 3

        aud = client.get(f"/api/history/{rec_id}/audio")
        assert aud.status_code == 200
        assert aud.content[:4] == b"RIFF"

        pdf = client.get(f"/api/history/{rec_id}/report.pdf")
        assert pdf.status_code == 200
        assert pdf.content[:4] == b"%PDF"

        js = client.get(f"/api/history/{rec_id}/report.json")
        assert js.status_code == 200
        assert js.json()["id"] == rec_id

        d = client.delete(f"/api/history/{rec_id}")
        assert d.status_code == 200


def test_samples_conflict_and_batch():
    with TestClient(app) as client:
        r = client.get("/api/samples")
        assert r.status_code == 200
        samples = r.json()["samples"]
        assert len(samples) > 0

        angry_sample = next((s for s in samples if s["true_emotion"] == "angry"), samples[0])
        a = client.post(
            f"/api/samples/{angry_sample['id']}/analyze",
            data={"transcript": "I am thrilled and joyful today", "mode": "auto"},
        )
        assert a.status_code == 200
        a_res = a.json()
        assert a_res["conflict_analysis"]["applicable"] is True
        client.delete(f"/api/history/{a_res['id']}")

        bt = client.post(
            "/api/analyze/batch-text",
            json={"items": [{"transcript": "I am furious!"}, {"transcript": "I feel happy!"}]},
        )
        assert bt.status_code == 200
        assert bt.json()["count"] == 2

        wav_bytes = _make_sine_wav()
        ba = client.post(
            "/api/analyze/batch-audio",
            files=[("files", ("clip1.wav", wav_bytes, "audio/wav"))],
        )
        assert ba.status_code == 200
        assert ba.json()["count"] == 1


def test_asr_noise_and_unk_protection():
    with TestClient(app) as client:
        angry_wav = client.get("/api/samples/sample_angry_tess_1/audio").content
        r1 = client.post(
            "/api/analyze",
            data={
                "transcript": "I am thrilled and joyful today",
                "text_source": "asr",
                "mode": "auto",
                "auto_transcribe": "false",
            },
            files={"file": ("angry.wav", angry_wav, "audio/wav")},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["text_source"] == "asr"
        assert d1["text_reliability"] <= 0.55
        assert d1["predicted_emotion"] == "angry"
        assert d1["modality_contribution"]["audio_pct"] > d1["modality_contribution"]["text_pct"]
        client.delete(f"/api/history/{d1['id']}")

        r2 = client.post(
            "/api/analyze",
            data={
                "transcript": "habibi yalla",
                "text_source": "asr",
                "mode": "auto",
                "auto_transcribe": "false",
            },
            files={"file": ("angry.wav", angry_wav, "audio/wav")},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["known_token_ratio"] == 0.0
        assert d2["predicted_emotion"] == "angry"
        assert d2["modality_contribution"]["text_pct"] == 0.0
        client.delete(f"/api/history/{d2['id']}")


def test_vad_no_face_calibration_arabic_and_multiframe():
    from pathlib import Path as _P
    with TestClient(app) as client:
        # 1) Arabic affect bridge
        ar = client.post("/api/analyze", data={"transcript": "أنا متعصب وزعلان جدا", "mode": "text"})
        assert ar.status_code == 200
        assert ar.json()["predicted_emotion"] in ("angry", "sad")
        client.delete(f"/api/history/{ar.json()['id']}")

        # 2) VAD Silence Gate: solo silence fails; with text bypasses cleanly
        silent_wav = _make_silent_wav()
        r_sil = client.post("/api/analyze", data={"mode": "audio"}, files={"file": ("sil.wav", silent_wav, "audio/wav")})
        assert r_sil.status_code == 400
        r_sil_txt = client.post(
            "/api/analyze",
            data={"transcript": "I feel so happy and excited today", "mode": "auto"},
            files={"file": ("sil.wav", silent_wav, "audio/wav")},
        )
        assert r_sil_txt.status_code == 200
        assert r_sil_txt.json()["telemetry"]["vad"]["voice_detected"] is False
        assert r_sil_txt.json()["modality_contribution"]["audio_pct"] == 0.0
        client.delete(f"/api/history/{r_sil_txt.json()['id']}")

        # 3) No-Face Lock Gate: blank wall fails solo; with text bypasses cleanly
        blank_jpg = _make_blank_wall_jpg()
        r_nf = client.post("/api/analyze", data={"mode": "face"}, files={"face_file": ("wall.jpg", blank_jpg, "image/jpeg")})
        assert r_nf.status_code == 400
        r_nf_txt = client.post(
            "/api/analyze",
            data={"transcript": "I am so angry and furious right now", "mode": "auto"},
            files={"face_file": ("wall.jpg", blank_jpg, "image/jpeg")},
        )
        assert r_nf_txt.status_code == 200
        assert r_nf_txt.json()["face_telemetry"]["face_detected"] is False
        assert r_nf_txt.json()["modality_contribution"]["face_pct"] == 0.0
        client.delete(f"/api/history/{r_nf_txt.json()['id']}")

        # 4) Multi-Frame Burst
        face_bytes = _make_dummy_face_jpg()
        burst = client.post(
            "/api/analyze",
            data={"mode": "face"},
            files=[
                ("face_files", ("f1.jpg", face_bytes, "image/jpeg")),
                ("face_files", ("f2.jpg", face_bytes, "image/jpeg")),
                ("face_files", ("f3.jpg", face_bytes, "image/jpeg")),
            ],
        )
        assert burst.status_code == 200
        assert burst.json()["face_telemetry"]["frames_locked"] == 3
        client.delete(f"/api/history/{burst.json()['id']}")

        # 5) Speaker Calibration lifecycle
        cal_wav = _make_sine_wav(freq=190.0, duration_sec=1.5)
        c_post = client.post("/api/speaker-calibration", files={"file": ("cal.wav", cal_wav, "audio/wav")})
        assert c_post.status_code == 200
        assert c_post.json()["calibrated"] is True
        c_get = client.get("/api/speaker-calibration")
        assert c_get.status_code == 200 and c_get.json()["calibrated"] is True
        c_del = client.delete("/api/speaker-calibration")
        assert c_del.status_code == 200 and c_del.json()["calibrated"] is False
