"""Unit tests for SynAura Tri-Modal PyTorch architectures, SNR noise, F0 pitch, and Grad-CAM."""

import numpy as np
import torch

from ml.audio_features import (
    add_noise_snr,
    compute_visual_telemetry,
    extract_log_mel_features,
    extract_prosody_vector,
)
from ml.models import AudioBranchNet, FaceBranchNet, SynAuraFusionNet, TextBranchNet
from ml.text_tokenizer import SimpleTokenizer


def test_log_mel_snr_prosody_and_pitch_telemetry():
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    wav = 0.5 * np.sin(2.0 * np.pi * 180.0 * t).astype(np.float32)
    spec = extract_log_mel_features(wav)
    prosody = extract_prosody_vector(wav, sr=sr)
    assert tuple(spec.shape) == (2, 64, 200)
    assert tuple(prosody.shape) == (8,)
    assert torch.isfinite(spec).all() and torch.isfinite(prosody).all()

    noisy = add_noise_snr(wav, snr_db=5.0)
    assert noisy.shape == wav.shape
    assert not np.allclose(noisy, wav)

    tel = compute_visual_telemetry(wav, sr=sr)
    assert len(tel["waveform"]) == 100
    assert len(tel["spectrogram"]) == 32
    assert 150.0 <= tel["pitch_mean_hz"] <= 210.0


def test_trimodal_cross_attention_and_face_gradcam():
    tok = SimpleTokenizer.fit(["happy joyful wonderful", "angry terrible bad"], min_freq=1)
    audio_net = AudioBranchNet(num_classes=6)
    text_net = TextBranchNet(vocab_size=tok.vocab_size, num_classes=6)
    face_net = FaceBranchNet(num_classes=6, pretrained=False)
    fusion = SynAuraFusionNet(audio_net, text_net, face_net, num_classes=6)

    spec = torch.randn(2, 2, 64, 200)
    prosody = torch.randn(2, 8)
    ids, mask = tok.encode_batch(["happy wonderful", ""])
    face_img = torch.randn(2, 3, 112, 112)
    has_a = torch.tensor([1.0, 0.0])
    has_t = torch.tensor([1.0, 1.0])
    has_f = torch.tensor([1.0, 1.0])

    out = fusion(spec, ids, mask, face_img=face_img, prosody=prosody, has_audio=has_a, has_text=has_t, has_face=has_f)
    assert tuple(out["logits"].shape) == (2, 6)
    assert tuple(out["joint_embedding"].shape) == (2, 512)
    assert tuple(out["modality_gate"].shape) == (2, 3)
    assert torch.isfinite(out["logits"]).all()
    assert float(out["modality_gate"][1, 0]) < 0.01

    cam = face_net.compute_gradcam(face_img[:1])
    assert cam.ndim == 2
