"""Audio decoding, resampling, and Log-Mel Spectrogram feature extraction."""

import io
import math
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning
from scipy.signal import resample_poly
import torch

warnings.filterwarnings("ignore", category=WavFileWarning)


SAMPLE_RATE = 16000
MAX_DURATION_SEC = 3.2
TARGET_SAMPLES = int(SAMPLE_RATE * MAX_DURATION_SEC)  # 51200
N_FFT = 512
HOP_LENGTH = 256
N_MELS = 64
TARGET_FRAMES = 200


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = 50.0,
    f_max: float = 7800.0,
) -> torch.Tensor:
    """Create a Slaney/HTK triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
    mel_min = _hz_to_mel(np.array([f_min]))[0]
    mel_max = _hz_to_mel(np.array([f_max]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = hz_points[m - 1], hz_points[m], hz_points[m + 1]
        up = (fft_freqs - left) / max(center - left, 1e-6)
        down = (right - fft_freqs) / max(right - center, 1e-6)
        fb[m - 1] = np.maximum(0.0, np.minimum(up, down))
    # Area normalization
    enorm = 2.0 / np.maximum(hz_points[2 : n_mels + 2] - hz_points[:n_mels], 1e-6)
    fb *= enorm[:, None]
    return torch.from_numpy(fb)


_MEL_FB = build_mel_filterbank()
_HANN = torch.hann_window(N_FFT)


def _to_float_mono(data: np.ndarray) -> np.ndarray:
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = float(max(abs(info.min), info.max))
        arr = data.astype(np.float32) / scale
    else:
        arr = data.astype(np.float32)
    return np.clip(arr, -1.0, 1.0)


def load_audio_bytes(raw_bytes: bytes, filename: str = "clip.wav", target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode WAV directly via scipy or fall back to ffmpeg for webm/mp3/m4a/ogg."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".wav":
        try:
            sr, data = wavfile.read(io.BytesIO(raw_bytes))
            mono = _to_float_mono(data)
            return resample_audio(mono, sr, target_sr)
        except Exception:
            pass

    with tempfile.NamedTemporaryFile(suffix=suffix or ".webm") as src_tmp, \
         tempfile.NamedTemporaryFile(suffix=".wav") as dst_tmp:
        src_tmp.write(raw_bytes)
        src_tmp.flush()
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", src_tmp.name,
            "-ac", "1", "-ar", str(target_sr),
            "-f", "wav", dst_tmp.name,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Audio decode failed: {proc.stderr.strip()}")
        sr, data = wavfile.read(dst_tmp.name)
        return _to_float_mono(data)


def load_wav_file(path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    try:
        sr, data = wavfile.read(path)
        mono = _to_float_mono(data)
        return resample_audio(mono, sr, target_sr)
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav") as dst_tmp:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(path),
                "-ac", "1", "-ar", str(target_sr),
                "-f", "wav", dst_tmp.name,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Audio decode failed for {path}: {proc.stderr.strip()}")
            sr, data = wavfile.read(dst_tmp.name)
            return _to_float_mono(data)


def resample_audio(mono: np.ndarray, src_sr: int, dst_sr: int = SAMPLE_RATE) -> np.ndarray:
    if src_sr == dst_sr or len(mono) == 0:
        return mono.astype(np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    return resample_poly(mono, up, down).astype(np.float32)


def normalize_waveform_length(
    wav: np.ndarray,
    target_samples: int = TARGET_SAMPLES,
    trim_silence: bool = True,
) -> np.ndarray:
    """Trim leading/trailing near-silence and pad/crop to exact target length."""
    if len(wav) == 0:
        return np.zeros(target_samples, dtype=np.float32)
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-5:
        wav = wav / peak
    if trim_silence and len(wav) > int(0.4 * SAMPLE_RATE):
        mask = np.abs(wav) > 0.025
        if np.any(mask):
            idx = np.where(mask)[0]
            pad = int(0.08 * SAMPLE_RATE)
            start = max(0, int(idx[0]) - pad)
            end = min(len(wav), int(idx[-1]) + pad)
            wav = wav[start:end]

    if len(wav) >= target_samples:
        # For longer live mic recordings (>2.7s), focus on the highest-energy speech window
        # so trailing pauses/mic clicks do not dilute the 2.0s analysis frame.
        if len(wav) > int(target_samples * 1.35):
            hop = max(1, SAMPLE_RATE // 10)
            best_start = 0
            best_energy = -1.0
            for start_i in range(0, len(wav) - target_samples + 1, hop):
                win = wav[start_i : start_i + target_samples]
                e = float(np.mean(win * win))
                if e > best_energy:
                    best_energy = e
                    best_start = start_i
            return wav[best_start : best_start + target_samples].astype(np.float32)
        offset = (len(wav) - target_samples) // 2
        return wav[offset : offset + target_samples].astype(np.float32)
    pad_total = target_samples - len(wav)
    left = pad_total // 2
    right = pad_total - left
    return np.pad(wav, (left, right), mode="constant").astype(np.float32)


def analyze_speech_activity(wav: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, Any]:
    """Simple frame-energy Voice Activity Detector (VAD) to guard against pure silence / ambient taps."""
    if len(wav) == 0:
        return {"voice_detected": False, "speech_ratio": 0.0, "rms_energy": 0.0, "peak_amplitude": 0.0}
    rms = float(np.sqrt(np.mean(wav ** 2)))
    peak = float(np.max(np.abs(wav)))
    frame_len = max(1, int(0.03 * sr))
    n_frames = max(1, len(wav) // frame_len)
    trimmed = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
    noise_floor = float(np.percentile(frame_rms, 15)) if len(frame_rms) > 4 else 0.0
    thresh = max(0.007, min(noise_floor, 0.025) * 2.0)
    active_ratio = float(np.mean(frame_rms > thresh))
    voice_detected = (peak >= 0.012) and (rms >= 0.003) and (active_ratio >= 0.04)
    return {
        "voice_detected": bool(voice_detected),
        "speech_ratio": round(active_ratio, 3),
        "rms_energy": round(rms, 5),
        "peak_amplitude": round(peak, 5),
    }


def extract_speaker_baseline(wav: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, float]:
    """Compute a neutral speaker reference profile for adaptive relative prosody telemetry."""
    if len(wav) == 0:
        return {"f0_mean_hz": 0.0, "log_rms": -1.0, "centroid_hz": 1200.0}
    rms = float(np.sqrt(np.mean(wav ** 2)))
    log_rms = float(np.log10(rms + 1e-5)) / 3.0
    p_stats = estimate_f0_pitch_and_rate(wav, sr=sr)
    tele = compute_visual_telemetry(wav, sr=sr)
    return {
        "f0_mean_hz": round(float(p_stats["pitch_mean_hz"]), 2),
        "log_rms": round(log_rms, 4),
        "centroid_hz": round(float(tele["spectral_centroid_hz"]), 2),
    }


def extract_prosody_vector(wav: np.ndarray, sr: int = SAMPLE_RATE) -> torch.Tensor:
    """
    Compute an 8-dim acoustic prosody vector BEFORE peak normalization so quiet sad/neutral
    speech and loud angry/happy speech remain separable:
      [log_rms, log_peak, crest_factor, f0_mean_norm, f0_std_norm, zcr, centroid_norm, speech_rate_norm]
    """
    if len(wav) == 0:
        return torch.zeros(8, dtype=torch.float32)

    rms = float(np.sqrt(np.mean(wav ** 2)))
    peak = float(np.max(np.abs(wav)))
    log_rms = float(np.log10(rms + 1e-5)) / 3.0          # ~ [-1.6, 0.0]
    log_peak = float(np.log10(peak + 1e-5)) / 3.0
    crest = float(min(peak / max(rms, 1e-5), 20.0)) / 10.0

    # Active segment trim for pitch/rate without changing relative energy features above
    fixed = normalize_waveform_length(wav)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(fixed))))) * 5.0

    t_wav = torch.from_numpy(fixed)
    spec = torch.stft(t_wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=_HANN, center=True, return_complex=True)
    mel = torch.matmul(_MEL_FB, spec.abs().pow(2.0)).numpy()
    freqs = np.linspace(50.0, 7800.0, N_MELS)[:, None]
    centroid = float(np.sum(mel * freqs) / max(np.sum(mel), 1e-6)) / 4000.0

    p_stats = estimate_f0_pitch_and_rate(wav, sr=sr)
    f0_mean = float(p_stats["pitch_mean_hz"]) / 250.0
    f0_std = float(p_stats["pitch_std_hz"]) / 80.0
    rate = float(p_stats["speech_rate_sps"]) / 5.0

    vec = np.array([log_rms, log_peak, crest, f0_mean, f0_std, zcr, centroid, rate], dtype=np.float32)
    return torch.from_numpy(np.clip(vec, -3.0, 3.0))


def extract_log_mel_features(wav: np.ndarray) -> torch.Tensor:
    """
    Compute 2-channel tensor (2, N_MELS, TARGET_FRAMES):
      channel 0: normalized Log-Mel spectrogram
      channel 1: temporal Delta (first derivative) of Log-Mel
    """
    fixed = normalize_waveform_length(wav)
    t_wav = torch.from_numpy(fixed)
    spec = torch.stft(
        t_wav,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=N_FFT,
        window=_HANN,
        center=True,
        return_complex=True,
    )
    power = spec.abs().pow(2.0)  # (F, T)
    mel = torch.matmul(_MEL_FB, power)  # (N_MELS, T)
    log_mel = torch.log(mel + 1e-6)

    # Fix exact frame count to TARGET_FRAMES
    if log_mel.shape[1] >= TARGET_FRAMES:
        log_mel = log_mel[:, :TARGET_FRAMES]
    else:
        log_mel = torch.nn.functional.pad(log_mel, (0, TARGET_FRAMES - log_mel.shape[1]))

    mean = log_mel.mean()
    std = log_mel.std().clamp_min(1e-5)
    norm_mel = (log_mel - mean) / std

    # Delta along time axis
    delta = torch.zeros_like(norm_mel)
    delta[:, 1:-1] = 0.5 * (norm_mel[:, 2:] - norm_mel[:, :-2])
    delta[:, 0] = norm_mel[:, 1] - norm_mel[:, 0]
    delta[:, -1] = norm_mel[:, -1] - norm_mel[:, -2]

    return torch.stack([norm_mel, delta], dim=0)


def add_noise_snr(wav: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    """Add calibrated Gaussian acoustic noise to achieve the target SNR in decibels."""
    if len(wav) == 0:
        return wav
    sig_power = float(np.mean(wav ** 2))
    if sig_power < 1e-10:
        return wav
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, math.sqrt(noise_power), size=wav.shape).astype(np.float32)
    return np.clip(wav + noise, -1.0, 1.0).astype(np.float32)


def estimate_f0_pitch_and_rate(wav: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, object]:
    """Estimate fundamental vocal pitch (F0 Hz) via autocorrelation & syllabic onset rate."""
    if len(wav) < int(0.15 * sr):
        return {"pitch_mean_hz": 0.0, "pitch_std_hz": 0.0, "speech_rate_sps": 0.0, "pitch_contour": []}

    frame_len = int(0.04 * sr)  # 40ms
    hop = int(0.02 * sr)        # 20ms
    min_lag = max(1, int(sr / 380))  # 380 Hz max F0
    max_lag = min(frame_len - 1, int(sr / 65))  # 65 Hz min F0

    f0_vals: List[float] = []
    energies: List[float] = []
    for start in range(0, len(wav) - frame_len + 1, hop):
        frame = wav[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame ** 2)))
        energies.append(rms)
        if rms < 0.025:
            continue
        frame_z = frame - float(np.mean(frame))
        ac = np.correlate(frame_z, frame_z, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-8:
            continue
        ac_norm = ac / ac[0]
        segment = ac_norm[min_lag:max_lag]
        if len(segment) == 0:
            continue
        peak_rel = int(np.argmax(segment))
        peak_val = float(segment[peak_rel])
        if peak_val >= 0.35:
            lag = min_lag + peak_rel
            f0_vals.append(float(sr / lag))

    # Syllabic onset peaks proxy (energy envelope peaks)
    speech_rate = 0.0
    if len(energies) >= 5:
        env = np.array(energies, dtype=np.float32)
        thresh = max(0.03, float(np.mean(env)) * 0.85)
        peaks = sum(
            1
            for i in range(1, len(env) - 1)
            if env[i] > thresh and env[i] > env[i - 1] and env[i] >= env[i + 1]
        )
        dur_sec = max(len(wav) / sr, 0.2)
        speech_rate = round(float(peaks / dur_sec), 2)

    if not f0_vals:
        return {"pitch_mean_hz": 0.0, "pitch_std_hz": 0.0, "speech_rate_sps": speech_rate, "pitch_contour": []}

    # Downsample contour to 16 points
    contour = [round(float(v), 1) for v in np.interp(np.linspace(0, len(f0_vals) - 1, 16), np.arange(len(f0_vals)), f0_vals)]
    return {
        "pitch_mean_hz": round(float(np.mean(f0_vals)), 1),
        "pitch_std_hz": round(float(np.std(f0_vals)), 1),
        "speech_rate_sps": speech_rate,
        "pitch_contour": contour,
    }


def compute_visual_telemetry(wav: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, object]:
    """Extract lightweight waveform envelope, spectrogram matrix, F0 pitch, and prosody stats."""
    fixed = normalize_waveform_length(wav)
    feats = extract_log_mel_features(fixed)
    mel_np = feats[0].numpy()  # (64, 200)

    # Downsample spectrogram for crisp frontend canvas rendering (32 freq bins x 100 time steps)
    mel_small = mel_np.reshape(32, 2, 100, 2).mean(axis=(1, 3))
    m_min, m_max = float(mel_small.min()), float(mel_small.max())
    mel_norm = (mel_small - m_min) / max(m_max - m_min, 1e-6)

    chunks = fixed[: (len(fixed) // 100) * 100].reshape(100, -1)
    waveform_env = np.max(np.abs(chunks), axis=1).tolist()

    rms = float(np.sqrt(np.mean(fixed ** 2)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(fixed)))))
    duration = float(len(wav) / max(sr, 1))

    spec_mag = np.exp(mel_np)
    freqs = np.linspace(50.0, 7800.0, N_MELS)[:, None]
    centroid = float(np.sum(spec_mag * freqs) / max(np.sum(spec_mag), 1e-6))
    pitch_stats = estimate_f0_pitch_and_rate(wav, sr=sr)

    return {
        "duration_sec": round(duration, 2),
        "rms_energy": round(rms, 4),
        "zero_crossing_rate": round(zcr, 4),
        "spectral_centroid_hz": round(centroid, 1),
        "pitch_mean_hz": pitch_stats["pitch_mean_hz"],
        "pitch_std_hz": pitch_stats["pitch_std_hz"],
        "speech_rate_sps": pitch_stats["speech_rate_sps"],
        "pitch_contour": pitch_stats["pitch_contour"],
        "waveform": [round(float(v), 4) for v in waveform_env],
        "spectrogram": [[round(float(v), 3) for v in row] for row in mel_norm],
    }
