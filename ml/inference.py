"""Thread-safe Tri-Modal Inference (Audio + Text + Face Vision), Grad-CAM, SNR & Causal XAI Engine."""

import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ml.audio_features import (
    SAMPLE_RATE,
    TARGET_SAMPLES,
    add_noise_snr,
    analyze_speech_activity,
    compute_visual_telemetry,
    extract_log_mel_features,
    extract_prosody_vector,
    load_audio_bytes,
)
from ml.models import AudioBranchNet, FaceBranchNet, SynAuraFusionNet, TextBranchNet
from ml.taxonomy import COGNITIVE_PROFILES, EMOTION_LABELS, ID_TO_LABEL
from ml.text_tokenizer import SimpleTokenizer
from ml.vision_features import (
    FACE_IMG_SIZE,
    decode_image_bytes,
    detect_and_crop_face,
    preprocess_face_rgb,
    render_gradcam_overlay,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CKPT_DIR = ARTIFACTS_DIR / "checkpoints"


class SynAuraInferenceEngine:
    def __init__(self, ckpt_dir: Path = CKPT_DIR) -> None:
        self.ckpt_dir = ckpt_dir
        self._lock = threading.Lock()
        self.device = self._pick_device()
        self.tokenizer: Optional[SimpleTokenizer] = None
        self.audio_model: Optional[AudioBranchNet] = None
        self.text_model: Optional[TextBranchNet] = None
        self.face_model: Optional[FaceBranchNet] = None
        self.fusion_model: Optional[SynAuraFusionNet] = None
        self.pca_mean: Optional[np.ndarray] = None
        self.pca_components: Optional[np.ndarray] = None
        self.loaded = False

    @staticmethod
    def _pick_device() -> torch.device:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def ensure_loaded(self) -> None:
        with self._lock:
            if self.loaded:
                return
            tok_path = self.ckpt_dir / "tokenizer.json"
            audio_path = self.ckpt_dir / "audio_branch.pt"
            text_path = self.ckpt_dir / "text_branch.pt"
            face_path = self.ckpt_dir / "face_branch.pt"
            fusion_path = self.ckpt_dir / "cognitone_fusion.pt"

            required = [tok_path, audio_path, text_path, face_path, fusion_path]
            if not all(p.exists() for p in required):
                raise FileNotFoundError(
                    f"Missing Tri-Modal checkpoints in {self.ckpt_dir}. Run `python3 -m ml.train` first."
                )

            self.tokenizer = SimpleTokenizer.load(tok_path)
            n_cls = len(EMOTION_LABELS)

            self.audio_model = AudioBranchNet(num_classes=n_cls, pretrained=False)
            self.audio_model.load_state_dict(torch.load(audio_path, map_location="cpu", weights_only=True))
            self.audio_model.to(self.device).eval()

            self.text_model = TextBranchNet(vocab_size=self.tokenizer.vocab_size, num_classes=n_cls)
            self.text_model.load_state_dict(torch.load(text_path, map_location="cpu", weights_only=True))
            self.text_model.to(self.device).eval()

            self.face_model = FaceBranchNet(num_classes=n_cls, pretrained=False)
            self.face_model.load_state_dict(torch.load(face_path, map_location="cpu", weights_only=True))
            self.face_model.to(self.device).eval()

            self.fusion_model = SynAuraFusionNet(
                audio_encoder=AudioBranchNet(num_classes=n_cls, pretrained=False),
                text_encoder=TextBranchNet(vocab_size=self.tokenizer.vocab_size, num_classes=n_cls),
                face_encoder=FaceBranchNet(num_classes=n_cls, pretrained=False),
                num_classes=n_cls,
            )
            self.fusion_model.load_state_dict(torch.load(fusion_path, map_location="cpu", weights_only=True))
            self.fusion_model.to(self.device).eval()

            latent_path = ARTIFACTS_DIR / "latent_map.json"
            if latent_path.exists():
                lm = json.loads(latent_path.read_text(encoding="utf-8"))
                self.pca_mean = np.array(lm["pca_mean"], dtype=np.float32)
                self.pca_components = np.array(lm["pca_components"], dtype=np.float32)

            self.loaded = True

    def _project_latent(self, joint_emb: np.ndarray) -> Optional[Dict[str, float]]:
        if self.pca_mean is None or self.pca_components is None or len(joint_emb) != len(self.pca_mean):
            return None
        centered = joint_emb - self.pca_mean
        xy = centered @ self.pca_components.T
        return {"x": round(float(xy[0]), 4), "y": round(float(xy[1]), 4)}

    @staticmethod
    def _upsample_attention(weights: List[float], target_len: int = 100) -> List[float]:
        if not weights:
            return [0.0] * target_len
        arr = np.array(weights, dtype=np.float32)
        arr = arr / max(float(arr.max()), 1e-6)
        x_old = np.linspace(0.0, 1.0, len(arr))
        x_new = np.linspace(0.0, 1.0, target_len)
        interp = np.interp(x_new, x_old, arr)
        return [round(float(v), 4) for v in interp]

    @staticmethod
    def _probs_to_dict(probs: np.ndarray) -> Dict[str, float]:
        return {EMOTION_LABELS[i]: round(float(probs[i]), 4) for i in range(len(EMOTION_LABELS))}

    @staticmethod
    def _pairwise_jsd(p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)
        eps = 1e-8
        kl_p = float(np.sum(p * np.log((p + eps) / (m + eps))))
        kl_q = float(np.sum(q * np.log((q + eps) / (m + eps))))
        return 0.5 * (kl_p + kl_q) / np.log(2.0)

    def _compute_conflict_analysis(
        self,
        audio_probs: Optional[np.ndarray],
        text_probs: Optional[np.ndarray],
        face_probs: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        active = []
        if audio_probs is not None:
            active.append(("Audio", audio_probs))
        if text_probs is not None:
            active.append(("Text", text_probs))
        if face_probs is not None:
            active.append(("Face", face_probs))

        if len(active) < 2:
            return {
                "applicable": False,
                "dissonance_score": 0.0,
                "is_conflict": False,
                "agreement_pct": 100.0,
                "status": "Unimodal Input",
                "verdict": "Single-modality analysis active (provide 2+ modalities for conflict detection).",
            }

        pair_jsds = []
        pair_cos = []
        pair_val_gaps = []
        labels_by_mod = {}
        for name, probs in active:
            labels_by_mod[name] = ID_TO_LABEL[int(np.argmax(probs))]

        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                n1, p1 = active[i]
                n2, p2 = active[j]
                pair_jsds.append(self._pairwise_jsd(p1, p2))
                denom = float(np.linalg.norm(p1) * np.linalg.norm(p2))
                pair_cos.append(float(np.dot(p1, p2) / max(denom, 1e-6)))
                v1 = COGNITIVE_PROFILES[labels_by_mod[n1]].valence
                v2 = COGNITIVE_PROFILES[labels_by_mod[n2]].valence
                pair_val_gaps.append(abs(v1 - v2) / 2.0)

        avg_jsd = float(np.mean(pair_jsds))
        avg_val_gap = float(np.mean(pair_val_gaps))
        agreement_pct = round(float(np.mean(pair_cos)) * 100.0, 1)
        dissonance = round(min(100.0, max(0.0, (0.65 * avg_jsd + 0.35 * avg_val_gap) * 100.0)), 1)

        distinct_preds = set(labels_by_mod.values())
        is_conflict = (len(distinct_preds) > 1) and (dissonance >= 36.0 or agreement_pct < 60.0)
        summary_parts = ", ".join(f"{k}: '{v}'" for k, v in labels_by_mod.items())

        if is_conflict:
            status = "Cross-Modal Conflict"
            verdict = f"Cognitive dissonance detected ({summary_parts}) — potential sarcasm, masked emotion, or internal tension."
        elif len(distinct_preds) == 1:
            only_lbl = next(iter(distinct_preds))
            status = "Modalities Aligned"
            verdict = f"All active channels reinforce '{only_lbl}' ({summary_parts})."
        else:
            status = "Subtle Divergence"
            verdict = f"Mild cross-modal nuance ({summary_parts}); Cross-Attention balanced all signals."

        return {
            "applicable": True,
            "dissonance_score": dissonance,
            "is_conflict": bool(is_conflict),
            "agreement_pct": agreement_pct,
            "status": status,
            "verdict": verdict,
        }

    def _compute_audio_timeline(self, wav: np.ndarray) -> List[Dict[str, Any]]:
        assert self.audio_model is not None
        if len(wav) < int(0.4 * SAMPLE_RATE):
            return []

        total_sec = len(wav) / SAMPLE_RATE
        num_steps = 6
        win_len = min(len(wav), max(int(1.0 * SAMPLE_RATE), len(wav) // 2))
        starts = [0] if len(wav) <= win_len else np.linspace(0, len(wav) - win_len, num_steps, dtype=int).tolist()

        specs, prosodies, centers = [], [], []
        for s in starts:
            chunk = wav[s : s + win_len]
            if len(chunk) < TARGET_SAMPLES:
                pad_l = (TARGET_SAMPLES - len(chunk)) // 2
                pad_r = TARGET_SAMPLES - len(chunk) - pad_l
                chunk_ctx = np.pad(chunk, (pad_l, pad_r), mode="constant")
            else:
                chunk_ctx = chunk[:TARGET_SAMPLES]
            specs.append(extract_log_mel_features(chunk_ctx))
            prosodies.append(extract_prosody_vector(chunk))
            centers.append(round((s + win_len / 2) / SAMPLE_RATE, 2))

        batch_s = torch.stack(specs).to(self.device)
        batch_p = torch.stack(prosodies).to(self.device)
        with torch.no_grad():
            logits = self.audio_model(batch_s, prosody=batch_p)["logits"]
            probs_batch = F.softmax(logits, dim=-1).cpu().numpy()

        timeline = []
        for t_sec, probs in zip(centers, probs_batch):
            top_i = int(np.argmax(probs))
            lbl = ID_TO_LABEL[top_i]
            arousal = sum(
                float(probs[j]) * COGNITIVE_PROFILES[EMOTION_LABELS[j]].arousal
                for j in range(len(EMOTION_LABELS))
            )
            timeline.append(
                {
                    "time_sec": min(round(total_sec, 2), t_sec),
                    "emotion": lbl,
                    "confidence": round(float(probs[top_i]), 3),
                    "arousal": round(arousal, 3),
                }
            )
        return timeline

    @staticmethod
    def _build_cross_matrix(
        a2t_map: np.ndarray, raw_tokens: List[str], num_time_bins: int = 10
    ) -> Dict[str, Any]:
        if not raw_tokens:
            return {"tokens": [], "time_labels": [], "matrix": []}
        n_tok = min(len(raw_tokens), a2t_map.shape[1])
        sub = a2t_map[:, :n_tok]
        splits = np.array_split(sub, num_time_bins, axis=0)
        binned = np.stack([blk.mean(axis=0) for blk in splits], axis=0)
        max_v = max(float(binned.max()), 1e-6)
        normed = (binned / max_v).tolist()
        return {
            "tokens": raw_tokens[:n_tok],
            "time_labels": [f"T{i+1}" for i in range(num_time_bins)],
            "matrix": [[round(float(cell), 3) for cell in row] for row in normed],
        }

    def _assess_text_reliability(
        self, raw_tokens: List[str], tok_ids: torch.Tensor, text_source: str = "manual"
    ) -> Tuple[float, float]:
        """Score how reliable transcript semantics are (guards against ASR errors and <UNK> noise)."""
        total = len(raw_tokens)
        if total == 0:
            return 0.0, 0.0
        known = sum(1 for tid in tok_ids[:total].tolist() if int(tid) > 1)
        known_ratio = known / float(total)
        rel = known_ratio ** 1.4
        if total <= 2:
            rel *= 0.40
        elif total == 3:
            rel *= 0.72
        if (text_source or "").lower() == "asr":
            # Reward clean long Whisper transcripts up to 0.55 while staying strict on short/noisy ASR
            if total >= 6 and known_ratio >= 0.65:
                rel *= 0.55
            else:
                rel *= 0.42
        return round(float(min(1.0, max(0.0, rel))), 3), round(float(known_ratio), 3)

    def analyze(
        self,
        audio_bytes: Optional[bytes] = None,
        filename: str = "recording.wav",
        transcript: str = "",
        face_bytes: Optional[bytes] = None,
        face_frames: Optional[List[bytes]] = None,
        mode: str = "auto",
        noise_snr_db: Optional[float] = None,
        text_source: str = "manual",
        speaker_baseline: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        self.ensure_loaded()
        assert self.tokenizer and self.audio_model and self.text_model and self.face_model and self.fusion_model

        clean_text = (transcript or "").strip()
        clean_source = "asr" if (text_source or "").lower() == "asr" else "manual"
        has_audio_flag = audio_bytes is not None and len(audio_bytes) > 0 and mode not in ("text", "face")
        has_text_flag = len(clean_text) > 0 and mode not in ("audio", "face")
        candidate_face_frames = [f for f in (face_frames or []) if f]
        if not candidate_face_frames and face_bytes is not None and len(face_bytes) > 0:
            candidate_face_frames = [face_bytes]
        has_face_flag = len(candidate_face_frames) > 0 and mode not in ("audio", "text")

        if not has_audio_flag and not has_text_flag and not has_face_flag:
            raise ValueError("Provide an audio recording, a facial image/frame, a text transcript, or a combination.")

        if has_text_flag:
            tok_ids, tok_mask, raw_tokens = self.tokenizer.encode(clean_text)
            text_reliability, known_ratio = self._assess_text_reliability(raw_tokens, tok_ids, clean_source)
        else:
            tok_ids, tok_mask, raw_tokens = self.tokenizer.encode("")
            text_reliability, known_ratio = 0.0, 0.0

        if has_text_flag and len(raw_tokens) == 0 and not (has_audio_flag or has_face_flag):
            raise ValueError("Transcript contains no recognizable words for text-only analysis.")

        # Face Detection Lock Gate + Multi-Frame Preprocessing BEFORE inference
        face_telemetry: Dict[str, Any] = {"face_detected": False, "frames_analyzed": len(candidate_face_frames), "frames_locked": 0, "gradcam_overlay": ""}
        locked_crops: List[np.ndarray] = []
        locked_metas: List[Dict[str, Any]] = []
        locked_tensors: List[torch.Tensor] = []
        if has_face_flag:
            for raw_img in candidate_face_frames[:6]:
                rgb = decode_image_bytes(raw_img)
                crop_rgb, face_meta = detect_and_crop_face(rgb)
                if face_meta.get("face_detected", False):
                    locked_crops.append(crop_rgb)
                    locked_metas.append(face_meta)
                    locked_tensors.append(preprocess_face_rgb(crop_rgb, size=FACE_IMG_SIZE))
            if not locked_tensors:
                if not has_audio_flag and not (has_text_flag and len(raw_tokens) > 0):
                    raise ValueError("No face detected in the image/frame. Center your face in clear lighting and try again.")
                has_face_flag = False
                face_telemetry["warning"] = "No face detected in camera frame — visual channel bypassed."

        # Audio decoding + VAD Silence Gate + Speaker Calibration delta
        audio_vad: Dict[str, Any] = {"voice_detected": False, "speech_ratio": 0.0}
        if has_audio_flag:
            wav = load_audio_bytes(audio_bytes, filename=filename, target_sr=SAMPLE_RATE)
            if noise_snr_db is not None and noise_snr_db < 40.0:
                wav = add_noise_snr(wav, snr_db=float(noise_snr_db))
            audio_vad = analyze_speech_activity(wav, sr=SAMPLE_RATE)
            if not audio_vad["voice_detected"]:
                if not has_face_flag and not (has_text_flag and len(raw_tokens) > 0):
                    raise ValueError("No active speech detected in the recording (silence or ambient noise only). Please speak clearly closer to the mic.")
                has_audio_flag = False
                wav = np.zeros(SAMPLE_RATE, dtype=np.float32)
                spec = torch.zeros((1, 2, 64, 200), dtype=torch.float32, device=self.device)
                prosody_t = torch.zeros((1, 8), dtype=torch.float32, device=self.device)
                telemetry = {
                    "duration_sec": 0.0,
                    "rms_energy": audio_vad["rms_energy"],
                    "zero_crossing_rate": 0.0,
                    "spectral_centroid_hz": 0.0,
                    "pitch_mean_hz": 0.0,
                    "pitch_std_hz": 0.0,
                    "speech_rate_sps": 0.0,
                    "pitch_contour": [],
                    "waveform": [0.0] * 100,
                    "spectrogram": [[0.0] * 100 for _ in range(32)],
                    "vad": audio_vad,
                    "warning": "Silent/ambient audio detected — acoustic stream bypassed.",
                }
            else:
                spec = extract_log_mel_features(wav).unsqueeze(0).to(self.device)
                p_vec = extract_prosody_vector(wav)
                telemetry = compute_visual_telemetry(wav, sr=SAMPLE_RATE)
                telemetry["vad"] = audio_vad
                if speaker_baseline and float(speaker_baseline.get("f0_mean_hz", 0.0)) > 0.0:
                    base_f0 = float(speaker_baseline["f0_mean_hz"])
                    base_log_rms = float(speaker_baseline.get("log_rms", p_vec[0]))
                    # Gently align speaker's neutral baseline toward corpus mean without destabilizing prosody
                    p_vec[0] = float(np.clip(p_vec[0] + 0.35 * (-0.55 - base_log_rms), -3.0, 3.0))
                    p_vec[3] = float(np.clip(p_vec[3] + 0.35 * ((180.0 - base_f0) / 250.0), -3.0, 3.0))
                    telemetry["speaker_calibrated"] = True
                    telemetry["pitch_delta_hz"] = round(float(telemetry["pitch_mean_hz"]) - base_f0, 1)
                else:
                    telemetry["speaker_calibrated"] = False
                prosody_t = p_vec.unsqueeze(0).to(self.device)
        else:
            wav = np.zeros(SAMPLE_RATE, dtype=np.float32)
            spec = torch.zeros((1, 2, 64, 200), dtype=torch.float32, device=self.device)
            prosody_t = torch.zeros((1, 8), dtype=torch.float32, device=self.device)
            telemetry = {
                "duration_sec": 0.0,
                "rms_energy": 0.0,
                "zero_crossing_rate": 0.0,
                "spectral_centroid_hz": 0.0,
                "pitch_mean_hz": 0.0,
                "pitch_std_hz": 0.0,
                "speech_rate_sps": 0.0,
                "pitch_contour": [],
                "waveform": [0.0] * 100,
                "spectrogram": [[0.0] * 100 for _ in range(32)],
                "vad": audio_vad,
            }

        # Re-evaluate text gating after VAD/Face-lock gates settle
        has_effective_text = has_text_flag and (
            len(raw_tokens) > 0 and (text_reliability >= 0.22 or not (has_audio_flag or has_face_flag))
        )

        ids_t = tok_ids.unsqueeze(0).to(self.device)
        mask_t = tok_mask.unsqueeze(0).to(self.device)

        has_a_t = torch.tensor([1.0 if has_audio_flag else 0.0], dtype=torch.float32, device=self.device)
        has_t_t = torch.tensor([1.0 if has_effective_text else 0.0], dtype=torch.float32, device=self.device)
        has_f_t = torch.tensor([1.0 if has_face_flag else 0.0], dtype=torch.float32, device=self.device)

        with self._lock:
            face_probs = None
            peak_face_idx = 0
            if has_face_flag and locked_tensors:
                face_batch = torch.stack(locked_tensors).to(self.device)
                with torch.no_grad():
                    batch_out = self.face_model(face_batch)
                    batch_probs = F.softmax(batch_out["logits"], dim=-1).cpu().numpy()
                frame_confs = batch_probs.max(axis=1)
                peak_face_idx = int(np.argmax(frame_confs))
                weights = frame_confs / max(float(frame_confs.sum()), 1e-6)
                face_probs = np.sum(batch_probs * weights[:, None], axis=0)
                face_t = locked_tensors[peak_face_idx].unsqueeze(0).to(self.device)
            else:
                face_t = torch.zeros((1, 3, FACE_IMG_SIZE, FACE_IMG_SIZE), dtype=torch.float32, device=self.device)

            with torch.no_grad():
                audio_out = self.audio_model(spec, prosody=prosody_t) if has_audio_flag else None
                text_out = self.text_model(ids_t, mask_t) if (has_text_flag and len(raw_tokens) > 0) else None
                fusion_out = self.fusion_model(
                    spec, ids_t, mask_t,
                    face_img=face_t, prosody=prosody_t,
                    has_audio=has_a_t, has_text=has_t_t, has_face=has_f_t,
                )

                fusion_probs = F.softmax(fusion_out["logits"], dim=-1)[0].cpu().numpy()
                joint_emb = fusion_out["joint_embedding"][0].cpu().numpy()
                audio_probs = F.softmax(audio_out["logits"], dim=-1)[0].cpu().numpy() if audio_out is not None else None
                text_probs = F.softmax(text_out["logits"], dim=-1)[0].cpu().numpy() if text_out is not None else None

                gate = fusion_out["modality_gate"][0].cpu().numpy()
                raw_audio_attn = fusion_out["audio_attention"][0].cpu().tolist() if has_audio_flag else []
                raw_text_attn = fusion_out["text_attention"][0].cpu().tolist() if has_effective_text else []
                a2t_map = fusion_out["cross_map_a2t"][0].cpu().numpy()
                timeline = self._compute_audio_timeline(wav) if has_audio_flag else []

            # Spatial Grad-CAM computed on the sharpest locked frame
            if has_face_flag and locked_crops:
                cam_tensor = self.face_model.compute_gradcam(face_t)
                overlay_url = render_gradcam_overlay(locked_crops[peak_face_idx], cam_tensor.cpu().numpy())
                face_telemetry = {
                    "face_detected": True,
                    "frames_analyzed": len(candidate_face_frames),
                    "frames_locked": len(locked_crops),
                    "box": locked_metas[peak_face_idx].get("box", []),
                    "gradcam_overlay": overlay_url,
                }

        n_active = int(has_audio_flag) + int(has_effective_text) + int(has_face_flag)
        conflict_analysis = self._compute_conflict_analysis(
            audio_probs,
            text_probs if has_effective_text else None,
            face_probs,
        )

        # Vocal-first & 2-of-3 consensus resolution:
        # 1) When all 3 agree (no conflict) on clean ASR, trust fusion heavily so confidence stays crisp.
        # 2) When 2 modalities agree (e.g. Audio+Face or Face+Text on clean long ASR), reinforce the consensus pair.
        # 3) Otherwise vocal prosody (+ face) leads so noisy ASR cannot hijack the decision.
        resolved_fusion_probs = fusion_probs
        eff_gate_override: Optional[Tuple[float, float, float]] = None
        a_lbl = ID_TO_LABEL[int(np.argmax(audio_probs))] if audio_probs is not None else None
        t_lbl = ID_TO_LABEL[int(np.argmax(text_probs))] if (text_probs is not None and has_effective_text) else None
        f_lbl = ID_TO_LABEL[int(np.argmax(face_probs))] if face_probs is not None else None

        if has_effective_text and (has_audio_flag or has_face_flag) and clean_source == "asr":
            w_a_eff = 0.0
            w_f_eff = 0.0
            w_t_eff = 0.0
            if audio_probs is not None and face_probs is not None and f_lbl == t_lbl and f_lbl != a_lbl and text_reliability >= 0.35:
                # 2-of-3 majority consensus: Face + clean Whisper Text agree
                w_fus = 0.32
                w_a_eff = 0.16
                w_f_eff = 0.42
                w_t_eff = 0.24 * text_reliability
                weighted_terms = [(w_fus, fusion_probs), (w_a_eff, audio_probs), (w_f_eff, face_probs), (w_t_eff, text_probs)]
            elif audio_probs is not None and face_probs is not None and a_lbl == f_lbl and a_lbl != t_lbl:
                # 2-of-3 nonverbal consensus (Audio + Face agree over conflicting ASR text)
                w_fus = 0.22
                w_a_eff = 0.42
                w_f_eff = 0.42
                w_t_eff = 0.12 * text_reliability
                weighted_terms = [(w_fus, fusion_probs), (w_a_eff, audio_probs), (w_f_eff, face_probs), (w_t_eff, text_probs)]
            elif not conflict_analysis.get("is_conflict"):
                # Aligned speech & modalities: preserve full fusion calibration while keeping audio > text share
                w_fus = 0.46
                weighted_terms = [(w_fus, fusion_probs)]
                if audio_probs is not None:
                    w_a_eff = 0.34 if face_probs is None else 0.22
                    weighted_terms.append((w_a_eff, audio_probs))
                if face_probs is not None:
                    w_f_eff = 0.34 if audio_probs is None else 0.22
                    weighted_terms.append((w_f_eff, face_probs))
                if text_probs is not None:
                    w_t_eff = 0.16 * text_reliability
                    weighted_terms.append((w_t_eff, text_probs))
            else:
                w_fus = 0.18
                weighted_terms = [(w_fus, fusion_probs)]
                if audio_probs is not None:
                    w_a_eff = 0.56 if face_probs is None else 0.38
                    weighted_terms.append((w_a_eff, audio_probs))
                if face_probs is not None:
                    w_f_eff = 0.56 if audio_probs is None else 0.38
                    weighted_terms.append((w_f_eff, face_probs))
                if text_probs is not None:
                    w_t_eff = 0.18 * text_reliability
                    weighted_terms.append((w_t_eff, text_probs))
            total_w = sum(w for w, _ in weighted_terms)
            resolved_fusion_probs = sum((w / max(total_w, 1e-6)) * p for w, p in weighted_terms)
            resolved_fusion_probs = resolved_fusion_probs / max(float(resolved_fusion_probs.sum()), 1e-6)
            eff_gate_override = (
                w_a_eff + (w_fus * float(gate[0]) if has_audio_flag else 0.0),
                w_t_eff + (w_fus * text_reliability * float(gate[1]) if has_effective_text else 0.0),
                w_f_eff + (w_fus * float(gate[2]) if has_face_flag else 0.0),
            )
        elif n_active >= 2 and conflict_analysis.get("is_conflict"):
            weighted_terms = [(0.24, fusion_probs)]
            w_a_eff = 0.0
            w_f_eff = 0.0
            w_t_eff = 0.0
            if audio_probs is not None and face_probs is not None:
                if f_lbl == t_lbl and f_lbl != a_lbl and text_reliability >= 0.45:
                    w_a_eff = 0.18 * (0.5 + 0.5 * float(audio_probs.max()))
                    w_f_eff = 0.42 * (0.5 + 0.5 * float(face_probs.max()))
                    w_t_eff = 0.30 * text_reliability * (0.5 + 0.5 * float(text_probs.max()))
                else:
                    w_a_eff = 0.38 * (0.5 + 0.5 * float(audio_probs.max()))
                    w_f_eff = 0.40 * (0.5 + 0.5 * float(face_probs.max()))
                    w_t_eff = 0.16 * text_reliability * (0.5 + 0.5 * float(text_probs.max()))
                weighted_terms.extend([(w_a_eff, audio_probs), (w_f_eff, face_probs), (w_t_eff, text_probs)])
            elif audio_probs is not None:
                w_a_eff = 0.54 * (0.5 + 0.5 * float(audio_probs.max()))
                weighted_terms.append((w_a_eff, audio_probs))
                if text_probs is not None:
                    w_t_eff = 0.22 * text_reliability * (0.5 + 0.5 * float(text_probs.max()))
                    weighted_terms.append((w_t_eff, text_probs))
            elif face_probs is not None:
                w_f_eff = 0.54 * (0.5 + 0.5 * float(face_probs.max()))
                weighted_terms.append((w_f_eff, face_probs))
                if text_probs is not None:
                    w_t_eff = 0.22 * text_reliability * (0.5 + 0.5 * float(text_probs.max()))
                    weighted_terms.append((w_t_eff, text_probs))
            total_w = sum(w for w, _ in weighted_terms)
            resolved_fusion_probs = sum((w / max(total_w, 1e-6)) * p for w, p in weighted_terms)
            resolved_fusion_probs = resolved_fusion_probs / max(float(resolved_fusion_probs.sum()), 1e-6)
            eff_gate_override = (
                w_a_eff + (0.24 * float(gate[0]) if has_audio_flag else 0.0),
                w_t_eff + (0.24 * text_reliability * float(gate[1]) if has_effective_text else 0.0),
                w_f_eff + (0.24 * float(gate[2]) if has_face_flag else 0.0),
            )

        if n_active == 3:
            active_mode = "tri_modal"
            primary_probs = resolved_fusion_probs
        elif n_active == 2:
            active_mode = (
                "audio_text" if (has_audio_flag and has_effective_text)
                else "audio_face" if (has_audio_flag and has_face_flag)
                else "text_face"
            )
            primary_probs = resolved_fusion_probs
        elif has_audio_flag:
            active_mode = "audio_only"
            primary_probs = 0.65 * audio_probs + 0.35 * resolved_fusion_probs
        elif has_effective_text:
            active_mode = "text_only"
            primary_probs = 0.65 * text_probs + 0.35 * resolved_fusion_probs
        else:
            active_mode = "face_only"
            primary_probs = 0.65 * face_probs + 0.35 * resolved_fusion_probs

        if eff_gate_override is not None:
            raw_a, raw_t, raw_f = eff_gate_override
        else:
            raw_a = float(gate[0]) if has_audio_flag else 0.0
            raw_t = float(gate[1]) * (text_reliability if (has_audio_flag or has_face_flag) else 1.0) if has_effective_text else 0.0
            raw_f = float(gate[2]) if has_face_flag else 0.0
        gate_sum = max(raw_a + raw_t + raw_f, 1e-6)
        audio_share = round((raw_a / gate_sum) * 100.0, 1) if has_audio_flag else 0.0
        text_share = round((raw_t / gate_sum) * 100.0, 1) if has_effective_text else 0.0
        face_share = round((raw_f / gate_sum) * 100.0, 1) if has_face_flag else 0.0

        top_idx = int(np.argmax(primary_probs))
        pred_label = ID_TO_LABEL[top_idx]
        confidence = round(float(primary_probs[top_idx]), 4)
        entropy = -sum(float(p) * float(np.log(max(float(p), 1e-8))) for p in primary_probs)
        uncertainty_pct = round(float(entropy / np.log(len(EMOTION_LABELS))) * 100.0, 1)
        confidence_status = "high" if confidence >= 0.62 else ("moderate" if confidence >= 0.40 and uncertainty_pct < 82.0 else "uncertain")
        profile = COGNITIVE_PROFILES[pred_label]

        weighted_valence = sum(
            float(primary_probs[i]) * COGNITIVE_PROFILES[EMOTION_LABELS[i]].valence
            for i in range(len(EMOTION_LABELS))
        )
        weighted_arousal = sum(
            float(primary_probs[i]) * COGNITIVE_PROFILES[EMOTION_LABELS[i]].arousal
            for i in range(len(EMOTION_LABELS))
        )

        word_attentions = []
        if raw_tokens and raw_text_attn:
            valid_w = np.array(raw_text_attn[: len(raw_tokens)], dtype=np.float32)
            max_w = max(float(valid_w.max()), 1e-6)
            for tok, w in zip(raw_tokens, valid_w):
                word_attentions.append({"token": tok, "weight": round(float(w / max_w), 4)})

        model_comparison: Dict[str, Any] = {}
        if audio_probs is not None:
            a_idx = int(np.argmax(audio_probs))
            model_comparison["audio_only"] = {
                "emotion": ID_TO_LABEL[a_idx],
                "confidence": round(float(audio_probs[a_idx]), 4),
                "probabilities": self._probs_to_dict(audio_probs),
            }
        if text_probs is not None:
            t_idx = int(np.argmax(text_probs))
            model_comparison["text_only"] = {
                "emotion": ID_TO_LABEL[t_idx],
                "confidence": round(float(text_probs[t_idx]), 4),
                "probabilities": self._probs_to_dict(text_probs),
            }
        if face_probs is not None:
            v_idx = int(np.argmax(face_probs))
            model_comparison["face_only"] = {
                "emotion": ID_TO_LABEL[v_idx],
                "confidence": round(float(face_probs[v_idx]), 4),
                "probabilities": self._probs_to_dict(face_probs),
            }
        f_idx = int(np.argmax(resolved_fusion_probs))
        model_comparison["multimodal_fusion"] = {
            "emotion": ID_TO_LABEL[f_idx],
            "confidence": round(float(resolved_fusion_probs[f_idx]), 4),
            "probabilities": self._probs_to_dict(resolved_fusion_probs),
        }

        cross_matrix = (
            self._build_cross_matrix(a2t_map, raw_tokens)
            if (has_audio_flag and has_effective_text)
            else {"tokens": [], "time_labels": [], "matrix": []}
        )

        return {
            "mode": active_mode,
            "noise_snr_db": noise_snr_db,
            "transcript": clean_text,
            "text_source": clean_source,
            "text_reliability": text_reliability,
            "known_token_ratio": known_ratio,
            "predicted_emotion": pred_label,
            "confidence": confidence,
            "confidence_status": confidence_status,
            "uncertainty_pct": uncertainty_pct,
            "probabilities": self._probs_to_dict(primary_probs),
            "cognitive_profile": {
                "display_en": profile.display_en,
                "display_ar": profile.display_ar,
                "cognitive_state": profile.cognitive_state,
                "valence": round(weighted_valence, 3),
                "arousal": round(weighted_arousal, 3),
                "accent_hex": profile.accent_hex,
            },
            "modality_contribution": {
                "audio_pct": audio_share,
                "text_pct": text_share,
                "face_pct": face_share,
                "agreement_pct": conflict_analysis["agreement_pct"],
            },
            "conflict_analysis": conflict_analysis,
            "model_comparison": model_comparison,
            "timeline": timeline,
            "latent_point": self._project_latent(joint_emb),
            "face_telemetry": face_telemetry,
            "xai": {
                "temporal_attention": self._upsample_attention(raw_audio_attn, 100),
                "word_attentions": word_attentions,
                "cross_attention_matrix": cross_matrix,
            },
            "telemetry": telemetry,
        }

    def causal_perturbation(
        self,
        audio_bytes: Optional[bytes] = None,
        filename: str = "recording.wav",
        transcript: str = "",
        face_bytes: Optional[bytes] = None,
        mode: str = "auto",
        noise_snr_db: Optional[float] = None,
        text_source: str = "manual",
    ) -> Dict[str, Any]:
        base = self.analyze(
            audio_bytes=audio_bytes,
            filename=filename,
            transcript=transcript,
            face_bytes=face_bytes,
            mode=mode,
            noise_snr_db=noise_snr_db,
            text_source=text_source,
        )
        target_emotion = base["predicted_emotion"]
        base_prob = float(base["probabilities"][target_emotion])

        words = (transcript or "").strip().split()
        word_impacts = []
        if words and mode not in ("audio", "face"):
            for i, word in enumerate(words[:14]):
                occluded_txt = " ".join(words[:i] + words[i + 1 :])
                if not occluded_txt and not (audio_bytes and mode != "text") and not face_bytes:
                    delta = -base_prob
                else:
                    sub = self.analyze(
                        audio_bytes=audio_bytes,
                        filename=filename,
                        transcript=occluded_txt,
                        face_bytes=face_bytes,
                        mode=mode,
                        noise_snr_db=noise_snr_db,
                        text_source=text_source,
                    )
                    delta = float(sub["probabilities"][target_emotion]) - base_prob
                word_impacts.append(
                    {
                        "token": word,
                        "delta_pct": round(delta * 100.0, 2),
                        "importance": round(max(0.0, -delta * 100.0), 2),
                    }
                )

        audio_impacts = []
        if audio_bytes and mode not in ("text", "face"):
            wav = load_audio_bytes(audio_bytes, filename=filename, target_sr=SAMPLE_RATE)
            if noise_snr_db is not None and noise_snr_db < 40.0:
                wav = add_noise_snr(wav, snr_db=float(noise_snr_db))
            assert self.tokenizer and self.fusion_model and self.audio_model
            clean_text = (transcript or "").strip()
            tok_ids, tok_mask, _ = self.tokenizer.encode(clean_text)
            ids_t = tok_ids.unsqueeze(0).to(self.device)
            mask_t = tok_mask.unsqueeze(0).to(self.device)
            has_t = torch.tensor([1.0 if clean_text else 0.0], dtype=torch.float32, device=self.device)
            has_a = torch.tensor([1.0], dtype=torch.float32, device=self.device)

            if face_bytes and mode not in ("audio", "text"):
                crop_rgb, _ = detect_and_crop_face(decode_image_bytes(face_bytes))
                face_t = preprocess_face_rgb(crop_rgb, size=FACE_IMG_SIZE).unsqueeze(0).to(self.device)
                has_f = torch.tensor([1.0], dtype=torch.float32, device=self.device)
            else:
                face_t = torch.zeros((1, 3, FACE_IMG_SIZE, FACE_IMG_SIZE), dtype=torch.float32, device=self.device)
                has_f = torch.tensor([0.0], dtype=torch.float32, device=self.device)

            n = len(wav)
            thirds = [("Early (0-33%)", 0, n // 3), ("Middle (33-66%)", n // 3, (2 * n) // 3), ("Late (66-100%)", (2 * n) // 3, n)]
            target_idx = EMOTION_LABELS.index(target_emotion)
            with self._lock, torch.no_grad():
                for label, s, e in thirds:
                    masked_wav = wav.copy()
                    masked_wav[s:e] = 0.0
                    sp = extract_log_mel_features(masked_wav).unsqueeze(0).to(self.device)
                    pr = extract_prosody_vector(masked_wav).unsqueeze(0).to(self.device)
                    if clean_text or face_bytes:
                        probs = F.softmax(
                            self.fusion_model(sp, ids_t, mask_t, face_img=face_t, prosody=pr, has_audio=has_a, has_text=has_t, has_face=has_f)["logits"],
                            dim=-1,
                        )[0].cpu().numpy()
                    else:
                        a_p = F.softmax(self.audio_model(sp, prosody=pr)["logits"], dim=-1)[0].cpu().numpy()
                        f_p = F.softmax(
                            self.fusion_model(sp, ids_t, mask_t, face_img=face_t, prosody=pr, has_audio=has_a, has_text=has_t, has_face=has_f)["logits"],
                            dim=-1,
                        )[0].cpu().numpy()
                        probs = 0.65 * a_p + 0.35 * f_p
                    delta = float(probs[target_idx]) - base_prob
                    audio_impacts.append(
                        {
                            "segment": label,
                            "delta_pct": round(delta * 100.0, 2),
                            "importance": round(max(0.0, -delta * 100.0), 2),
                        }
                    )

        return {
            "target_emotion": target_emotion,
            "base_confidence_pct": round(base_prob * 100.0, 2),
            "word_impacts": word_impacts,
            "audio_impacts": audio_impacts,
        }


ENGINE = SynAuraInferenceEngine()
CogniToneInferenceEngine = SynAuraInferenceEngine
