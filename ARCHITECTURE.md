# SynAura — System Architecture

## 1. Tri-Modal Cognitive & Deep Learning Design

SynAura models affective perception across **vocal prosody**, **linguistic semantics**, and **facial micro-expressions** with real-world safety gates (`VAD`, `No-Face Lock`, `ASR Reliability`, and `Speaker Calibration`).

```mermaid
flowchart LR
    A[Raw Audio / Live Mic / Calibration] -->|VAD Gate + CMVN Log-Mel + 8D Prosody + ΔF0| AB[AudioBranchNet: ResNet-34 + StatPool + 2L BiGRU]
    T[Typed / Bilingual Text / Whisper Translate] -->|Arabic Affect Bridge + Reliability Gate| TB[TextBranchNet: Conv1D + 2L BiLSTM + Self-Attn]
    V[Webcam 4-Frame Burst / Face Photo] -->|Dual Haar Lock 112x112| FB[FaceBranchNet: ConvNeXt-Tiny + SE + Spatial Attn]
    AB -->|Acoustic Memory + Temporal Attn| CA[Tri-Modal Cross-Attention Memory Bank]
    TB -->|Semantic Tokens + Word Attn| CA
    FB -->|Multi-Frame Visual Emb + Grad-CAM| CA
    CA --> CG[Dual-Head Conflict Detector + Conflict-Gated 3-Way Gate]
    CG --> CLS[6-Class Emotion + Entropy Gate + Valence/Arousal + 2D PCA]
```

## 2. Four-Stage Training & Dual-Head Pipeline (`ml/train.py`)
1. **Stage 1 (`AudioBranchNet`)**: `ResNet-34 + CMVN + Attentive Statistics Pooling + 2L BiGRU + 8D Prosody` trained across **117 speakers / `9,723` clips** (`RAVDESS` + `CREMA-D` + `TESS`) (`74.26%` Acc / `75.81%` Macro F1 across `1,387` unseen test clips).
2. **Stage 2 (`TextBranchNet`)**: `Embedding + Phrase Conv1D + 2L BiLSTM + Self-Attention` trained on NLP emotion tweets + expanded conversational neutral baselines (`95.04%` Acc / `91.39%` Macro F1).
3. **Stage 3 (`FaceBranchNet`)**: `ConvNeXt-Tiny + SE + Mixup + Spatial Attention + Grad-CAM` fine-tuned on `35,340` FER images (`70.88%` Acc / `69.25%` Macro F1 across `3,479` test faces).
4. **Stage 4 (`Dual-Head SynAuraFusionNet`)**: Trained with stochastic modality dropout + **16% Synthetic Conflict Triplets** driving pairwise discrepancy supervision (`conflict_head` BCE + emotion CE) so aligned channels reinforce cleanly (`93.01%` Acc / `93.41%` Macro F1, Gate `32.1% / 35.8% / 32.0%`) while conflicts suppress lying text.

## 3. Real-World Resilience Gates (`ml/inference.py`)
- **VAD Silence Gate**: Filters empty recordings or ambient room taps.
- **No-Face Lock Gate & Multi-Frame Burst**: Rejects non-face backgrounds and confidence-weights up to 4 webcam burst frames.
- **Voice-First ASR Guard**: Discounts low-reliability or ASR-transcribed words (`text_source="asr"`) so speech recognition errors cannot override vocal tone or facial expression.
- **Speaker Calibration**: Adapts baseline `F0` and energy (`POST /api/speaker-calibration`) per user via SQLite persistence.
