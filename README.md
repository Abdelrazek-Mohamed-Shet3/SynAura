<p align="center">
  <img src="docs/brand/synaura_banner.jpg" alt="SynAura — Tri-Modal Cognitive Affect & Cross-Modal XAI" width="100%" />
</p>

# SynAura — Tri-Modal Cross-Modal Deep Learning for Cognitive Affect & Conflict Analysis

**SynAura** is an end-to-end PyTorch Deep Learning and Cognitive Computing platform that fuses **Vocal Prosody** (`AudioBranchNet`), **Spoken Text Semantics** (`TextBranchNet`), and **Facial Expression Vision** (`FaceBranchNet`) via **Dual-Head Cross-Modal Attention Memory** (`SynAuraFusionNet`: Conflict Detector + Conflict-Gated 3-Way Cognitive Modality Gate).

## Core Capabilities
- **Four Verified PyTorch Neural Networks** (trained on Apple Silicon `MPS` across **RAVDESS + CREMA-D + TESS** [`9,723` speech clips / `117` speakers], NLP Emotion + Conversational Corpus, and Kaggle **FER** [`35,340` facial images]):
  - **`AudioBranchNet`** (`ResNet-34 + CMVN + Attentive StatPool + 2L BiGRU + 8D Prosody`): **`74.26%`** Accuracy / **`75.81%`** Macro F1 across `1,387` unseen multi-speaker test clips (`99.72%` TESS · `65.69%` CREMA-D · `63.19%` RAVDESS).
  - **`TextBranchNet`** (`Word Embedding + Phrase Conv1D + 2L BiLSTM + Self-Attention + Arabic Affect Bridge`): **`95.04%`** Accuracy / **`91.39%`** Macro F1 (`2,300` held-out sentences, `7,471` vocab).
  - **`FaceBranchNet`** (`ConvNeXt-Tiny + SE + Mixup + Spatial Attention + Grad-CAM`): **`70.88%`** Accuracy / **`69.25%`** Macro F1 (`3,479` unseen FER faces).
  - **`SynAuraFusionNet`** (`Dual-Head Conflict Detector + Tri-Modal Cross-Attention + 3-Way Gate`): **`93.01%`** Accuracy / **`93.41%`** Macro F1 (`1,387` Tri-Modal test bundles, balanced gate `32.1% Audio · 35.8% Text · 32.0% Face`).
- **5-Way Paired Ablation Study** (`1,387` test bundles):
  - `Face-Only Masked`: `63.52%` Acc (`63.53%` F1)
  - `Audio-Only Masked`: `69.21%` Acc (`70.83%` F1)
  - `Text-Only Masked`: `93.94%` Acc (`93.01%` F1)
  - `Bi-Modal (Audio + Text)`: `97.91%` Acc (`97.84%` F1)
  - `Full Tri-Modal Dual-Head`: **`93.01%`** Acc (`93.41%` F1, with Conflict Resistance)
- **Production Real-World Guards & Calibration**:
  - **Voice-First ASR Guard**: Scores `<UNK>` coverage, length, and `text_source` (`"asr"` vs `"manual"`) so misheard Speech-to-Text words never override vocal/facial affect.
  - **Acoustic VAD & Silence Gate**: Rejects/bypasses empty silence or ambient noise (`analyze_speech_activity`).
  - **No-Face Lock Gate & 4-Frame Webcam Burst**: Dual-cascade Haar lock drops background/blank frames cleanly and averages up to 4 burst frames against blinks.
  - **3-Second Neutral Speaker Calibration**: Adapts baseline `F0` & energy (`POST /api/speaker-calibration`) and reports relative pitch delta (`Δ Hz`).
  - **Bilingual Arabic & English**: Local MLX Whisper `task="translate"` for spoken Arabic + offline Egyptian/MSA Arabic-to-English Affect Bridge (`bridge_arabic_text`).
  - **Confidence & Entropy Gate**: Flags high / moderate / uncertain predictions alongside predictive entropy.
- **Explainable AI (XAI) & Diagnostics**: `COLORMAP_TURBO` Facial Grad-CAM overlay, Log-Mel Spectrogram + Temporal Attention curve, `Audio Frames × Words` Cross-Attention heatmap, Causal Leave-One-Out Perturbation, 2D PCA Latent Space (`270` points), ReportLab PDF/JSON exports, and EN/AR (`LTR`/`RTL`) frosted-glass React UI.

## Quick Start & Pretrained Weights
1. Install Python & Frontend dependencies (`pip install -r requirements.txt` and `cd frontend && npm install && npm run build`).
2. Either download the 4 pretrained `.pt` checkpoints (`audio_branch.pt`, `text_branch.pt`, `face_branch.pt`, `cognitone_fusion.pt`) from **GitHub Releases (`v1.0.0`)** into `artifacts/checkpoints/`, or train from scratch with `python3 -m ml.train --reuse-text`.
3. Launch the server:
```bash
./run.sh
# Open http://127.0.0.1:8092
```

## Standalone Google Colab Notebook & Documentation
- **Google Colab (Deep Learning & XAI only):** [notebooks/SynAura_Colab_Deep_Learning.ipynb](notebooks/SynAura_Colab_Deep_Learning.ipynb) (and executed showcase copy [SynAura_Colab_Deep_Learning.ipynb](SynAura_Colab_Deep_Learning.ipynb))
- **Architecture & Technical References:** [ARCHITECTURE.md](ARCHITECTURE.md), [docs/SynAura_Complete_Technical_Reference.pdf](docs/SynAura_Complete_Technical_Reference.pdf), [docs/SynAura_Deep_Learning_Explained.pdf](docs/SynAura_Deep_Learning_Explained.pdf)

## Training, Latent Map & Tests
```bash
python3 -m ml.train --reuse-text
python3 -m ml.latent_space
python3 -m pytest -v tests/
```
