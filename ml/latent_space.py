"""Compute and persist a 2D PCA Latent Embedding Space map from held-out Tri-Modal test utterances."""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.decomposition import PCA
import torch
from torch.utils.data import DataLoader

from ml.dataset import (
    TriModalEmotionDataset,
    discover_audio_records,
    discover_face_records,
    load_text_records,
    split_audio_records,
)
from ml.models import AudioBranchNet, FaceBranchNet, SynAuraFusionNet, TextBranchNet
from ml.taxonomy import EMOTION_LABELS, ID_TO_LABEL
from ml.text_tokenizer import SimpleTokenizer


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CKPT_DIR = ARTIFACTS_DIR / "checkpoints"


def build_latent_map(max_per_class: int = 45) -> Dict[str, Any]:
    tok = SimpleTokenizer.load(CKPT_DIR / "tokenizer.json")
    audio_records = discover_audio_records(DATA_DIR)
    _, _, test_audio = split_audio_records(audio_records, seed=42)
    _, _, test_text = load_text_records(DATA_DIR, seed=42)
    _, _, test_face = discover_face_records(DATA_DIR, seed=42)

    chosen = []
    counts = {i: 0 for i in range(len(EMOTION_LABELS))}
    for rec in test_audio:
        if counts[rec.label_id] < max_per_class:
            chosen.append(rec)
            counts[rec.label_id] += 1

    ds = TriModalEmotionDataset(chosen, test_text, test_face, tok, augment=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False)

    n_cls = len(EMOTION_LABELS)
    model = SynAuraFusionNet(
        audio_encoder=AudioBranchNet(num_classes=n_cls, pretrained=False),
        text_encoder=TextBranchNet(vocab_size=tok.vocab_size, num_classes=n_cls),
        face_encoder=FaceBranchNet(num_classes=n_cls, pretrained=False),
        num_classes=n_cls,
    )
    model.load_state_dict(torch.load(CKPT_DIR / "cognitone_fusion.pt", map_location="cpu", weights_only=True))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device).eval()

    embeddings: List[np.ndarray] = []
    labels: List[int] = []
    with torch.no_grad():
        for specs, prosody, ids, mask, faces, has_a, has_t, has_f, lbls, _ in loader:
            out = model(
                specs.to(device),
                ids.to(device),
                mask.to(device),
                face_img=faces.to(device),
                prosody=prosody.to(device),
                has_audio=has_a.to(device),
                has_text=has_t.to(device),
                has_face=has_f.to(device),
            )
            embeddings.append(out["joint_embedding"].cpu().numpy())
            labels.extend(lbls.tolist())

    mat = np.concatenate(embeddings, axis=0)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(mat)

    points = [
        {
            "x": round(float(x), 4),
            "y": round(float(y), 4),
            "emotion": ID_TO_LABEL[labels[idx]],
            "source": chosen[idx].source,
        }
        for idx, (x, y) in enumerate(coords)
    ]

    payload = {
        "explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_mean": [round(float(v), 6) for v in pca.mean_],
        "pca_components": [[round(float(c), 6) for c in row] for row in pca.components_],
        "points": points,
    }
    out_path = ARTIFACTS_DIR / "latent_map.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {len(points)} 2D latent points to {out_path} (var={payload['explained_variance_ratio']})")
    return payload


if __name__ == "__main__":
    build_latent_map()
