"""End-to-end 4-stage Tri-Modal training & ablation pipeline for SynAura (Audio + Text + Face)."""

import argparse
import json
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.dataset import (
    AudioEmotionDataset,
    AudioRecord,
    FaceEmotionDataset,
    FaceRecord,
    TextEmotionDataset,
    TriModalEmotionDataset,
    discover_audio_records,
    discover_face_records,
    load_text_records,
    split_audio_records,
)
from ml.models import AudioBranchNet, FaceBranchNet, SynAuraFusionNet, TextBranchNet
from ml.taxonomy import EMOTION_LABELS
from ml.text_tokenizer import SimpleTokenizer


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CKPT_DIR = ARTIFACTS_DIR / "checkpoints"
SAMPLES_DIR = ARTIFACTS_DIR / "samples"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, object]:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(EMOTION_LABELS))), average="macro", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(EMOTION_LABELS))), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EMOTION_LABELS)))).tolist()
    per_class = [
        {
            "label": label,
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
            "support": int(per_sup[idx]),
        }
        for idx, label in enumerate(EMOTION_LABELS)
    ]
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def _class_weights_from_ids(label_ids: List[int], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(np.array(label_ids), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    weights = np.clip(weights, 0.5, 3.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_audio_branch(
    train_recs: List[AudioRecord],
    val_recs: List[AudioRecord],
    test_recs: List[AudioRecord],
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 32,
) -> Tuple[AudioBranchNet, Dict[str, object], List[Dict[str, float]]]:
    print(f"\n=== Stage 1: Training AudioBranchNet (ResNet-34 + CMVN + Attentive StatPool + 2L BiGRU + 8D Prosody) | {len(train_recs)} train / {len(val_recs)} val / {len(test_recs)} test ===")
    train_ds = AudioEmotionDataset(train_recs, augment=True)
    val_ds = AudioEmotionDataset(val_recs, augment=False)
    test_ds = AudioEmotionDataset(test_recs, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = AudioBranchNet(num_classes=len(EMOTION_LABELS), pretrained=True).to(device)
    weights = _class_weights_from_ids([r.label_id for r in train_recs], len(EMOTION_LABELS), device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    backbone_params = list(model.stem.parameters()) + list(model.stages.parameters())
    head_params = (
        list(model.se.parameters()) + list(model.proj_cnn.parameters()) + list(model.gru.parameters())
        + list(model.norm.parameters()) + list(model.stat_pool.parameters())
        + list(model.prosody_proj.parameters()) + list(model.fuse_proj.parameters()) + list(model.head.parameters())
    )
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 4e-4}, {"params": head_params, "lr": 1.2e-3}],
        weight_decay=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

    best_f1 = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for specs, prosody, labels in train_loader:
            specs, prosody, labels = specs.to(device), prosody.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(specs, prosody=prosody)
            loss = criterion(out["logits"], labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * specs.size(0)
        scheduler.step()

        model.eval()
        val_preds, val_true = [], []
        val_loss = 0.0
        with torch.no_grad():
            for specs, prosody, labels in val_loader:
                specs, prosody, labels = specs.to(device), prosody.to(device), labels.to(device)
                out = model(specs, prosody=prosody)
                val_loss += float(criterion(out["logits"], labels).item()) * specs.size(0)
                val_preds.extend(out["logits"].argmax(dim=-1).cpu().tolist())
                val_true.extend(labels.cpu().tolist())

        val_m = compute_metrics(val_true, val_preds)
        train_loss = total_loss / max(len(train_ds), 1)
        val_loss_avg = val_loss / max(len(val_ds), 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss_avg, 4),
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
            }
        )
        print(f"  [Audio] Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} val_loss={val_loss_avg:.4f} val_acc={val_m['accuracy']:.4f} val_f1={val_m['macro_f1']:.4f}")
        if val_m["macro_f1"] >= best_f1:
            best_f1 = float(val_m["macro_f1"])
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_preds, test_true = [], []
    with torch.no_grad():
        for specs, prosody, labels in test_loader:
            out = model(specs.to(device), prosody=prosody.to(device))
            test_preds.extend(out["logits"].argmax(dim=-1).cpu().tolist())
            test_true.extend(labels.tolist())
    test_m = compute_metrics(test_true, test_preds)

    rav_idx = [i for i, r in enumerate(test_recs) if r.source == "RAVDESS"]
    tess_idx = [i for i, r in enumerate(test_recs) if r.source == "TESS"]
    cre_idx = [i for i, r in enumerate(test_recs) if r.source == "CREMAD"]
    if rav_idx:
        test_m["ravdess_accuracy"] = round(accuracy_score([test_true[i] for i in rav_idx], [test_preds[i] for i in rav_idx]), 4)
    if tess_idx:
        test_m["tess_accuracy"] = round(accuracy_score([test_true[i] for i in tess_idx], [test_preds[i] for i in tess_idx]), 4)
    if cre_idx:
        test_m["cremad_accuracy"] = round(accuracy_score([test_true[i] for i in cre_idx], [test_preds[i] for i in cre_idx]), 4)

    print(f"  -> [Audio Test] Acc={test_m['accuracy']:.4f} | Macro F1={test_m['macro_f1']:.4f} | RAVDESS={test_m.get('ravdess_accuracy')} | CREMAD={test_m.get('cremad_accuracy')} | TESS={test_m.get('tess_accuracy')}")
    return model, test_m, history


def train_text_branch(
    train_recs,
    val_recs,
    test_recs,
    tokenizer: SimpleTokenizer,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 64,
) -> Tuple[TextBranchNet, Dict[str, object], List[Dict[str, float]]]:
    print(f"\n=== Stage 2: Training TextBranchNet (Conv1D + BiLSTM + Word Attention) | {len(train_recs)} train / {len(val_recs)} val / {len(test_recs)} test ===")
    train_ds = TextEmotionDataset(train_recs, tokenizer)
    val_ds = TextEmotionDataset(val_recs, tokenizer)
    test_ds = TextEmotionDataset(test_recs, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = TextBranchNet(vocab_size=tokenizer.vocab_size, num_classes=len(EMOTION_LABELS)).to(device)
    weights = _class_weights_from_ids([r.label_id for r in train_recs], len(EMOTION_LABELS), device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_f1 = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, mask, labels in train_loader:
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(ids, mask)
            loss = criterion(out["logits"], labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * ids.size(0)
        scheduler.step()

        model.eval()
        val_preds, val_true = [], []
        val_loss = 0.0
        with torch.no_grad():
            for ids, mask, labels in val_loader:
                ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
                out = model(ids, mask)
                val_loss += float(criterion(out["logits"], labels).item()) * ids.size(0)
                val_preds.extend(out["logits"].argmax(dim=-1).cpu().tolist())
                val_true.extend(labels.cpu().tolist())

        val_m = compute_metrics(val_true, val_preds)
        train_loss = total_loss / max(len(train_ds), 1)
        val_loss_avg = val_loss / max(len(val_ds), 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss_avg, 4),
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
            }
        )
        print(f"  [Text]  Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} val_loss={val_loss_avg:.4f} val_acc={val_m['accuracy']:.4f} val_f1={val_m['macro_f1']:.4f}")
        if val_m["macro_f1"] >= best_f1:
            best_f1 = float(val_m["macro_f1"])
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_preds, test_true = [], []
    with torch.no_grad():
        for ids, mask, labels in test_loader:
            out = model(ids.to(device), mask.to(device))
            test_preds.extend(out["logits"].argmax(dim=-1).cpu().tolist())
            test_true.extend(labels.tolist())
    test_m = compute_metrics(test_true, test_preds)
    print(f"  -> [Text Test]  Acc={test_m['accuracy']:.4f} | Macro F1={test_m['macro_f1']:.4f}")
    return model, test_m, history


def train_face_branch(
    train_recs: List[FaceRecord],
    val_recs: List[FaceRecord],
    test_recs: List[FaceRecord],
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 64,
) -> Tuple[FaceBranchNet, Dict[str, object], List[Dict[str, float]]]:
    print(f"\n=== Stage 3: Training FaceBranchNet (ConvNeXt-Tiny + SE + Spatial Attn + Mixup) | {len(train_recs)} train / {len(val_recs)} val / {len(test_recs)} test ===")
    train_ds = FaceEmotionDataset(train_recs, augment=True)
    val_ds = FaceEmotionDataset(val_recs, augment=False)
    test_ds = FaceEmotionDataset(test_recs, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = FaceBranchNet(num_classes=len(EMOTION_LABELS), pretrained=True).to(device)
    weights = _class_weights_from_ids([r.label_id for r in train_recs], len(EMOTION_LABELS), device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.08)
    head_params = list(model.se.parameters()) + list(model.proj.parameters()) + list(model.spatial_attn.parameters()) + list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": model.features.parameters(), "lr": 1.5e-4}, {"params": head_params, "lr": 6e-4}],
        weight_decay=5e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_f1 = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            if np.random.random() < 0.40 and imgs.size(0) > 1:
                lam = float(np.random.beta(0.25, 0.25))
                perm = torch.randperm(imgs.size(0), device=device)
                mixed_imgs = lam * imgs + (1.0 - lam) * imgs[perm]
                out = model(mixed_imgs)
                loss = lam * criterion(out["logits"], labels) + (1.0 - lam) * criterion(out["logits"], labels[perm])
            else:
                out = model(imgs)
                loss = criterion(out["logits"], labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * imgs.size(0)
        scheduler.step()

        model.eval()
        val_preds, val_true = [], []
        val_loss = 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                val_loss += float(criterion(out["logits"], labels).item()) * imgs.size(0)
                val_preds.extend(out["logits"].argmax(dim=-1).cpu().tolist())
                val_true.extend(labels.cpu().tolist())

        val_m = compute_metrics(val_true, val_preds)
        train_loss = total_loss / max(len(train_ds), 1)
        val_loss_avg = val_loss / max(len(val_ds), 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss_avg, 4),
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
            }
        )
        print(f"  [Face]  Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} val_loss={val_loss_avg:.4f} val_acc={val_m['accuracy']:.4f} val_f1={val_m['macro_f1']:.4f}")
        if val_m["macro_f1"] >= best_f1:
            best_f1 = float(val_m["macro_f1"])
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_preds, test_true = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            out = model(imgs.to(device))
            test_preds.extend(out["logits"].argmax(dim=-1).cpu().tolist())
            test_true.extend(labels.tolist())
    test_m = compute_metrics(test_true, test_preds)
    print(f"  -> [Face Test]  Acc={test_m['accuracy']:.4f} | Macro F1={test_m['macro_f1']:.4f}")
    return model, test_m, history


def train_fusion_network(
    audio_model: AudioBranchNet,
    text_model: TextBranchNet,
    face_model: FaceBranchNet,
    train_audio: List[AudioRecord],
    val_audio: List[AudioRecord],
    test_audio: List[AudioRecord],
    train_text,
    val_text,
    test_text,
    train_face: List[FaceRecord],
    val_face: List[FaceRecord],
    test_face: List[FaceRecord],
    tokenizer: SimpleTokenizer,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 32,
) -> Tuple[SynAuraFusionNet, Dict[str, object], List[Dict[str, float]]]:
    print("\n=== Stage 4: Training Dual-Head SynAuraFusionNet (Conflict Detector + Tri-Modal Cross-Attention) ===")
    train_ds = TriModalEmotionDataset(train_audio, train_text, train_face, tokenizer, augment=True)
    val_ds = TriModalEmotionDataset(val_audio, val_text, val_face, tokenizer, augment=False)
    test_ds = TriModalEmotionDataset(test_audio, test_text, test_face, tokenizer, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    fusion = SynAuraFusionNet(
        audio_encoder=audio_model,
        text_encoder=text_model,
        face_encoder=face_model,
        num_classes=len(EMOTION_LABELS),
    ).to(device)

    weights = _class_weights_from_ids([r.label_id for r in train_audio], len(EMOTION_LABELS), device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    conflict_bce = nn.BCEWithLogitsLoss()

    fusion_params = [
        {"params": fusion.audio_encoder.parameters(), "lr": 1.2e-4},
        {"params": fusion.text_encoder.parameters(), "lr": 1.5e-4},
        {"params": fusion.face_encoder.parameters(), "lr": 8e-5},
        {"params": fusion.mod_embed.parameters(), "lr": 1e-3},
        {"params": fusion.cross_attn.parameters(), "lr": 1e-3},
        {"params": fusion.audio_to_text_attn.parameters(), "lr": 1e-3},
        {"params": fusion.norm_a.parameters(), "lr": 1e-3},
        {"params": fusion.norm_t.parameters(), "lr": 1e-3},
        {"params": fusion.norm_v.parameters(), "lr": 1e-3},
        {"params": fusion.pool_a.parameters(), "lr": 1e-3},
        {"params": fusion.pool_t.parameters(), "lr": 1e-3},
        {"params": fusion.pool_v.parameters(), "lr": 1e-3},
        {"params": fusion.conflict_head.parameters(), "lr": 1.2e-3},
        {"params": fusion.modality_gate.parameters(), "lr": 1e-3},
        {"params": fusion.classifier.parameters(), "lr": 1e-3},
    ]
    optimizer = torch.optim.AdamW(fusion_params, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-5)

    best_f1 = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        fusion.train()
        total_loss = 0.0
        for specs, prosody, ids, mask, faces, has_a, has_t, has_f, labels, is_conflict in train_loader:
            specs, prosody = specs.to(device), prosody.to(device)
            ids, mask = ids.to(device), mask.to(device)
            faces = faces.to(device)
            has_a, has_t, has_f = has_a.to(device), has_t.to(device), has_f.to(device)
            labels, is_conflict = labels.to(device), is_conflict.to(device)

            optimizer.zero_grad()
            out = fusion(specs, ids, mask, face_img=faces, prosody=prosody, has_audio=has_a, has_text=has_t, has_face=has_f)
            ce_loss = criterion(out["logits"], labels)

            valid_c = ((has_a + has_f) > 0.5) & (has_t > 0.5)
            loss = ce_loss
            if valid_c.any():
                c_loss = conflict_bce(out["conflict_logit"][valid_c], is_conflict[valid_c])
                loss = loss + 0.65 * c_loss

            # Encourage balanced gate usage on aligned Tri-Modal examples only (allow conflict head to suppress lying text)
            all_aligned = (has_a > 0.5) & (has_t > 0.5) & (has_f > 0.5) & (is_conflict < 0.5)
            if all_aligned.any():
                g = out["modality_gate"][all_aligned].clamp_min(1e-6)
                entropy = -(g * torch.log(g)).sum(dim=-1).mean()
                loss = loss - 0.14 * entropy

            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion.parameters(), 2.0)
            optimizer.step()
            total_loss += float(ce_loss.item()) * specs.size(0)
        scheduler.step()

        fusion.eval()
        val_preds, val_true = [], []
        val_loss = 0.0
        with torch.no_grad():
            for specs, prosody, ids, mask, faces, _, _, _, labels, _ in val_loader:
                specs, prosody = specs.to(device), prosody.to(device)
                ids, mask, faces, labels = ids.to(device), mask.to(device), faces.to(device), labels.to(device)
                out = fusion(specs, ids, mask, face_img=faces, prosody=prosody)
                val_loss += float(criterion(out["logits"], labels).item()) * specs.size(0)
                val_preds.extend(out["logits"].argmax(dim=-1).cpu().tolist())
                val_true.extend(labels.cpu().tolist())

        val_m = compute_metrics(val_true, val_preds)
        train_loss = total_loss / max(len(train_ds), 1)
        val_loss_avg = val_loss / max(len(val_ds), 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss_avg, 4),
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
            }
        )
        print(f"  [TriFusion] Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} val_loss={val_loss_avg:.4f} val_acc={val_m['accuracy']:.4f} val_f1={val_m['macro_f1']:.4f}")
        if val_m["macro_f1"] >= best_f1:
            best_f1 = float(val_m["macro_f1"])
            best_state = {k: v.cpu().clone() for k, v in fusion.state_dict().items()}

    if best_state is not None:
        fusion.load_state_dict(best_state)
    fusion.eval()

    # Evaluate Tri-Modal, Bi-Modal (Audio+Text), and each Unimodal Masked Ablation on the SAME test set
    trimodal_preds, bimodal_at_preds, audio_preds, text_preds, face_preds, y_true = [], [], [], [], [], []
    gate_shares = []
    with torch.no_grad():
        for specs, prosody, ids, mask, faces, _, _, _, labels, _ in test_loader:
            specs, prosody = specs.to(device), prosody.to(device)
            ids, mask, faces = ids.to(device), mask.to(device), faces.to(device)
            bsz = specs.size(0)
            ones = torch.ones(bsz, device=device)
            zeros = torch.zeros(bsz, device=device)

            out_tri = fusion(specs, ids, mask, face_img=faces, prosody=prosody)
            trimodal_preds.extend(out_tri["logits"].argmax(dim=-1).cpu().tolist())
            gate_shares.append(out_tri["modality_gate"].cpu().numpy())

            out_at = fusion(specs, ids, mask, face_img=faces, prosody=prosody, has_audio=ones, has_text=ones, has_face=zeros)
            bimodal_at_preds.extend(out_at["logits"].argmax(dim=-1).cpu().tolist())

            out_a = fusion(specs, ids, mask, face_img=faces, prosody=prosody, has_audio=ones, has_text=zeros, has_face=zeros)
            audio_preds.extend(out_a["logits"].argmax(dim=-1).cpu().tolist())

            out_t = fusion(specs, ids, mask, face_img=faces, prosody=prosody, has_audio=zeros, has_text=ones, has_face=zeros)
            text_preds.extend(out_t["logits"].argmax(dim=-1).cpu().tolist())

            out_f = fusion(specs, ids, mask, face_img=faces, prosody=prosody, has_audio=zeros, has_text=zeros, has_face=ones)
            face_preds.extend(out_f["logits"].argmax(dim=-1).cpu().tolist())

            y_true.extend(labels.tolist())

    gates_np = np.concatenate(gate_shares, axis=0)
    mean_gates = gates_np.mean(axis=0)

    ablation = {
        "multimodal_fusion": compute_metrics(y_true, trimodal_preds),
        "bimodal_audio_text": compute_metrics(y_true, bimodal_at_preds),
        "fusion_audio_only_ablation": compute_metrics(y_true, audio_preds),
        "fusion_text_only_ablation": compute_metrics(y_true, text_preds),
        "fusion_face_only_ablation": compute_metrics(y_true, face_preds),
        "avg_audio_gate_weight": round(float(mean_gates[0]), 4),
        "avg_text_gate_weight": round(float(mean_gates[1]), 4),
        "avg_face_gate_weight": round(float(mean_gates[2]), 4),
    }
    print(f"  -> [Tri-Fusion Test] Acc={ablation['multimodal_fusion']['accuracy']:.4f} | Macro F1={ablation['multimodal_fusion']['macro_f1']:.4f} | Gate(A/T/F)={mean_gates.round(3)}")
    return fusion, ablation, history


def export_curated_samples(
    test_audio: List[AudioRecord],
    test_faces: List[FaceRecord],
) -> List[Dict[str, str]]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for old in SAMPLES_DIR.glob("*.wav"):
        old.unlink()
    for old in SAMPLES_DIR.glob("*.jpg"):
        old.unlink()

    manifest: List[Dict[str, str]] = []
    by_label: Dict[str, List[AudioRecord]] = {lbl: [] for lbl in EMOTION_LABELS}
    for r in test_audio:
        by_label[r.label].append(r)

    face_by_label: Dict[str, List[FaceRecord]] = {lbl: [] for lbl in EMOTION_LABELS}
    for fr in test_faces:
        face_by_label[fr.label].append(fr)

    example_sentences = {
        "neutral": "We are reviewing the schedule for tomorrow",
        "happy": "I am genuinely thrilled with how well this turned out",
        "sad": "I feel so exhausted and disappointed about what happened",
        "angry": "This is completely unacceptable and I am furious right now",
        "fear": "I am terrified that something might go wrong tonight",
        "surprise": "Wait what I had no idea that was going to happen",
    }

    for lbl in EMOTION_LABELS:
        candidates = by_label[lbl]
        if not candidates:
            continue
        rav = [c for c in candidates if c.source == "RAVDESS"]
        tes = [c for c in candidates if c.source == "TESS"]
        picks = []
        if rav:
            picks.append((rav[0], example_sentences[lbl]))
        if tes:
            picks.append((tes[0], tes[0].transcript))
        if not picks:
            picks.append((candidates[0], candidates[0].transcript))

        face_pool = face_by_label.get(lbl, [])

        for idx, (rec, paired_txt) in enumerate(picks[:2]):
            dst_name = f"sample_{lbl}_{rec.source.lower()}_{idx}.wav"
            dst_path = SAMPLES_DIR / dst_name
            with open(rec.path, "rb") as f:
                header = f.read(4)
            if header == b"RIFF":
                shutil.copy2(rec.path, dst_path)
            else:
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", rec.path, "-ac", "1", "-ar", "16000", str(dst_path)],
                    check=True,
                )

            face_filename = ""
            if face_pool:
                f_rec = face_pool[idx % len(face_pool)]
                face_filename = f"face_{lbl}_{idx}.jpg"
                shutil.copy2(f_rec.path, SAMPLES_DIR / face_filename)

            manifest.append(
                {
                    "id": dst_name.replace(".wav", ""),
                    "filename": dst_name,
                    "face_filename": face_filename,
                    "true_emotion": rec.label,
                    "source": rec.source,
                    "speaker": rec.speaker,
                    "spoken_transcript": rec.transcript,
                    "suggested_text": paired_txt,
                }
            )

    (SAMPLES_DIR / "samples_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="SynAura Tri-Modal Training Pipeline")
    parser.add_argument(
        "--audio-fusion-only",
        action="store_true",
        help="Reuse saved TextBranchNet, Tokenizer, and FaceBranchNet checkpoints and retrain Audio + TriFusion.",
    )
    parser.add_argument(
        "--reuse-text",
        action="store_true",
        help="Reuse saved TextBranchNet + Tokenizer checkpoints and train upgraded Audio (ResNet-34), Face (ConvNeXt-Tiny), and Dual-Head Fusion.",
    )
    args = parser.parse_args()

    t0 = time.time()
    set_seed(42)
    device = get_device()
    print(f"SynAura Tri-Modal Training Pipeline | Device: {device}")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    audio_records = discover_audio_records(DATA_DIR)
    if not audio_records:
        raise RuntimeError(f"No audio files found under {DATA_DIR}.")
    train_audio, val_audio, test_audio = split_audio_records(audio_records, seed=42)
    train_text, val_text, test_text = load_text_records(DATA_DIR, seed=42)
    train_face, val_face, test_face = discover_face_records(DATA_DIR, seed=42)
    print(f"Discovered: {len(audio_records)} audio clips | {len(train_face)+len(val_face)+len(test_face)} face images.")

    prev_metrics_path = ARTIFACTS_DIR / "metrics.json"
    prev_metrics = json.loads(prev_metrics_path.read_text(encoding="utf-8")) if prev_metrics_path.exists() else {}

    if (
        args.audio_fusion_only
        and (CKPT_DIR / "tokenizer.json").exists()
        and (CKPT_DIR / "text_branch.pt").exists()
        and (CKPT_DIR / "face_branch.pt").exists()
        and prev_metrics
    ):
        tokenizer = SimpleTokenizer.load(CKPT_DIR / "tokenizer.json")
        text_model = TextBranchNet(vocab_size=tokenizer.vocab_size, num_classes=len(EMOTION_LABELS)).to(device)
        text_model.load_state_dict(torch.load(CKPT_DIR / "text_branch.pt", map_location=device))
        face_model = FaceBranchNet(num_classes=len(EMOTION_LABELS), pretrained=False).to(device)
        face_model.load_state_dict(torch.load(CKPT_DIR / "face_branch.pt", map_location=device))
        text_test_metrics = prev_metrics["models"]["text_only"]
        face_test_metrics = prev_metrics["models"]["face_only"]
        text_hist = prev_metrics["histories"]["text_branch"]
        face_hist = prev_metrics["histories"]["face_branch"]
        print(f"Reusing TextBranchNet (Acc={text_test_metrics['accuracy']}) & FaceBranchNet (Acc={face_test_metrics['accuracy']}) checkpoints.")

        audio_model, audio_test_metrics, audio_hist = train_audio_branch(
            train_audio, val_audio, test_audio, device=device, epochs=16, batch_size=48
        )
        torch.save(audio_model.state_dict(), CKPT_DIR / "audio_branch.pt")
    elif (
        args.reuse_text
        and (CKPT_DIR / "tokenizer.json").exists()
        and (CKPT_DIR / "text_branch.pt").exists()
        and prev_metrics
    ):
        tokenizer = SimpleTokenizer.load(CKPT_DIR / "tokenizer.json")
        text_model = TextBranchNet(vocab_size=tokenizer.vocab_size, num_classes=len(EMOTION_LABELS)).to(device)
        text_model.load_state_dict(torch.load(CKPT_DIR / "text_branch.pt", map_location=device))
        text_test_metrics = prev_metrics["models"]["text_only"]
        text_hist = prev_metrics["histories"]["text_branch"]
        print(f"Reusing TextBranchNet (Acc={text_test_metrics['accuracy']}) checkpoint.")

        audio_model, audio_test_metrics, audio_hist = train_audio_branch(
            train_audio, val_audio, test_audio, device=device, epochs=16, batch_size=48
        )
        face_model, face_test_metrics, face_hist = train_face_branch(
            train_face, val_face, test_face, device=device, epochs=10, batch_size=64
        )
        torch.save(audio_model.state_dict(), CKPT_DIR / "audio_branch.pt")
        torch.save(face_model.state_dict(), CKPT_DIR / "face_branch.pt")
    else:
        all_train_texts = [r.text for r in train_text] + [r.transcript for r in train_audio]
        tokenizer = SimpleTokenizer.fit(all_train_texts, max_vocab=12000, min_freq=2)
        tokenizer.save(CKPT_DIR / "tokenizer.json")
        print(f"Tokenizer fitted | Vocab size: {tokenizer.vocab_size}")

        audio_model, audio_test_metrics, audio_hist = train_audio_branch(
            train_audio, val_audio, test_audio, device=device, epochs=16, batch_size=48
        )
        text_model, text_test_metrics, text_hist = train_text_branch(
            train_text, val_text, test_text, tokenizer=tokenizer, device=device, epochs=10, batch_size=64
        )
        face_model, face_test_metrics, face_hist = train_face_branch(
            train_face, val_face, test_face, device=device, epochs=10, batch_size=64
        )

        # Save standalone unimodal checkpoints BEFORE fusion fine-tuning
        torch.save(audio_model.state_dict(), CKPT_DIR / "audio_branch.pt")
        torch.save(text_model.state_dict(), CKPT_DIR / "text_branch.pt")
        torch.save(face_model.state_dict(), CKPT_DIR / "face_branch.pt")

    fusion_model, fusion_ablation, fusion_hist = train_fusion_network(
        audio_model=audio_model,
        text_model=text_model,
        face_model=face_model,
        train_audio=train_audio,
        val_audio=val_audio,
        test_audio=test_audio,
        train_text=train_text,
        val_text=val_text,
        test_text=test_text,
        train_face=train_face,
        val_face=val_face,
        test_face=test_face,
        tokenizer=tokenizer,
        device=device,
        epochs=10,
        batch_size=32,
    )
    torch.save(fusion_model.state_dict(), CKPT_DIR / "cognitone_fusion.pt")

    manifest = export_curated_samples(test_audio, test_face)
    elapsed = round(time.time() - t0, 1)

    metrics_payload = {
        "device": str(device),
        "training_time_sec": elapsed,
        "emotion_labels": EMOTION_LABELS,
        "dataset_summary": {
            "audio_total": len(audio_records),
            "audio_train": len(train_audio),
            "audio_val": len(val_audio),
            "audio_test": len(test_audio),
            "text_train": len(train_text),
            "text_val": len(val_text),
            "text_test": len(test_text),
            "face_train": len(train_face),
            "face_val": len(val_face),
            "face_test": len(test_face),
            "vocab_size": tokenizer.vocab_size,
        },
        "models": {
            "audio_only": audio_test_metrics,
            "text_only": text_test_metrics,
            "face_only": face_test_metrics,
            "multimodal_fusion": fusion_ablation["multimodal_fusion"],
            "ablation_paired_test": fusion_ablation,
        },
        "histories": {
            "audio_branch": audio_hist,
            "text_branch": text_hist,
            "face_branch": face_hist,
            "fusion_net": fusion_hist,
        },
        "curated_samples_count": len(manifest),
    }

    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print(f"\nTri-Modal training complete in {elapsed}s! Artifacts saved to {ARTIFACTS_DIR}.")


if __name__ == "__main__":
    main()
