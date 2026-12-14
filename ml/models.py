"""PyTorch Deep Learning architectures for SynAura (Tri-Modal: Audio + Text + Face Vision):
1. AudioBranchNet: ResNet-34 Audio Backbone (CMVN + Log-Mel + Delta) + 2L BiGRU + Attentive StatPool + 8-dim Prosody
2. TextBranchNet: Embedding + Phrase Conv1D + 2L BiLSTM + Word Self-Attention
3. FaceBranchNet: ConvNeXt-Tiny + SE + Spatial Attention + Grad-CAM
4. SynAuraFusionNet: Dual-Head (Conflict Detector + Conflict-Gated Tri-Modal Cross-Attention & 3-Way Cognitive Gate)
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torchvision.models as tv_models


class SEBlock2D(nn.Module):
    """Squeeze-and-Excitation channel attention for 2D feature maps."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.net(x).view(x.size(0), x.size(1), 1, 1)
        return x * scale


class AdditiveAttention(nn.Module):
    """Learnable additive attention returning pooled context + normalized step weights."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, seq: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.attn(seq).squeeze(-1)  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(mask <= 0, -1e9)
        weights = torch.softmax(scores, dim=-1)  # (B, T)
        ctx = torch.bmm(weights.unsqueeze(1), seq).squeeze(1)  # (B, D)
        return ctx, weights


class AttentiveStatsPooling(nn.Module):
    """Attentive Mean + Weighted Std pooling over temporal sequences."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn = AdditiveAttention(dim)
        self.proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

    def forward(self, seq: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, weights = self.attn(seq, mask=mask)
        diff_sq = (seq - mean.unsqueeze(1)).pow(2)
        var = torch.bmm(weights.unsqueeze(1), diff_sq).squeeze(1)
        std = torch.sqrt(var.clamp_min(1e-6))
        pooled = self.proj(torch.cat([mean, std], dim=-1))
        return pooled, weights


class AudioBranchNet(nn.Module):
    """CMVN + ResNet-34 Audio Backbone + 2L BiGRU + Attentive Stats Pooling + 8D Prosody Fusion."""

    def __init__(
        self,
        num_classes: int = 6,
        d_model: int = 128,
        dropout: float = 0.25,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        weights = tv_models.ResNet34_Weights.DEFAULT if pretrained else None
        backbone = tv_models.resnet34(weights=weights)

        # Adapt 3-channel ImageNet stem to 2-channel [Log-Mel, Delta] preserving pretrained edge kernels
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight[:, :2, :, :] * 1.5)
        backbone.conv1 = new_conv

        # Keep higher temporal resolution (~13 frames) in layer4 by using stride=(2, 1)
        backbone.layer4[0].conv1.stride = (2, 1)
        if backbone.layer4[0].downsample is not None:
            backbone.layer4[0].downsample[0].stride = (2, 1)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.stages = nn.Sequential(backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4)
        self.se = SEBlock2D(512, reduction=8)
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))  # -> (B, 512, 1, T')
        self.proj_cnn = nn.Sequential(
            nn.Linear(512, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(d_model)
        self.stat_pool = AttentiveStatsPooling(d_model)

        self.prosody_proj = nn.Sequential(
            nn.Linear(8, 48),
            nn.LayerNorm(48),
            nn.SiLU(inplace=True),
        )
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model + 48, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def encode(
        self,
        spec: torch.Tensor,
        prosody: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if prosody is None:
            prosody = torch.zeros((spec.size(0), 8), dtype=spec.dtype, device=spec.device)

        # Per-utterance spectral CMVN reduces microphone/room channel variance; loudness stays in `prosody`
        mean = spec.mean(dim=-1, keepdim=True)
        std = spec.std(dim=-1, keepdim=True).clamp_min(1e-4)
        spec_norm = (spec - mean) / std

        fmap = self.se(self.stages(self.stem(spec_norm)))  # (B, 512, 2, T')
        seq_raw = self.freq_pool(fmap).squeeze(2).transpose(1, 2)  # (B, T', 512)
        seq = self.proj_cnn(seq_raw)
        seq, _ = self.gru(seq)
        seq = self.norm(seq)
        pooled_seq, attn_weights = self.stat_pool(seq)
        p_emb = self.prosody_proj(prosody)
        pooled = self.fuse_proj(torch.cat([pooled_seq, p_emb], dim=-1))
        return seq, pooled, attn_weights

    def forward(
        self,
        spec: torch.Tensor,
        prosody: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        seq, pooled, attn_weights = self.encode(spec, prosody=prosody)
        logits = self.head(pooled)
        return {
            "logits": logits,
            "embedding": pooled,
            "seq": seq,
            "attention": attn_weights,
        }


class TextBranchNet(nn.Module):
    """Token Embedding + Phrase Conv1D + 2L BiLSTM + Self-Attention emotion text encoder."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 6,
        emb_dim: int = 96,
        d_model: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(0.20)
        self.phrase_conv = nn.Sequential(
            nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=d_model // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(d_model)
        self.word_attn = AdditiveAttention(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def encode(
        self,
        token_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask is None:
            mask = (token_ids != 0).float()
        emb = self.emb_drop(self.embedding(token_ids))
        conv_feat = self.phrase_conv(emb.transpose(1, 2)).transpose(1, 2)
        seq, _ = self.lstm(emb + 0.5 * conv_feat)
        seq = self.norm(seq)
        pooled, attn_weights = self.word_attn(seq, mask=mask)
        return seq, pooled, attn_weights

    def forward(
        self,
        token_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        seq, pooled, attn_weights = self.encode(token_ids, mask=mask)
        logits = self.head(pooled)
        return {
            "logits": logits,
            "embedding": pooled,
            "seq": seq,
            "attention": attn_weights,
        }


class FaceBranchNet(nn.Module):
    """Facial Expression Vision Encoder: ConvNeXt-Tiny + SE + Spatial Attention + Grad-CAM."""

    def __init__(self, num_classes: int = 6, d_model: int = 128, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        self.d_model = d_model
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        base = tv_models.convnext_tiny(weights=weights)
        self.features = base.features  # output channels: 768, spatial 3x3 for 112x112
        self.se = SEBlock2D(768, reduction=8)
        self.proj = nn.Sequential(
            nn.Conv2d(768, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(inplace=True),
        )
        self.spatial_attn = AdditiveAttention(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def encode(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fmap = self.se(self.features(img))  # (B, 768, H', W')
        proj_map = self.proj(fmap)          # (B, 128, H', W')
        seq = proj_map.flatten(2).transpose(1, 2)  # (B, H'*W', 128)
        pooled, attn_weights = self.spatial_attn(seq)
        return seq, pooled, attn_weights, fmap

    def forward(self, img: torch.Tensor) -> Dict[str, torch.Tensor]:
        seq, pooled, attn_weights, fmap = self.encode(img)
        logits = self.head(pooled)
        return {
            "logits": logits,
            "embedding": pooled,
            "seq": seq,
            "attention": attn_weights,
            "feature_map": fmap,
        }

    def compute_gradcam(self, img: torch.Tensor, target_class: Optional[int] = None) -> torch.Tensor:
        """Compute spatial Grad-CAM map (H', W') for a single (1, 3, H, W) face tensor."""
        self.eval()
        fmap = self.se(self.features(img))
        fmap.retain_grad()
        proj_map = self.proj(fmap)
        seq = proj_map.flatten(2).transpose(1, 2)
        pooled, _ = self.spatial_attn(seq)
        logits = self.head(pooled)
        cls_idx = int(logits.argmax(dim=-1).item()) if target_class is None else int(target_class)
        self.zero_grad(set_to_none=True)
        logits[0, cls_idx].backward()
        grads = fmap.grad
        if grads is None:
            return torch.ones(fmap.shape[2:], device=img.device)
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((fmap * weights).sum(dim=1)[0])
        return cam.detach()


class SynAuraFusionNet(nn.Module):
    """
    Dual-Head Tri-Modal Cross-Attention Network (Audio + Text + Face Vision):
      - Projects each active modality into a shared Cross-Modal Memory Bank with modality embeddings
      - Head 1 (conflict_head): Explicitly detects cross-modal semantic discrepancy / sarcasm
      - Head 2 (emotion classifier): Combines Cross-Attention + Conflict-Gated 3-Way Cognitive Gate
        so congruent modalities reinforce cleanly while detected conflicts suppress lying text.
    """

    def __init__(
        self,
        audio_encoder: AudioBranchNet,
        text_encoder: TextBranchNet,
        face_encoder: FaceBranchNet,
        num_classes: int = 6,
        d_model: int = 128,
        num_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.audio_encoder = audio_encoder
        self.text_encoder = text_encoder
        self.face_encoder = face_encoder
        self.d_model = d_model

        self.mod_embed = nn.Embedding(3, d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.audio_to_text_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)

        self.norm_a = nn.LayerNorm(d_model)
        self.norm_t = nn.LayerNorm(d_model)
        self.norm_v = nn.LayerNorm(d_model)

        self.pool_a = AdditiveAttention(d_model)
        self.pool_t = AdditiveAttention(d_model)
        self.pool_v = AdditiveAttention(d_model)

        # Dual Head 1: Auxiliary Conflict Detector driven by pairwise latent differences
        self.conflict_head = nn.Sequential(
            nn.Linear(d_model * 3, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )

        # 3-way Cognitive Modality Gate: [audio, text, face]
        self.modality_gate = nn.Sequential(
            nn.Linear(d_model * 3, 96),
            nn.GELU(),
            nn.Linear(96, 3),
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model * 4, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(
        self,
        spec: torch.Tensor,
        token_ids: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        face_img: Optional[torch.Tensor] = None,
        prosody: Optional[torch.Tensor] = None,
        has_audio: Optional[torch.Tensor] = None,
        has_text: Optional[torch.Tensor] = None,
        has_face: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = spec.size(0)
        device = spec.device
        if text_mask is None:
            text_mask = (token_ids != 0).float()
        if face_img is None:
            face_img = torch.zeros((bsz, 3, 112, 112), dtype=spec.dtype, device=device)
            if has_face is None:
                has_face = torch.zeros(bsz, dtype=torch.float32, device=device)

        ha = has_audio.view(bsz, 1) if has_audio is not None else torch.ones((bsz, 1), device=device)
        ht = has_text.view(bsz, 1) if has_text is not None else torch.ones((bsz, 1), device=device)
        hv = has_face.view(bsz, 1) if has_face is not None else torch.ones((bsz, 1), device=device)

        seq_a, base_a, raw_audio_attn = self.audio_encoder.encode(spec, prosody=prosody)
        seq_t, base_t, raw_text_attn = self.text_encoder.encode(token_ids, mask=text_mask)
        seq_v, base_v, raw_face_attn, _ = self.face_encoder.encode(face_img)

        seq_a = seq_a * ha.unsqueeze(-1)
        base_a = base_a * ha
        seq_t = seq_t * ht.unsqueeze(-1)
        base_t = base_t * ht
        seq_v = seq_v * hv.unsqueeze(-1)
        base_v = base_v * hv

        # Dual Head 1: Detect cross-modal discrepancy between active branches before fusion mixing
        pair_at = torch.abs(base_a - base_t) * (ha * ht)
        pair_av = torch.abs(base_a - base_v) * (ha * hv)
        pair_tv = torch.abs(base_t - base_v) * (ht * hv)
        conflict_logit = self.conflict_head(torch.cat([pair_at, pair_av, pair_tv], dim=-1)).squeeze(-1)
        has_nonverbal_and_text = ((ha + hv) > 0.5).float() * (ht > 0.5).float()
        conflict_prob = torch.sigmoid(conflict_logit) * has_nonverbal_and_text.squeeze(-1)

        m0 = self.mod_embed(torch.zeros((bsz, seq_a.size(1)), dtype=torch.long, device=device))
        m1 = self.mod_embed(torch.ones((bsz, seq_t.size(1)), dtype=torch.long, device=device))
        m2 = self.mod_embed(torch.full((bsz, seq_v.size(1)), 2, dtype=torch.long, device=device))

        mem_a = seq_a + m0
        mem_t = seq_t + m1
        mem_v = seq_v + m2
        memory = torch.cat([mem_a, mem_t, mem_v], dim=1)

        mask_a_pad = (ha.expand(-1, seq_a.size(1)) <= 0)
        mask_t_pad = (text_mask <= 0) | (ht.expand(-1, seq_t.size(1)) <= 0)
        mask_v_pad = (hv.expand(-1, seq_v.size(1)) <= 0)
        mem_pad_mask = torch.cat([mask_a_pad, mask_t_pad, mask_v_pad], dim=1)

        all_pad = mem_pad_mask.all(dim=1)
        if all_pad.any():
            mem_pad_mask = mem_pad_mask.clone()
            mem_pad_mask[all_pad, 0] = False

        a_cross, _ = self.cross_attn(query=mem_a, key=memory, value=memory, key_padding_mask=mem_pad_mask)
        t_cross, _ = self.cross_attn(query=mem_t, key=memory, value=memory, key_padding_mask=mem_pad_mask)
        v_cross, _ = self.cross_attn(query=mem_v, key=memory, value=memory, key_padding_mask=mem_pad_mask)

        t_kpm = mask_t_pad
        t_all_pad = t_kpm.all(dim=1)
        if t_all_pad.any():
            t_kpm = t_kpm.clone()
            t_kpm[t_all_pad, 0] = False
        _, a2t_map = self.audio_to_text_attn(query=seq_a, key=seq_t, value=seq_t, key_padding_mask=t_kpm)

        fused_a = self.norm_a(seq_a + a_cross) * ha.unsqueeze(-1)
        fused_t = self.norm_t(seq_t + t_cross) * ht.unsqueeze(-1)
        fused_v = self.norm_v(seq_v + v_cross) * hv.unsqueeze(-1)

        ctx_a, cross_audio_attn = self.pool_a(fused_a)
        ctx_t, cross_text_attn = self.pool_t(fused_t, mask=text_mask)
        ctx_v, cross_face_attn = self.pool_v(fused_v)

        ctx_a = ctx_a * ha
        ctx_t = ctx_t * ht
        ctx_v = ctx_v * hv

        # Suppress deceptive text channel smoothly ONLY when conflict_prob fires high
        text_suppress = (1.0 - 0.72 * conflict_prob).unsqueeze(-1)
        ctx_t_gated = ctx_t * text_suppress

        gate_logits = self.modality_gate(torch.cat([ctx_a, ctx_t_gated, ctx_v], dim=-1)) / 1.5
        gate_logits = torch.clamp(gate_logits, min=-1.4, max=1.4).clone()
        # Penalize text gate logit when dual conflict head detects cross-modal dishonesty
        gate_logits[:, 1] = gate_logits[:, 1] - 2.4 * conflict_prob
        if (ha <= 0).any() or (ht <= 0).any() or (hv <= 0).any():
            gate_logits[(ha <= 0).squeeze(-1), 0] = -1e4
            gate_logits[(ht <= 0).squeeze(-1), 1] = -1e4
            gate_logits[(hv <= 0).squeeze(-1), 2] = -1e4
        gate_weights = torch.softmax(gate_logits, dim=-1)  # (B, 3)

        weighted_mix = (
            gate_weights[:, 0:1] * ctx_a
            + gate_weights[:, 1:2] * ctx_t_gated
            + gate_weights[:, 2:3] * ctx_v
        )
        joint = torch.cat([ctx_a, ctx_t_gated, ctx_v, weighted_mix], dim=-1)
        logits = self.classifier(joint)

        return {
            "logits": logits,
            "joint_embedding": joint,
            "conflict_logit": conflict_logit,
            "conflict_prob": conflict_prob,
            "audio_logits": self.audio_encoder.head(base_a),
            "text_logits": self.text_encoder.head(base_t),
            "face_logits": self.face_encoder.head(base_v),
            "audio_attention": 0.5 * raw_audio_attn + 0.5 * cross_audio_attn,
            "text_attention": 0.5 * raw_text_attn + 0.5 * cross_text_attn,
            "face_attention": 0.5 * raw_face_attn + 0.5 * cross_face_attn,
            "modality_gate": gate_weights,
            "cross_map_a2t": a2t_map,
        }


CogniToneFusionNet = SynAuraFusionNet
