"""ReportLab Executive PDF Report Generator for CogniTone AI."""

import io
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _render_chart_png(payload: Dict[str, Any]) -> bytes:
    """Create a 2-panel high-DPI Matplotlib figure (Probabilities + Spectrogram/Attention)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), dpi=160)
    fig.patch.set_facecolor("#F4F9FC")

    # Left: Emotion probabilities
    probs = payload.get("probabilities", {})
    labels = list(probs.keys())
    vals = [probs[k] * 100.0 for k in labels]
    pred = payload.get("predicted_emotion", "")
    bar_colors = ["#0284C7" if k == pred else "#93C5FD" for k in labels]
    axes[0].bar(labels, vals, color=bar_colors, width=0.58)
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Emotion Probability Distribution (%)", fontsize=10, fontweight="bold", color="#0B1623")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].tick_params(axis="y", labelsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_facecolor("#FFFFFF")

    # Right: Spectrogram + Attention curve
    spec = np.array(payload.get("telemetry", {}).get("spectrogram", []), dtype=np.float32)
    attn = np.array(payload.get("xai", {}).get("temporal_attention", []), dtype=np.float32)
    if spec.size > 0 and np.any(spec > 0):
        axes[1].imshow(spec, origin="lower", aspect="auto", cmap="ocean")
        if attn.size > 1:
            ax2 = axes[1].twinx()
            ax2.plot(np.linspace(0, spec.shape[1] - 1, len(attn)), attn, color="white", linewidth=1.8)
            ax2.set_ylim(0, 1.15)
            ax2.set_yticks([])
        axes[1].set_title("Log-Mel Spectrogram + Temporal Attention", fontsize=10, fontweight="bold", color="#0B1623")
    else:
        # Word attention fallback chart for text-only runs
        words = payload.get("xai", {}).get("word_attentions", [])[:10]
        if words:
            axes[1].barh([w["token"] for w in words][::-1], [w["weight"] * 100 for w in words][::-1], color="#0EA5E9")
            axes[1].set_title("Top Word-Level XAI Attention (%)", fontsize=10, fontweight="bold", color="#0B1623")
        else:
            axes[1].text(0.5, 0.5, "No Audio / Text Signal", ha="center", va="center")
    axes[1].tick_params(labelsize=8)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    return buf.getvalue()


def generate_pdf_report(record: Dict[str, Any]) -> bytes:
    """Build an executive PDF report from a saved SQLite analysis row + payload."""
    payload = record.get("payload", record)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CogniTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#0A2F44"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "CogniSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    sec_style = ParagraphStyle(
        "CogniSec",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0284C7"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "CogniBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#0F172A"),
    )

    cog = payload.get("cognitive_profile", {})
    mod = payload.get("modality_contribution", {})
    conflict = payload.get("conflict_analysis", {})
    comp = payload.get("model_comparison", {})

    story = [
        Paragraph("SynAura — Cognitive Affect & Cross-Modal Diagnostic Report", title_style),
        Paragraph(
            f"Analysis ID: #{record.get('id', 'Live')} &nbsp;|&nbsp; "
            f"Timestamp: {record.get('created_at', 'N/A')} &nbsp;|&nbsp; "
            f"Mode: {payload.get('mode', 'multimodal').upper()}",
            sub_style,
        ),
    ]

    # Executive Summary Table
    summary_rows = [
        ["Predicted Emotion", f"{payload.get('predicted_emotion', '').upper()} ({round(payload.get('confidence', 0)*100, 1)}%)"],
        ["Cognitive State", cog.get("cognitive_state", "N/A")],
        ["Russell Valence / Arousal", f"Valence {cog.get('valence', 0):+.3f}  |  Arousal {cog.get('arousal', 0):.3f}"],
        ["Modality Fusion Gate", f"Audio: {mod.get('audio_pct', 0)}%  |  Text: {mod.get('text_pct', 0)}%  |  Face: {mod.get('face_pct', 0)}%"],
        ["Cross-Modal Agreement", f"{mod.get('agreement_pct', 0)}%  ({conflict.get('status', 'N/A')})"],
        ["Transcript", payload.get("transcript") or "(Audio-Only — No Transcript)"],
    ]
    t1 = Table(summary_rows, colWidths=[4.8 * cm, 13.0 * cm])
    t1.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E0F2FE")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t1)
    story.append(Spacer(1, 0.35 * cm))

    if conflict.get("verdict"):
        story.append(Paragraph("Cognitive Dissonance & Cross-Modal Assessment", sec_style))
        story.append(Paragraph(conflict["verdict"], body_style))

    # Chart Figure
    story.append(Paragraph("Acoustic & Semantic Evidence (XAI)", sec_style))
    chart_bytes = _render_chart_png(payload)
    story.append(RLImage(io.BytesIO(chart_bytes), width=17.5 * cm, height=5.9 * cm))
    story.append(Spacer(1, 0.3 * cm))

    # 3-Model Comparison Table
    story.append(Paragraph("Neural Network Architecture Breakdown", sec_style))
    model_rows = [["Network Branch", "Architecture", "Predicted Emotion", "Confidence"]]
    for key, label, desc in [
        ("audio_only", "AudioBranchNet", "2D-CNN + SE + 2L BiGRU + Prosody"),
        ("text_only", "TextBranchNet", "Conv1D + 2L BiLSTM + Self-Attention"),
        ("face_only", "FaceBranchNet", "MobileNetV3-Small + SE + Spatial Attn"),
        ("multimodal_fusion", "SynAuraFusionNet", "Tri-Modal Cross-Attention + 3-Way Gate"),
    ]:
        item = comp.get(key)
        model_rows.append(
            [
                label,
                desc,
                item["emotion"].upper() if item else "Disabled",
                f"{round(item['confidence']*100, 1)}%" if item else "—",
            ]
        )
    t2 = Table(model_rows, colWidths=[3.8 * cm, 7.6 * cm, 3.6 * cm, 2.8 * cm])
    t2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0A2F44")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t2)

    story.append(Spacer(1, 0.4 * cm))
    story.append(
        Paragraph(
            "Generated by SynAura — Multimodal Cognitive Affect & Prosody–Semantics AI (PyTorch).",
            sub_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
