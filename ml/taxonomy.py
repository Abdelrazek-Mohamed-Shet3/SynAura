"""Unified 6-class Cognitive Emotion & Affective Computing taxonomy."""

from dataclasses import dataclass
from typing import Dict, List


EMOTION_LABELS: List[str] = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "surprise",
]

LABEL_TO_ID: Dict[str, int] = {label: idx for idx, label in enumerate(EMOTION_LABELS)}
ID_TO_LABEL: Dict[int, str] = {idx: label for idx, label in enumerate(EMOTION_LABELS)}


@dataclass(frozen=True)
class CognitiveProfile:
    label: str
    display_en: str
    display_ar: str
    cognitive_state: str
    valence: float  # -1.0 (negative) to +1.0 (positive)
    arousal: float  # 0.0 (calm) to 1.0 (intense)
    accent_hex: str


COGNITIVE_PROFILES: Dict[str, CognitiveProfile] = {
    "neutral": CognitiveProfile(
        label="neutral",
        display_en="Neutral / Calm",
        display_ar="محايد / هادئ",
        cognitive_state="Baseline Cognitive Focus",
        valence=0.05,
        arousal=0.22,
        accent_hex="#38BDF8",
    ),
    "happy": CognitiveProfile(
        label="happy",
        display_en="Happy / Engaged",
        display_ar="سعيد / متحمس",
        cognitive_state="Positive Reward & High Engagement",
        valence=0.88,
        arousal=0.72,
        accent_hex="#10B981",
    ),
    "sad": CognitiveProfile(
        label="sad",
        display_en="Sad / Low Energy",
        display_ar="حزين / طاقة منخفضة",
        cognitive_state="Low Arousal & Cognitive Fatigue",
        valence=-0.76,
        arousal=0.24,
        accent_hex="#6366F1",
    ),
    "angry": CognitiveProfile(
        label="angry",
        display_en="Angry / Frustrated",
        display_ar="غاضب / منزعج",
        cognitive_state="High Stress & Frustration Load",
        valence=-0.84,
        arousal=0.91,
        accent_hex="#EF4444",
    ),
    "fear": CognitiveProfile(
        label="fear",
        display_en="Fear / Anxious",
        display_ar="خائف / متوتر",
        cognitive_state="Threat Vigilance & Anxiety",
        valence=-0.72,
        arousal=0.84,
        accent_hex="#F59E0B",
    ),
    "surprise": CognitiveProfile(
        label="surprise",
        display_en="Surprised / Alert",
        display_ar="مندهش / منتبه",
        cognitive_state="Cognitive Novelty & Attention Shift",
        valence=0.35,
        arousal=0.86,
        accent_hex="#06B6D4",
    ),
}
