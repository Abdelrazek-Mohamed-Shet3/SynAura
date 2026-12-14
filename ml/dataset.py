"""Dataset loaders for RAVDESS, TESS, NLP Emotion Text, and FER Facial Expressions."""

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ml.audio_features import (
    SAMPLE_RATE,
    extract_log_mel_features,
    extract_prosody_vector,
    load_wav_file,
)
from ml.taxonomy import EMOTION_LABELS, LABEL_TO_ID
from ml.text_tokenizer import SimpleTokenizer
from ml.vision_features import FACE_IMG_SIZE, preprocess_face_rgb


RAVDESS_EMOTION_MAP: Dict[str, str] = {
    "01": "neutral",
    "02": "neutral",   # calm -> neutral (balanced below)
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "08": "surprise",
}

RAVDESS_STATEMENTS: Dict[str, str] = {
    "01": "Kids are talking by the door",
    "02": "Dogs are sitting by the door",
}

CREMAD_EMOTION_MAP: Dict[str, str] = {
    "ANG": "angry",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

CREMAD_SENTENCES: Dict[str, str] = {
    "IEO": "It is eleven o clock",
    "TIE": "That is exactly what happened",
    "IOM": "I am on my way to the meeting",
    "IWW": "I wonder what this is about",
    "TAI": "The airplane is almost full",
    "MTI": "Maybe tomorrow it will be cold",
    "IWL": "I would like a new alarm clock",
    "ITH": "I think I have a doctor appointment",
    "DFA": "Do not forget a jacket",
    "ITS": "I think I have seen this before",
    "TSI": "The surface is slick",
    "WSI": "We will stop in a couple of minutes",
}

TEXT_EMOTION_MAP: Dict[str, str] = {
    "joy": "happy",
    "love": "happy",
    "sadness": "sad",
    "anger": "angry",
    "fear": "fear",
    "surprise": "surprise",
}

FER_EMOTION_MAP: Dict[str, str] = {
    "angry": "angry",
    "fear": "fear",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "surprise": "surprise",
}

# Diverse conversational neutral utterances so TextBranchNet generalizes to everyday speech
NEUTRAL_CONVERSATIONAL_CORPUS: List[str] = [
    "Hello how are you doing",
    "Hi there good morning everyone",
    "Good afternoon how is your day going",
    "Nice to meet you today",
    "What is going on right now",
    "What time does the meeting start",
    "Where is the conference room located",
    "Can you send me the updated document",
    "Let us review the schedule for tomorrow",
    "We are testing the microphone and camera",
    "The system is running in standard mode",
    "Please place the report on the desk",
    "The train arrives at platform four",
    "I am walking to the library now",
    "She read the instructions carefully",
    "He opened the window in the morning",
    "The package was delivered this afternoon",
    "Let us check the numbers one more time",
    "Kids are talking by the door",
    "Dogs are sitting by the door",
    "Say the word softly and clearly",
    "Today is an ordinary Tuesday morning",
    "Water boils at one hundred degrees",
    "The presentation starts in ten minutes",
    "Please confirm when you receive the email",
    "I have a doctor appointment at three",
    "The weather looks clear and steady",
    "We need to finish the quarterly summary",
    "Can you hear me clearly on the call",
    "Everything is organized in the folder",
    "The project files are saved on the server",
    "I am checking the calendar for next week",
    "Let me know what time works for you",
    "That sounds like a standard plan",
    "The museum opens at nine in the morning",
    "We drove down the main street",
    "Please turn off the lights before leaving",
    "I bought coffee on my way to work",
    "The notes are written on the whiteboard",
    "Turn to page twelve in the handbook",
    "I am waiting at the front entrance",
    "The printer is out of paper right now",
    "Could you pass me the notebook please",
    "We will discuss the details later today",
    "It takes twenty minutes by train",
    "The store closes at eight tonight",
    "I left my keys on the kitchen table",
    "The software update completed without changes",
    "Please write your name at the top",
    "We have four items on the agenda",
    "How long will the session take",
    "Who is joining the call this afternoon",
    "Just checking in on the status",
    "Okay let us move to the next slide",
    "Sure I can take a look at that",
    "Alright let us begin the demonstration",
    "This is a baseline audio check",
    "Reading a neutral sentence for calibration",
    "The sky is partly cloudy this evening",
    "Dinner is scheduled for seven o clock",
]

EVERYDAY_ANCHORS: List[Tuple[str, str]] = [
    ("I am genuinely thrilled with how well this turned out", "happy"),
    ("Everything is totally fine and I am feeling great today", "happy"),
    ("Oh wonderful I am completely thrilled that everything worked perfectly", "happy"),
    ("I am so happy and excited about this news", "happy"),
    ("What a fantastic day I feel awesome", "happy"),
    ("I love how smoothly everything is working", "happy"),
    ("This is completely unacceptable and I am furious", "angry"),
    ("I hate this so much it makes me really angry", "angry"),
    ("Why would anyone do something so frustrating and rude", "angry"),
    ("Stop wasting my time this is infuriating", "angry"),
    ("I feel really sad and lonely today", "sad"),
    ("I am exhausted and heartbroken about what happened", "sad"),
    ("Nothing seems to go right and I feel down", "sad"),
    ("I miss them so much it hurts", "sad"),
    ("I am scared of what might happen tonight", "fear"),
    ("I am terrified something is going to go wrong", "fear"),
    ("That sudden noise made me anxious and afraid", "fear"),
    ("Wait what I had no idea that was going to happen", "surprise"),
    ("Oh wow I never expected this to actually work", "surprise"),
    ("No way are you serious right now", "surprise"),
]


@dataclass
class AudioRecord:
    path: str
    label_id: int
    label: str
    transcript: str
    speaker: str
    source: str


@dataclass
class TextRecord:
    text: str
    label_id: int
    label: str


@dataclass
class FaceRecord:
    path: str
    label_id: int
    label: str
    split: str


def _parse_tess_emotion(path: Path) -> Optional[str]:
    token = path.stem.lower().split("_")[-1]
    tess_map = {
        "angry": "angry",
        "ang": "angry",
        "fear": "fear",
        "fea": "fear",
        "happy": "happy",
        "hap": "happy",
        "neutral": "neutral",
        "neu": "neutral",
        "sad": "sad",
        "ps": "surprise",
        "surprise": "surprise",
    }
    return tess_map.get(token)


def _parse_tess_word(path: Path) -> str:
    parts = path.stem.split("_")
    if len(parts) >= 2:
        return f"Say the word {parts[1].lower()}"
    return "Say the word clearly"


def discover_audio_records(data_dir: Path) -> List[AudioRecord]:
    records: List[AudioRecord] = []

    ravdess_root = data_dir / "raw_ravdess"
    if ravdess_root.exists():
        for wav_path in sorted(ravdess_root.rglob("*.wav")):
            parts = wav_path.stem.split("-")
            if len(parts) != 7:
                continue
            emo = RAVDESS_EMOTION_MAP.get(parts[2])
            if not emo:
                continue
            # Keep neutral (01) + strong/rep-1 calm (02) only so neutral matches 192 clips
            if parts[2] == "02" and parts[3] != "01":
                continue
            stmt = RAVDESS_STATEMENTS.get(parts[4], "Kids are talking by the door")
            actor = f"ravdess_{parts[6]}"
            records.append(
                AudioRecord(
                    path=str(wav_path),
                    label_id=LABEL_TO_ID[emo],
                    label=emo,
                    transcript=stmt,
                    speaker=actor,
                    source="RAVDESS",
                )
            )

    tess_root = data_dir / "raw_tess"
    if tess_root.exists():
        for wav_path in sorted(tess_root.rglob("*.wav")):
            emo = _parse_tess_emotion(wav_path)
            if not emo:
                continue
            stem_lower = wav_path.stem.lower()
            speaker = "tess_oaf" if stem_lower.startswith("oaf") else "tess_yaf"
            records.append(
                AudioRecord(
                    path=str(wav_path),
                    label_id=LABEL_TO_ID[emo],
                    label=emo,
                    transcript=_parse_tess_word(wav_path),
                    speaker=speaker,
                    source="TESS",
                )
            )

    cremad_root = data_dir / "raw_cremad"
    if cremad_root.exists():
        for wav_path in sorted(cremad_root.rglob("*.wav")):
            parts = wav_path.stem.split("_")
            if len(parts) != 4:
                continue
            emo = CREMAD_EMOTION_MAP.get(parts[2].upper())
            if not emo:
                continue
            stmt = CREMAD_SENTENCES.get(parts[1].upper(), "Reading a standard sentence")
            records.append(
                AudioRecord(
                    path=str(wav_path),
                    label_id=LABEL_TO_ID[emo],
                    label=emo,
                    transcript=stmt,
                    speaker=f"cremad_{parts[0]}",
                    source="CREMAD",
                )
            )

    return records


def split_audio_records(
    records: List[AudioRecord], seed: int = 42
) -> Tuple[List[AudioRecord], List[AudioRecord], List[AudioRecord]]:
    rng = random.Random(seed)
    rav_train, rav_val, rav_test = [], [], []
    cre_by_actor: Dict[str, List[AudioRecord]] = {}
    tess_by_label: Dict[int, List[AudioRecord]] = {i: [] for i in range(len(EMOTION_LABELS))}

    for r in records:
        if r.source == "RAVDESS":
            actor_num = int(r.speaker.split("_")[1])
            if actor_num >= 22:
                rav_test.append(r)
            elif actor_num >= 19:
                rav_val.append(r)
            else:
                rav_train.append(r)
        elif r.source == "CREMAD":
            cre_by_actor.setdefault(r.speaker, []).append(r)
        else:
            tess_by_label[r.label_id].append(r)

    cre_train, cre_val, cre_test = [], [], []
    if cre_by_actor:
        actors = sorted(cre_by_actor.keys())
        rng.shuffle(actors)
        n_cre = len(actors)
        n_test_a = max(1, int(0.15 * n_cre))
        n_val_a = max(1, int(0.15 * n_cre))
        test_actors = set(actors[:n_test_a])
        val_actors = set(actors[n_test_a : n_test_a + n_val_a])
        for actor, items in cre_by_actor.items():
            if actor in test_actors:
                cre_test.extend(items)
            elif actor in val_actors:
                cre_val.extend(items)
            else:
                cre_train.extend(items)

    tess_train, tess_val, tess_test = [], [], []
    for _, items in tess_by_label.items():
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(0.15 * n)) if n >= 7 else 0
        n_val = max(1, int(0.15 * n)) if n >= 7 else 0
        tess_test.extend(items[:n_test])
        tess_val.extend(items[n_test : n_test + n_val])
        tess_train.extend(items[n_test + n_val :])

    # Balance multi-speaker RAVDESS + CREMA-D + TESS (CREMA-D lacks 'surprise', so upsample surprise)
    surprise_id = LABEL_TO_ID["surprise"]
    surprise_boost = [r for r in (rav_train + tess_train) if r.label_id == surprise_id]
    train = rav_train + rav_train + cre_train + tess_train + (surprise_boost * 2 if cre_train else [])
    val = rav_val + cre_val + tess_val
    test = rav_test + cre_test + tess_test
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def discover_face_records(data_dir: Path, seed: int = 42) -> Tuple[List[FaceRecord], List[FaceRecord], List[FaceRecord]]:
    rng = random.Random(seed)
    fer_root = data_dir / "raw_fer"
    if not fer_root.exists():
        return [], [], []

    train_recs: List[FaceRecord] = []
    val_pool: List[FaceRecord] = []

    for img_path in sorted(fer_root.rglob("*.jpg")) + sorted(fer_root.rglob("*.png")):
        emo = FER_EMOTION_MAP.get(img_path.parent.name.lower())
        if not emo:
            continue
        split_parent = img_path.parent.parent.name.lower()
        rec = FaceRecord(path=str(img_path), label_id=LABEL_TO_ID[emo], label=emo, split=split_parent)
        if "val" in split_parent or "test" in split_parent:
            val_pool.append(rec)
        else:
            train_recs.append(rec)

    # Split val_pool evenly (stratified) into Val and Test
    by_lbl: Dict[int, List[FaceRecord]] = {i: [] for i in range(len(EMOTION_LABELS))}
    for r in val_pool:
        by_lbl[r.label_id].append(r)
    val_recs, test_recs = [], []
    for _, items in by_lbl.items():
        rng.shuffle(items)
        mid = len(items) // 2
        val_recs.extend(items[:mid])
        test_recs.extend(items[mid:])

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    rng.shuffle(test_recs)
    return train_recs, val_recs, test_recs


def _generate_neutral_variants(n: int, seed: int) -> List[str]:
    rng = random.Random(seed)
    prefixes = ["", "Okay ", "Actually ", "By the way ", "Right now ", "Just to note "]
    suffixes = ["", " right now", " today", " please", " on the schedule", " in the system"]
    out: List[str] = []
    for i in range(n):
        base = NEUTRAL_CONVERSATIONAL_CORPUS[i % len(NEUTRAL_CONVERSATIONAL_CORPUS)]
        if i >= len(NEUTRAL_CONVERSATIONAL_CORPUS):
            p = rng.choice(prefixes)
            s = rng.choice(suffixes)
            base = f"{p}{base.lower()}{s}".strip()
        out.append(base)
    return out


def load_text_records(data_dir: Path, seed: int = 42) -> Tuple[List[TextRecord], List[TextRecord], List[TextRecord]]:
    rng = random.Random(seed)
    raw_text_dir = data_dir / "raw_text"

    def _read_split(filename: str, n_neutral: int, add_anchors: bool, split_seed: int) -> List[TextRecord]:
        items: List[TextRecord] = []
        fp = raw_text_dir / filename
        if fp.exists():
            for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ";" not in line:
                    continue
                txt, raw_lbl = line.rsplit(";", 1)
                mapped = TEXT_EMOTION_MAP.get(raw_lbl.strip().lower())
                if not mapped:
                    continue
                items.append(TextRecord(text=txt.strip(), label_id=LABEL_TO_ID[mapped], label=mapped))

        for nt in _generate_neutral_variants(n_neutral, split_seed):
            items.append(TextRecord(text=nt, label_id=LABEL_TO_ID["neutral"], label="neutral"))

        if add_anchors:
            for _ in range(18):
                for txt, lbl in EVERYDAY_ANCHORS:
                    items.append(TextRecord(text=txt, label_id=LABEL_TO_ID[lbl], label=lbl))

        rng.shuffle(items)
        return items

    return (
        _read_split("train.txt", n_neutral=2200, add_anchors=True, split_seed=seed),
        _read_split("val.txt", n_neutral=300, add_anchors=False, split_seed=seed + 1),
        _read_split("test.txt", n_neutral=300, add_anchors=False, split_seed=seed + 2),
    )


def _augment_waveform(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gain = float(rng.uniform(0.75, 1.25))
    out = wav * gain
    shift = int(rng.integers(-int(0.2 * SAMPLE_RATE), int(0.2 * SAMPLE_RATE) + 1))
    if shift != 0:
        out = np.roll(out, shift)
    if rng.random() < 0.5:
        noise_std = float(rng.uniform(0.001, 0.007))
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _spec_augment(spec: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    out = spec.clone()
    if rng.random() < 0.55:
        f = int(rng.integers(3, 10))
        f0 = int(rng.integers(0, out.shape[1] - f))
        out[:, f0 : f0 + f, :] = 0.0
    if rng.random() < 0.55:
        t = int(rng.integers(6, 20))
        t0 = int(rng.integers(0, out.shape[2] - t))
        out[:, :, t0 : t0 + t] = 0.0
    return out


class AudioEmotionDataset(Dataset):
    def __init__(self, records: List[AudioRecord], augment: bool = False, seed: int = 42) -> None:
        self.records = records
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.spec_cache: Dict[str, torch.Tensor] = {}
        self.prosody_cache: Dict[str, torch.Tensor] = {}
        self.wav_cache: Dict[str, np.ndarray] = {}
        for rec in records:
            if rec.path in self.wav_cache or rec.path in self.spec_cache:
                continue
            wav = load_wav_file(rec.path)
            if not augment:
                self.spec_cache[rec.path] = extract_log_mel_features(wav)
                self.prosody_cache[rec.path] = extract_prosody_vector(wav)
            else:
                self.wav_cache[rec.path] = wav

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        if not self.augment:
            spec = self.spec_cache[rec.path]
            prosody = self.prosody_cache[rec.path]
        else:
            wav = _augment_waveform(self.wav_cache[rec.path], self.rng)
            spec = _spec_augment(extract_log_mel_features(wav), self.rng)
            prosody = extract_prosody_vector(wav)
        return spec, prosody, torch.tensor(rec.label_id, dtype=torch.long)


class TextEmotionDataset(Dataset):
    def __init__(self, records: List[TextRecord], tokenizer: SimpleTokenizer) -> None:
        self.records = records
        self.ids, self.masks = tokenizer.encode_batch([r.text for r in records])
        self.labels = torch.tensor([r.label_id for r in records], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.ids[idx], self.masks[idx], self.labels[idx]


class FaceEmotionDataset(Dataset):
    def __init__(self, records: List[FaceRecord], augment: bool = False, seed: int = 42) -> None:
        self.records = records
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        bgr = cv2.imread(rec.path)
        if bgr is None:
            rgb = np.zeros((FACE_IMG_SIZE, FACE_IMG_SIZE, 3), dtype=np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.augment:
            if self.rng.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            alpha = float(self.rng.uniform(0.85, 1.15))
            beta = float(self.rng.uniform(-12.0, 12.0))
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        tensor = preprocess_face_rgb(rgb, size=FACE_IMG_SIZE)
        return tensor, torch.tensor(rec.label_id, dtype=torch.long)


class TriModalEmotionDataset(Dataset):
    """
    Pairs real Speech Audio + congruent Emotional Text + congruent FER Facial Expression,
    with stochastic modality dropout so SynAuraFusionNet supports any 1, 2, or 3 modalities.
    """

    def __init__(
        self,
        audio_records: List[AudioRecord],
        text_records: List[TextRecord],
        face_records: List[FaceRecord],
        tokenizer: SimpleTokenizer,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.audio_records = audio_records
        self.tokenizer = tokenizer
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.texts_by_label: Dict[int, List[str]] = {i: [] for i in range(len(EMOTION_LABELS))}
        for tr in text_records:
            self.texts_by_label[tr.label_id].append(tr.text)

        self.faces_by_label: Dict[int, List[str]] = {i: [] for i in range(len(EMOTION_LABELS))}
        for fr in face_records:
            self.faces_by_label[fr.label_id].append(fr.path)

        self.spec_cache: Dict[str, torch.Tensor] = {}
        self.prosody_cache: Dict[str, torch.Tensor] = {}
        self.wav_cache: Dict[str, np.ndarray] = {}
        for rec in audio_records:
            if rec.path in self.wav_cache or rec.path in self.spec_cache:
                continue
            wav = load_wav_file(rec.path)
            if not augment:
                self.spec_cache[rec.path] = extract_log_mel_features(wav)
                self.prosody_cache[rec.path] = extract_prosody_vector(wav)
            else:
                self.wav_cache[rec.path] = wav

    def __len__(self) -> int:
        return len(self.audio_records)

    def __getitem__(self, idx: int):
        rec = self.audio_records[idx]
        if not self.augment:
            spec = self.spec_cache[rec.path]
            prosody = self.prosody_cache[rec.path]
        else:
            wav = _augment_waveform(self.wav_cache[rec.path], self.rng)
            spec = _spec_augment(extract_log_mel_features(wav), self.rng)
            prosody = extract_prosody_vector(wav)

        t_pool = self.texts_by_label.get(rec.label_id, [])
        if t_pool and (not self.augment or self.rng.random() < 0.82):
            t_idx = idx % len(t_pool) if not self.augment else int(self.rng.integers(0, len(t_pool)))
            txt = t_pool[t_idx]
        else:
            txt = rec.transcript
        token_ids, text_mask, _ = self.tokenizer.encode(txt)

        f_pool = self.faces_by_label.get(rec.label_id, [])
        if f_pool:
            f_idx = idx % len(f_pool) if not self.augment else int(self.rng.integers(0, len(f_pool)))
            bgr = cv2.imread(f_pool[f_idx])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((FACE_IMG_SIZE, FACE_IMG_SIZE, 3), dtype=np.uint8)
            if self.augment and self.rng.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            face_img = preprocess_face_rgb(rgb, size=FACE_IMG_SIZE)
            has_face = 1.0
        else:
            face_img = torch.zeros((3, FACE_IMG_SIZE, FACE_IMG_SIZE), dtype=torch.float32)
            has_face = 0.0

        has_audio = 1.0
        has_text = 1.0
        is_conflict = 0.0
        if self.augment:
            r = float(self.rng.random())
            if r < 0.12:
                has_text = 0.0
            elif r < 0.24:
                has_audio = 0.0
            elif r < 0.36:
                has_face = 0.0
            elif r < 0.44:
                has_text = 0.0
                has_face = 0.0
            elif r < 0.60 and has_face > 0.5:
                # Native Cognitive Conflict Triplets (16%): conflicting sarcastic/masked text
                # paired with truthful nonverbal audio + face expression -> trains dual conflict head.
                other_labels = [lid for lid in range(len(EMOTION_LABELS)) if lid != rec.label_id]
                wrong_lid = int(self.rng.choice(other_labels))
                wrong_pool = self.texts_by_label.get(wrong_lid, [])
                if wrong_pool:
                    conflict_txt = wrong_pool[int(self.rng.integers(0, len(wrong_pool)))]
                    token_ids, text_mask, _ = self.tokenizer.encode(conflict_txt)
                    is_conflict = 1.0

        return (
            spec,
            prosody,
            token_ids,
            text_mask,
            face_img,
            torch.tensor(has_audio, dtype=torch.float32),
            torch.tensor(has_text, dtype=torch.float32),
            torch.tensor(has_face, dtype=torch.float32),
            torch.tensor(rec.label_id, dtype=torch.long),
            torch.tensor(is_conflict, dtype=torch.float32),
        )
