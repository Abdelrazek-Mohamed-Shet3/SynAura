"""Lightweight deterministic word tokenizer for TextBranchNet and XAI word alignment."""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
MAX_SEQ_LEN = 40
TOKEN_PATTERN = re.compile(r"[a-zA-Z']+|[0-9]+")
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

# Offline Egyptian & Modern Standard Arabic affect bridge so typed Arabic or mixed transcripts
# map deterministically into TextBranchNet's semantic vocabulary.
_ARABIC_AFFECT_LEXICON: Dict[str, str] = {
    # Happy / Excited
    "مبسوط": "happy thrilled", "مبسوطه": "happy thrilled", "فرحان": "happy excited", "فرحانه": "happy excited",
    "سعيد": "happy joyful", "سعيده": "happy joyful", "فرح": "joy happy", "بفرح": "happy",
    "تمام": "fine good", "كويس": "good fine", "كويسه": "good fine", "حلو": "great awesome",
    "حلوه": "great awesome", "عظيم": "wonderful awesome", "تحفه": "amazing wonderful",
    "جميل": "wonderful great", "جميله": "wonderful great", "ممتاز": "excellent thrilled",
    "رائع": "wonderful excited", "بحب": "love happy", "بحبك": "love happy", "متحمس": "excited thrilled",
    "متحمسه": "excited thrilled", "نجحت": "excited thrilled happy", "الحمد": "grateful happy",
    "خير": "good fine", "هايل": "awesome great", "مرتاح": "calm good",
    # Angry / Frustrated
    "متعصب": "angry furious", "متعصبه": "angry furious", "عصبي": "angry frustrated",
    "زعلان": "upset sad", "زعلانه": "upset sad", "غضبان": "angry furious", "غضب": "angry fury",
    "مخنوق": "frustrated angry sad", "مخنوقه": "frustrated angry sad", "متضايق": "annoyed frustrated",
    "متضايقه": "annoyed frustrated", "قرفان": "disgusted angry frustrated", "قرفانه": "disgusted angry",
    "بكره": "hate angry", "اكره": "hate angry", "زهقت": "frustrated annoyed", "كفايه": "stop frustrating",
    "غبي": "stupid annoying", "فاشل": "terrible annoying", "مزعج": "annoying frustrating",
    "مستفز": "infuriating angry", "مش طايق": "hate furious", "نرفزني": "annoying angry",
    "ليه": "why", "حرام": "unacceptable angry", "بهدله": "terrible unacceptable",
    # Sad / Hurt
    "حزين": "sad heartbroken", "حزينه": "sad heartbroken", "زعل": "sadness sad",
    "تعبان": "exhausted sad", "تعبانه": "exhausted sad", "مرهق": "exhausted tired",
    "وحيد": "lonely sad", "وحيده": "lonely sad", "مكسور": "heartbroken sad",
    "بعيط": "crying sad", "دموع": "crying sad", "ضيق": "sad down",
    "مكتئب": "depressed sad", "مكتئبه": "depressed sad", "وحش": "bad sad",
    "وحشه": "bad sad", "ضايع": "lost sad", "محتاج": "lonely down",
    "وجع": "pain hurt sad", "بيوجع": "hurts sad", "فقدت": "lost heartbroken sad",
    "وحشني": "miss hurt sad", "اسف": "sorry sad", "آسف": "sorry sad",
    # Fear / Anxiety
    "خايف": "scared afraid", "خايفه": "scared afraid", "خوف": "fear scared",
    "مرعوب": "terrified scared", "مرعوبه": "terrified scared", "قلقان": "anxious worried",
    "قلقانه": "anxious worried", "متوتر": "anxious nervous", "متوتره": "anxious nervous",
    "رعب": "terror terrified", "خطر": "danger afraid", "مخيف": "scary terrified",
    "هتحصل": "happen worried", "خايفين": "scared afraid", "مرتبك": "nervous anxious",
    "هرب": "fear scared", "انقذ": "help scared", "مصيبه": "disaster terrified",
    # Surprise / Shock
    "مفاجاه": "surprise unexpected", "مفاجأة": "surprise unexpected", "مصدوم": "shocked surprised",
    "مصدومه": "shocked surprised", "بجد": "really serious surprised", "معقول": "serious really wow",
    "يا نهار": "wow shocked", "ايه ده": "what unexpected wow", "ازاي": "how unexpected",
    "واو": "wow amazing", "مش مصدق": "unbelievable shocked surprised", "مندهش": "amazed surprised",
    # Neutral / Everyday / Connectors
    "انا": "i am", "أنا": "i am", "جدا": "very really", "جداً": "very really",
    "اوي": "really very", "أوي": "really very", "كتير": "very", "النهارده": "today",
    "اليوم": "today", "بكره": "tomorrow", "غدا": "tomorrow", "دلوقتي": "now",
    "عادي": "ordinary neutral standard", "ماشي": "okay standard", "يعني": "standard",
    "مش": "not", "لا": "no not", "اه": "yes", "ايوه": "yes", "ازيك": "hello how are you",
    "السلام": "hello morning", "صباح": "morning", "مساء": "evening", "شكرا": "thank you",
    "الشغل": "work meeting", "اجتماع": "meeting schedule", "الجدول": "schedule",
    "المشروع": "project", "السيستم": "system", "ممكن": "could please", "من فضلك": "please",
}


def bridge_arabic_text(text: str) -> str:
    """If text contains Arabic script, map known affect words into English tokens cleanly."""
    if not text or not ARABIC_CHAR_RE.search(text):
        return text
    cleaned = re.sub(r"[\u064B-\u065F\u0670]", "", text.strip())  # strip tashkeel
    cleaned = cleaned.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه")
    words = re.findall(r"[\u0600-\u06FF]+|[a-zA-Z']+|[0-9]+", cleaned)
    mapped: List[str] = []
    for w in words:
        if ARABIC_CHAR_RE.search(w):
            hit = _ARABIC_AFFECT_LEXICON.get(w) or _ARABIC_AFFECT_LEXICON.get(w.removeprefix("و").removeprefix("ال"))
            if hit:
                mapped.extend(hit.split())
        else:
            mapped.append(w)
    return " ".join(mapped) if mapped else text


def tokenize_text(text: str) -> List[str]:
    if not text:
        return []
    bridged = bridge_arabic_text(text)
    return TOKEN_PATTERN.findall(bridged.lower())


class SimpleTokenizer:
    def __init__(self, vocab: Dict[str, int] | None = None, max_len: int = MAX_SEQ_LEN) -> None:
        self.max_len = max_len
        self.vocab: Dict[str, int] = vocab or {PAD_TOKEN: 0, UNK_TOKEN: 1}

    @classmethod
    def fit(cls, texts: List[str], max_vocab: int = 12000, min_freq: int = 2, max_len: int = MAX_SEQ_LEN) -> "SimpleTokenizer":
        counter: Counter[str] = Counter()
        for t in texts:
            counter.update(tokenize_text(t))
        vocab: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for word, freq in counter.most_common(max_vocab - 2):
            if freq >= min_freq:
                vocab[word] = len(vocab)
        return cls(vocab=vocab, max_len=max_len)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        """Return (token_ids [max_len], valid_mask [max_len], raw_tokens[:max_len])."""
        tokens = tokenize_text(text)[: self.max_len]
        ids = [self.vocab.get(tok, 1) for tok in tokens]
        mask = [1.0] * len(ids)
        pad_len = self.max_len - len(ids)
        if pad_len > 0:
            ids.extend([0] * pad_len)
            mask.extend([0.0] * pad_len)
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.float32),
            tokens,
        )

    def encode_batch(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        ids_list, mask_list = [], []
        for t in texts:
            ids, mask, _ = self.encode(t)
            ids_list.append(ids)
            mask_list.append(mask)
        return torch.stack(ids_list), torch.stack(mask_list)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"max_len": self.max_len, "vocab": self.vocab}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "SimpleTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=payload["vocab"], max_len=int(payload["max_len"]))
