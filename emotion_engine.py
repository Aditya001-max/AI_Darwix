"""
Emotion Detection Engine
Uses a two-layer approach:
  1. HuggingFace transformer model for 7 granular emotions (primary)
  2. VADER sentiment as fallback and intensity calibration
"""

import re
from typing import Dict, Any

# ── Intensity markers used for scaling ──────────────────────────────────────
INTENSITY_AMPLIFIERS = [
    r"\b(very|extremely|incredibly|absolutely|utterly|totally|completely|so|really|deeply)\b",
    r"!{2,}",           # multiple exclamation marks
    r"[A-Z]{3,}",       # SHOUTING
    r"\b(best|worst|ever|never|always|forever|amazing|terrible|horrible|wonderful)\b",
]

INTENSITY_DIMINISHERS = [
    r"\b(slightly|somewhat|a bit|a little|kind of|sort of|maybe|perhaps)\b",
]

# ── Emotion → voice parameter mapping ───────────────────────────────────────
EMOTION_VOICE_MAP = {
    "joy": {
        "description": "Warm, bright, upbeat",
        "base_rate": 1.15,
        "base_pitch": 1.10,
        "base_volume": 1.05,
        "color": "#FFD700",
        "emoji": "😊",
    },
    "surprise": {
        "description": "Alert, wide-eyed, slightly faster",
        "base_rate": 1.10,
        "base_pitch": 1.15,
        "base_volume": 1.08,
        "color": "#FF8C00",
        "emoji": "😲",
    },
    "anger": {
        "description": "Forceful, clipped, lower pitch",
        "base_rate": 1.20,
        "base_pitch": 0.90,
        "base_volume": 1.15,
        "color": "#DC143C",
        "emoji": "😠",
    },
    "fear": {
        "description": "Tense, slightly rushed, quiet",
        "base_rate": 1.15,
        "base_pitch": 1.08,
        "base_volume": 0.88,
        "color": "#8B008B",
        "emoji": "😨",
    },
    "sadness": {
        "description": "Slow, gentle, lower tone",
        "base_rate": 0.82,
        "base_pitch": 0.88,
        "base_volume": 0.88,
        "color": "#4169E1",
        "emoji": "😢",
    },
    "disgust": {
        "description": "Curt, slow, flat",
        "base_rate": 0.90,
        "base_pitch": 0.85,
        "base_volume": 0.95,
        "color": "#556B2F",
        "emoji": "🤢",
    },
    "neutral": {
        "description": "Clear, balanced, measured",
        "base_rate": 1.00,
        "base_pitch": 1.00,
        "base_volume": 1.00,
        "color": "#708090",
        "emoji": "😐",
    },
}

# Aliases to unify labels from different models
LABEL_ALIASES = {
    "positive": "joy",
    "negative": "sadness",
    "LABEL_0": "sadness",
    "LABEL_1": "joy",
    "LABEL_2": "neutral",
    "admiration": "joy",
    "amusement": "joy",
    "approval": "joy",
    "caring": "joy",
    "curiosity": "surprise",
    "desire": "joy",
    "disappointment": "sadness",
    "disapproval": "disgust",
    "embarrassment": "fear",
    "excitement": "joy",
    "gratitude": "joy",
    "grief": "sadness",
    "nervousness": "fear",
    "optimism": "joy",
    "pride": "joy",
    "realization": "surprise",
    "relief": "joy",
    "remorse": "sadness",
    "annoyance": "anger",
    "confusion": "surprise",
}


class EmotionDetector:
    def __init__(self):
        self._pipeline = None
        self._load_model()

    def _load_model(self):
        """Try to load HuggingFace model; fall back to VADER-only mode."""
        try:
            from transformers import pipeline
            print("📦 Loading emotion model (j-hartmann/emotion-english-distilroberta-base)...")
            self._pipeline = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                top_k=None,
                truncation=True,
                max_length=512,
            )
            print("✅ Transformer model loaded.")
        except Exception as e:
            print(f"⚠️  Could not load transformer model: {e}")
            print("   Falling back to VADER sentiment analysis.")
            self._pipeline = None

    def detect(self, text: str) -> Dict[str, Any]:
        """
        Returns:
            primary_emotion: str  (one of EMOTION_VOICE_MAP keys)
            scores: dict          {emotion: float 0-1}
            intensity: float      0.0 – 1.0 (degree of emotion)
        """
        intensity = self._compute_intensity(text)

        if self._pipeline:
            scores = self._run_transformer(text)
        else:
            scores = self._run_vader(text)

        primary = max(scores, key=scores.get)

        return {
            "primary_emotion": primary,
            "scores": scores,
            "intensity": round(intensity, 3),
            "voice_info": EMOTION_VOICE_MAP[primary],
        }

    def _run_transformer(self, text: str) -> Dict[str, float]:
        raw = self._pipeline(text)[0]
        scores: Dict[str, float] = {}
        for item in raw:
            label = item["label"].lower()
            label = LABEL_ALIASES.get(label, label)
            if label in EMOTION_VOICE_MAP:
                scores[label] = scores.get(label, 0.0) + item["score"]
        # Normalise
        total = sum(scores.values()) or 1.0
        return {k: round(v / total, 4) for k, v in scores.items()}

    def _run_vader(self, text: str) -> Dict[str, float]:
        """Simple VADER-based fallback → maps to joy/sadness/anger/neutral."""
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            sia = SentimentIntensityAnalyzer()
            vs = sia.polarity_scores(text)
        except ImportError:
            # Absolute fallback: TextBlob
            try:
                from textblob import TextBlob
                polarity = TextBlob(text).sentiment.polarity
                vs = {"compound": polarity, "pos": max(0, polarity), "neg": max(0, -polarity), "neu": 0}
            except ImportError:
                return {"neutral": 1.0}

        compound = vs["compound"]
        if compound >= 0.5:
            return {"joy": 0.8, "neutral": 0.2}
        elif compound >= 0.1:
            return {"joy": 0.5, "neutral": 0.5}
        elif compound <= -0.5:
            # Strong negative — check for anger markers
            anger_words = r"\b(angry|furious|hate|rage|infuriating|stupid|awful|terrible)\b"
            if re.search(anger_words, text, re.I):
                return {"anger": 0.7, "sadness": 0.2, "neutral": 0.1}
            return {"sadness": 0.7, "anger": 0.2, "neutral": 0.1}
        elif compound <= -0.1:
            return {"sadness": 0.5, "neutral": 0.5}
        else:
            return {"neutral": 1.0}

    def _compute_intensity(self, text: str) -> float:
        """
        Score 0.0–1.0 based on linguistic intensity markers.
        0.5 = baseline (no special markers).
        """
        score = 0.5

        for pattern in INTENSITY_AMPLIFIERS:
            matches = len(re.findall(pattern, text, re.I))
            score += matches * 0.08

        for pattern in INTENSITY_DIMINISHERS:
            matches = len(re.findall(pattern, text, re.I))
            score -= matches * 0.06

        # Punctuation energy
        score += text.count("!") * 0.05
        score += text.count("?") * 0.02

        return max(0.0, min(1.0, score))


def get_emotion_voice_map():
    return EMOTION_VOICE_MAP
