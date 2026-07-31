"""Analyse de sentiment via un modèle de type BERT (3 classes)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import settings

logger = logging.getLogger(__name__)


LABEL_MAP = {
    "positive": "positif",
    "negative": "négatif",
    "neutral": "neutre",
    "pos": "positif",
    "neg": "négatif",
    "neu": "neutre",
    "label_0": "négatif",
    "label_1": "neutre",
    "label_2": "positif",
}


def _normalize_label(raw: str) -> str:
    key = raw.strip().lower()
    return LABEL_MAP.get(key, key)


def _resolve_device(pref: str) -> torch.device:
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class SentimentResult:
    label: str
    score: float
    scores: dict[str, float]


class SentimentModel:
    """Wrapper autour d'un classifieur BERT/DistilBERT multilingue."""

    def __init__(self, model_id: str | None = None, device: str | None = None):
        self.model_id = model_id or settings.sentiment_model_id
        self.device = _resolve_device(device or settings.device)
        logger.info("Chargement sentiment %s sur %s", self.model_id, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id
        ).to(self.device)
        self.model.eval()

        id2label = self.model.config.id2label
        self.labels = [_normalize_label(id2label[i]) for i in range(len(id2label))]

    @torch.inference_mode()
    def predict(self, text: str) -> SentimentResult:
        if not text or not text.strip():
            return SentimentResult(
                label="neutre", score=0.0, scores={l: 0.0 for l in self.labels}
            )

        tokens = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)
        logits = self.model(**tokens).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().tolist()

        scores = {label: float(p) for label, p in zip(self.labels, probs)}
        best_label = max(scores, key=scores.get)
        return SentimentResult(
            label=best_label, score=scores[best_label], scores=scores
        )
