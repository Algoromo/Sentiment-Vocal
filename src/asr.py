"""Transcription vocale via Wav2Vec 2.0."""
from __future__ import annotations

import logging

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from .config import settings

logger = logging.getLogger(__name__)


def _resolve_device(pref: str) -> torch.device:
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


class ASRModel:
    """Wrapper autour de Wav2Vec 2.0 pour la transcription française."""

    def __init__(self, model_id: str | None = None, device: str | None = None):
        self.model_id = model_id or settings.asr_model_id
        self.device = _resolve_device(device or settings.device)
        logger.info("Chargement ASR %s sur %s", self.model_id, self.device)
        self.processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.model_id).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def transcribe(self, waveform: np.ndarray) -> str:
        inputs = self.processor(
            waveform,
            sampling_rate=settings.target_sample_rate,
            return_tensors="pt",
            padding=True,
        )
        input_values = inputs.input_values.to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        logits = self.model(
            input_values, attention_mask=attention_mask
        ).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = self.processor.batch_decode(predicted_ids)[0]
        return transcription.strip().lower()
