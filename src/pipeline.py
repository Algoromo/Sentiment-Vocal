"""Pipeline complet audio → texte → sentiment."""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass

from .asr import ASRModel
from .preprocessing import load_audio
from .sentiment import SentimentModel

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    transcription: str
    sentiment: str
    confidence: float
    scores: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


class SentimentPipeline:
    """Assemble prétraitement, ASR et sentiment en un seul appel."""

    def __init__(
        self,
        asr: ASRModel | None = None,
        sentiment: SentimentModel | None = None,
    ):
        self.asr = asr or ASRModel()
        self.sentiment = sentiment or SentimentModel()

    def run(self, audio_path: str | os.PathLike) -> PipelineResult:
        logger.info("Traitement %s", audio_path)
        waveform = load_audio(audio_path)
        transcription = self.asr.transcribe(waveform)
        sentiment = self.sentiment.predict(transcription)
        return PipelineResult(
            transcription=transcription,
            sentiment=sentiment.label,
            confidence=sentiment.score,
            scores=sentiment.scores,
        )
