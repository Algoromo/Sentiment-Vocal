"""Configuration centrale du pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    asr_model_id: str = os.getenv(
        "ASR_MODEL", "jonatasgrosman/wav2vec2-large-xlsr-53-french"
    )
    sentiment_model_id: str = os.getenv(
        "SENTIMENT_MODEL",
        "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    )
    target_sample_rate: int = 16_000
    max_duration_seconds: int = 300  # 5 minutes
    accepted_extensions: tuple[str, ...] = (".wav", ".mp3")
    silence_rms_threshold: float = 1e-4
    device: str = os.getenv("DEVICE", "auto")  # "auto" | "cpu" | "cuda"


settings = Settings()
