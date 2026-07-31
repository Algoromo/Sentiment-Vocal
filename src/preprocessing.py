"""Chargement et prétraitement audio : mono, 16 kHz, normalisation."""
from __future__ import annotations

import os
from pathlib import Path

import librosa
import numpy as np

from .config import settings
from .exceptions import (
    AudioTooLongError,
    EmptyAudioError,
    SilentAudioError,
    UnsupportedFormatError,
)


def _validate_path(path: str | os.PathLike) -> Path:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {p}")
    if p.suffix.lower() not in settings.accepted_extensions:
        raise UnsupportedFormatError(
            f"Extension {p.suffix!r} non supportée. "
            f"Attendu : {settings.accepted_extensions}"
        )
    if p.stat().st_size == 0:
        raise EmptyAudioError(f"Fichier vide : {p}")
    return p


def load_audio(path: str | os.PathLike) -> np.ndarray:
    """Charge un audio, convertit en mono 16 kHz et normalise l'amplitude.

    Retourne un np.ndarray float32 dans [-1, 1].
    """
    p = _validate_path(path)

    waveform, _ = librosa.load(
        str(p), sr=settings.target_sample_rate, mono=True
    )
    waveform = waveform.astype(np.float32, copy=False)

    if waveform.size == 0:
        raise EmptyAudioError(f"Signal vide après décodage : {p}")

    duration = waveform.size / settings.target_sample_rate
    if duration > settings.max_duration_seconds:
        raise AudioTooLongError(
            f"Durée {duration:.1f}s > max {settings.max_duration_seconds}s"
        )

    rms = float(np.sqrt(np.mean(waveform**2)))
    if rms < settings.silence_rms_threshold:
        raise SilentAudioError(
            f"Audio silencieux (RMS={rms:.2e} < {settings.silence_rms_threshold:.0e})"
        )

    peak = float(np.max(np.abs(waveform)))
    if peak > 0:
        waveform = waveform / peak
    return waveform
