"""Tests unitaires du prétraitement audio (sans télécharger de modèles)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.config import settings
from src.exceptions import (
    EmptyAudioError,
    SilentAudioError,
    UnsupportedFormatError,
)
from src.preprocessing import load_audio


def _write_wav(path: Path, signal: np.ndarray, sr: int = 16_000) -> None:
    sf.write(str(path), signal, sr)


def test_load_audio_resamples_and_normalizes(tmp_path: Path) -> None:
    sr_src = 44_100
    t = np.linspace(0, 1.0, sr_src, endpoint=False)
    signal = 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    p = tmp_path / "sine.wav"
    _write_wav(p, signal, sr_src)

    waveform = load_audio(p)

    assert waveform.dtype == np.float32
    assert waveform.ndim == 1
    expected_len = settings.target_sample_rate
    # Tolérance de ± 100 échantillons due au ré-échantillonnage.
    assert abs(waveform.size - expected_len) < 100
    assert np.max(np.abs(waveform)) == pytest.approx(1.0, rel=1e-3)


def test_load_audio_rejects_unsupported_format(tmp_path: Path) -> None:
    p = tmp_path / "audio.flac"
    p.write_bytes(b"not really flac")
    with pytest.raises(UnsupportedFormatError):
        load_audio(p)


def test_load_audio_rejects_empty_file(tmp_path: Path) -> None:
    p = tmp_path / "empty.wav"
    p.write_bytes(b"")
    with pytest.raises(EmptyAudioError):
        load_audio(p)


def test_load_audio_rejects_silent_signal(tmp_path: Path) -> None:
    p = tmp_path / "silence.wav"
    _write_wav(p, np.zeros(16_000, dtype=np.float32))
    with pytest.raises(SilentAudioError):
        load_audio(p)
