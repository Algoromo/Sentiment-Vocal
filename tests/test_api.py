"""Test de l'API sans charger les vrais modèles (pipeline mocké)."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from api import main as api_main
from src.pipeline import PipelineResult


class _FakePipeline:
    def run(self, path):  # noqa: D401
        return PipelineResult(
            transcription="ceci est un test",
            sentiment="positif",
            confidence=0.87,
            scores={"positif": 0.87, "neutre": 0.10, "négatif": 0.03},
        )


@pytest.fixture()
def client(monkeypatch):
    api_main.get_pipeline.cache_clear()
    monkeypatch.setattr(api_main, "get_pipeline", lambda: _FakePipeline())
    return TestClient(api_main.app)


def _wav_bytes() -> bytes:
    signal = 0.2 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16_000))
    buf = io.BytesIO()
    sf.write(buf, signal.astype(np.float32), 16_000, format="WAV")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_expected_schema(client, tmp_path: Path):
    r = client.post(
        "/predict",
        files={"file": ("hello.wav", _wav_bytes(), "audio/wav")},
    )
    assert r.status_code == 200
    data = r.json()
    assert set(data) == {"transcription", "sentiment", "confidence", "scores"}
    assert data["sentiment"] == "positif"


def test_predict_rejects_bad_extension(client):
    r = client.post(
        "/predict",
        files={"file": ("hello.flac", b"xxx", "audio/flac")},
    )
    assert r.status_code == 415


def test_predict_rejects_empty_body(client):
    r = client.post(
        "/predict",
        files={"file": ("hello.wav", b"", "audio/wav")},
    )
    assert r.status_code == 400
