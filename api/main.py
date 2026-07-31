"""API FastAPI exposant le pipeline de détection de sentiment."""
from __future__ import annotations

import logging
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from src.config import settings
from src.exceptions import (
    AudioTooLongError,
    EmptyAudioError,
    PipelineError,
    SilentAudioError,
    UnsupportedFormatError,
)
from src.pipeline import SentimentPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_pipeline() -> SentimentPipeline:
    return SentimentPipeline()


app = FastAPI(
    title="Sentiment Vocal API",
    version="1.0.0",
    description=(
        "Pipeline audio → texte (Wav2Vec 2.0) → sentiment (BERT). "
        "Envoyer un fichier .wav ou .mp3 sur POST /predict."
    ),
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "asr_model": settings.asr_model_id,
        "sentiment_model": settings.sentiment_model_id,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in settings.accepted_extensions:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Format {suffix!r} non supporté. "
                f"Formats acceptés : {list(settings.accepted_extensions)}"
            ),
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Fichier vide.")
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = get_pipeline().run(tmp_path)
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except (EmptyAudioError, SilentAudioError, AudioTooLongError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PipelineError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Erreur inattendue pendant /predict")
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return JSONResponse(result.to_dict())
