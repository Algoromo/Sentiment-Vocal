"""Interface Gradio du pipeline audio → sentiment."""
from __future__ import annotations

import logging
from functools import lru_cache

import gradio as gr

from src.exceptions import PipelineError
from src.pipeline import SentimentPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


EMOJI = {"positif": "😊", "négatif": "😞", "neutre": "😐"}


@lru_cache(maxsize=1)
def get_pipeline() -> SentimentPipeline:
    return SentimentPipeline()


def analyze(audio_path: str | None):
    if not audio_path:
        return "", "Aucun audio fourni.", {}

    try:
        result = get_pipeline().run(audio_path)
    except PipelineError as exc:
        return "", f"Erreur : {exc}", {}
    except Exception as exc:  # noqa: BLE001
        logger.exception("Erreur inattendue")
        return "", f"Erreur interne : {exc}", {}

    emoji = EMOJI.get(result.sentiment, "")
    label = f"{emoji} {result.sentiment.capitalize()} ({result.confidence:.1%})"
    return result.transcription, label, result.scores


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Sentiment Vocal") as demo:
        gr.Markdown(
            "# Détection de sentiment dans des appels vocaux\n"
            "Charge un fichier `.wav` / `.mp3` ou enregistre ta voix. "
            "Le pipeline transcrit avec **Wav2Vec 2.0** puis classifie "
            "le sentiment avec un modèle **BERT** multilingue."
        )
        with gr.Row():
            audio_in = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Audio d'entrée (16 kHz recommandé)",
            )
        with gr.Row():
            btn = gr.Button("Analyser", variant="primary")
        with gr.Row():
            transcription_out = gr.Textbox(label="Transcription", lines=3)
        with gr.Row():
            sentiment_out = gr.Label(label="Sentiment détecté")
            scores_out = gr.Label(label="Distribution des probabilités")

        btn.click(
            analyze,
            inputs=audio_in,
            outputs=[transcription_out, sentiment_out, scores_out],
        )
    return demo


def main() -> None:
    build_ui().launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
