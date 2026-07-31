"""Évaluation quantitative du pipeline sur un mini-corpus annoté.

Fournir un CSV `annotations.csv` avec les colonnes :
    audio_path,reference_text,sentiment_label
Usage :
    python scripts/evaluate.py annotations.csv
Métriques :
    - WER (Word Error Rate) sur la transcription
    - Accuracy et F1 macro sur le sentiment
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from jiwer import wer
from sklearn.metrics import accuracy_score, f1_score

from src.pipeline import SentimentPipeline


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage : python scripts/evaluate.py <annotations.csv>")
        return 1

    csv_path = Path(sys.argv[1])
    if not csv_path.is_file():
        print(f"Fichier introuvable : {csv_path}")
        return 1

    pipeline = SentimentPipeline()

    refs_text: list[str] = []
    hyps_text: list[str] = []
    refs_label: list[str] = []
    hyps_label: list[str] = []

    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            result = pipeline.run(row["audio_path"])
            refs_text.append(row["reference_text"].lower())
            hyps_text.append(result.transcription)
            refs_label.append(row["sentiment_label"].lower())
            hyps_label.append(result.sentiment)

    print(f"WER : {wer(refs_text, hyps_text):.3f}")
    print(f"Accuracy sentiment : {accuracy_score(refs_label, hyps_label):.3f}")
    print(
        f"F1 macro sentiment : "
        f"{f1_score(refs_label, hyps_label, average='macro'):.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
