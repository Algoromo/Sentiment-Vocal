"""Exemple d'appel de l'API /predict en Python.

Usage :
    python scripts/example_client.py tests/audio_samples/positif.mp3
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

API_URL = "http://localhost:8000/predict"


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage : python scripts/example_client.py <audio.wav|.mp3>")
        return 1

    audio_path = Path(sys.argv[1])
    if not audio_path.is_file():
        print(f"Fichier introuvable : {audio_path}")
        return 1

    with audio_path.open("rb") as f:
        response = requests.post(
            API_URL,
            files={"file": (audio_path.name, f, "audio/mpeg")},
            timeout=600,
        )

    if not response.ok:
        print(f"HTTP {response.status_code} : {response.text}")
        return 1
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
