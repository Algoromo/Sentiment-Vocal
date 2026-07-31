"""Génère 3 fichiers audio de démonstration (un par classe de sentiment) via gTTS.

Nécessite une connexion internet (API Google Translate TTS).
Usage :
    python scripts/generate_samples.py
Sortie :
    tests/audio_samples/positif.mp3
    tests/audio_samples/negatif.mp3
    tests/audio_samples/neutre.mp3
"""
from __future__ import annotations

from pathlib import Path

from gtts import gTTS

SAMPLES = {
    "positif": (
        "Bonjour, je tenais vraiment à vous remercier pour votre service, "
        "j'ai reçu ma commande rapidement et je suis très satisfait de la qualité, "
        "c'est parfait, je recommande vivement."
    ),
    "negatif": (
        "Je suis extrêmement mécontent de votre service. "
        "Mon colis n'est jamais arrivé, personne ne répond au téléphone, "
        "c'est une véritable catastrophe et je demande un remboursement immédiat."
    ),
    "neutre": (
        "Bonjour, je vous appelle simplement pour savoir si vous êtes ouverts demain "
        "et pour connaître vos horaires. Merci de me communiquer cette information."
    ),
}


def main(out_dir: str = "tests/audio_samples") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in SAMPLES.items():
        path = out / f"{name}.mp3"
        print(f"[gTTS] génération {path}")
        gTTS(text=text, lang="fr").save(str(path))
    print(f"OK : {len(SAMPLES)} fichiers générés dans {out}/")


if __name__ == "__main__":
    main()
