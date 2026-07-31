# Détection Automatique de Sentiment dans des Appels Vocaux

Pipeline **audio → transcription → sentiment** construit avec :

- **Wav2Vec 2.0** ([`jonatasgrosman/wav2vec2-large-xlsr-53-french`](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-french))
  pour la transcription française (ASR) ;
- **XLM-RoBERTa multilingue** ([`cardiffnlp/twitter-xlm-roberta-base-sentiment`](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment))
  pour la classification en 3 classes : *positif*, *négatif*, *neutre*.

Projet réalisé pour l'examen **Deep Learning 2 — DIT 2026**.

---

## 1. Architecture

```
┌────────┐   ┌────────────────────┐   ┌─────────────┐   ┌────────────┐
│ Audio  │──▶│ Prétraitement      │──▶│ ASR         │──▶│ Sentiment  │──▶ {positif|négatif|neutre}
│ .wav   │   │ mono, 16 kHz, norm.│   │ Wav2Vec 2.0 │   │ BERT       │      + score de confiance
│ .mp3   │   └────────────────────┘   └─────────────┘   └────────────┘
└────────┘
```

Arborescence :

```
.
├── src/            # pipeline modulaire (preprocessing, asr, sentiment, pipeline)
├── api/            # FastAPI (POST /predict)
├── app/            # interface Gradio
├── scripts/        # génération d'audios de démo, client API, évaluation WER/F1
├── tests/          # tests unitaires + dossier audio_samples
├── Dockerfile
├── requirements.txt
└── pyproject.toml
```

## 2. Choix des modèles

| Rôle | Modèle | Justification |
|------|--------|---------------|
| ASR | `jonatasgrosman/wav2vec2-large-xlsr-53-french` | Version XLSR-53 fine-tunée sur du français (Common Voice) ; l'un des ASR open-source les plus utilisés en français, WER ≈ 15 %, aucune donnée d'entraînement requise. |
| Sentiment | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | XLM-RoBERTa base fine-tuné sur ~198 M de tweets multilingues (français inclus) ; renvoie directement les 3 classes demandées (`negative` / `neutral` / `positive`) — pas besoin de post-traitement de scores 1-5 étoiles. Robuste au langage parlé et aux tournures informelles typiques d'un centre d'appel. |

Les deux modèles se téléchargent automatiquement au premier lancement (cache Hugging Face).

## 3. Installation

```bash
git clone <URL_DU_DEPOT>
cd sentiment-vocal
python -m venv .venv && source .venv/bin/activate  # PowerShell : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

FFmpeg est requis pour décoder les `.mp3` (installé automatiquement dans l'image Docker).

## 4. Utilisation

### 4.1 Génération des audios de démonstration

```bash
python scripts/generate_samples.py
```

Crée `tests/audio_samples/{positif,negatif,neutre}.mp3` via gTTS.

### 4.2 Pipeline en Python

```python
from src import SentimentPipeline

pipeline = SentimentPipeline()
result = pipeline.run("tests/audio_samples/positif.mp3")
print(result.to_dict())
# {
#   "transcription": "bonjour je tenais vraiment à vous remercier ...",
#   "sentiment": "positif",
#   "confidence": 0.94,
#   "scores": {"positif": 0.94, "neutre": 0.05, "négatif": 0.01}
# }
```

### 4.3 API REST (FastAPI)

Lancer le serveur :

```bash
uvicorn api.main:app --reload --port 8000
```

Documentation interactive : <http://localhost:8000/docs>.

> **Chargement paresseux** : `/health` et `/docs` répondent immédiatement au
> démarrage. Les modèles Wav2Vec 2.0 (~1,3 GB) et le classifieur BERT (~500 MB)
> ne sont téléchargés / chargés qu'au **premier appel de `POST /predict`** —
> cette première requête peut donc prendre plusieurs minutes (téléchargement +
> initialisation). Les requêtes suivantes utilisent les modèles en mémoire
> (`lru_cache`) et le cache disque Hugging Face
> (`~/.cache/huggingface/hub`).

Appel via **curl** :

```bash
curl -X POST http://localhost:8000/predict \
     -F "file=@tests/audio_samples/positif.mp3"
```

Appel via **Python** :

```bash
python scripts/example_client.py tests/audio_samples/positif.mp3
```

Réponse :

```json
{
  "transcription": "bonjour je tiens vraiment à vous remercier ...",
  "sentiment": "positif",
  "confidence": 0.94,
  "scores": {"positif": 0.94, "neutre": 0.05, "négatif": 0.01}
}
```

Endpoints :

| Méthode | Chemin      | Description                                              |
|---------|-------------|----------------------------------------------------------|
| GET     | `/health`   | Statut + modèles chargés                                 |
| POST    | `/predict`  | Reçoit un fichier `.wav`/`.mp3`, renvoie le JSON ci-dessus |

### 4.4 Interface Gradio

```bash
python -m app.gradio_app
```

Interface disponible sur <http://localhost:7860>. Upload ou enregistrement micro,
affichage de la transcription intermédiaire, du sentiment détecté et de la
distribution complète des probabilités.

## 5. Docker (bonus)

```bash
docker build -t sentiment-vocal .

# API
docker run -p 8000:8000 sentiment-vocal

# Gradio (surcharge du CMD)
docker run -p 7860:7860 sentiment-vocal python -m app.gradio_app
```

## 6. Tests

```bash
pytest
```

Couvre le prétraitement (ré-échantillonnage, normalisation, gestion des erreurs
format/vide/silence) et l'API (schéma de sortie et codes d'erreur), sans
télécharger les modèles.

## 7. Évaluation quantitative (bonus)

Fournir un CSV `annotations.csv` :

```csv
audio_path,reference_text,sentiment_label
tests/audio_samples/positif.mp3,"bonjour je tenais vraiment à vous remercier ...",positif
```

Puis :

```bash
python scripts/evaluate.py annotations.csv
```

Sortie : WER (transcription) + accuracy / F1 macro (sentiment).

## 8. Cas d'usage

- **Centres d'appels** — priorisation automatique des dossiers mécontents ;
- **Analyse qualité** — suivi longitudinal de la satisfaction client ;
- **Assistants vocaux internes** — routage selon l'humeur de l'utilisateur ;
- **Recherche** — brique de base pour un système SER (Speech Emotion Recognition) plus riche.

## 9. Gestion des erreurs

Le pipeline lève des exceptions typées, mappées sur des codes HTTP dans l'API :

| Erreur | HTTP | Cause |
|--------|------|-------|
| `UnsupportedFormatError` | 415 | Extension autre que `.wav`/`.mp3` |
| `EmptyAudioError`        | 422 (400 en amont) | Fichier vide ou sans données décodables |
| `SilentAudioError`       | 422 | RMS sous le seuil (audio silencieux) |
| `AudioTooLongError`      | 422 | Durée > 5 minutes |

## 10. Limites connues

- La qualité de la transcription dépend fortement du bruit et de l'accent ;
  Wav2Vec 2.0 n'inclut pas de ponctuation.
- Le modèle de sentiment est entraîné plutôt sur des reviews texte : les
  interjections orales (« euh », « ben ») peuvent biaiser la prédiction.
- Pas de diarisation : un appel à plusieurs locuteurs est traité comme un flux
  unique.
- Inférence CPU envisageable mais lente (~10 s / minute d'audio) ; un GPU est
  fortement recommandé en production (variable d'environnement `DEVICE=cuda`).

## 11. Dépannage

- **`localhost:8000` ne répond pas au démarrage** : normal si vous voyez encore
  `pytorch_model.bin: xx%` dans les logs — le port est ouvert mais le modèle
  n'est pas prêt. `/health` et `/docs` deviennent joignables immédiatement
  grâce au chargement paresseux (les modèles se chargent au premier `/predict`).
- **Avertissement symlinks Windows** (`huggingface_hub cache-system uses
  symlinks by default …`) : sans droits admin ni « mode développeur » Windows,
  le cache HF ne dédoublonne pas. Sans impact fonctionnel, juste un peu plus
  d'espace disque utilisé.
- **404 sur `processor_config.json`, `tokenizer.json`, `model.safetensors`,
  etc.** lors du premier téléchargement : normal, `transformers` sonde des
  fichiers optionnels absents de ce modèle et retombe sur les formats
  disponibles (`pytorch_model.bin`, `vocab.json`, …).
- **Décodage `.mp3` échoue** : installer `ffmpeg` et s'assurer qu'il est dans le
  `PATH` (déjà présent dans l'image Docker).

## 12. Variables d'environnement

| Variable | Défaut | Rôle |
|----------|--------|------|
| `ASR_MODEL` | `jonatasgrosman/wav2vec2-large-xlsr-53-french` | Remplacer le modèle ASR |
| `SENTIMENT_MODEL` | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Remplacer le modèle sentiment |
| `DEVICE` | `auto` | `cpu`, `cuda`, ou `auto` |


