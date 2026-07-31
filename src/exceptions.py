"""Exceptions personnalisées du pipeline."""


class PipelineError(Exception):
    """Erreur générique du pipeline."""


class UnsupportedFormatError(PipelineError):
    """Format audio non supporté."""


class EmptyAudioError(PipelineError):
    """Fichier audio vide ou sans données exploitables."""


class SilentAudioError(PipelineError):
    """Signal audio silencieux (RMS sous le seuil)."""


class AudioTooLongError(PipelineError):
    """Durée supérieure à la limite autorisée."""
