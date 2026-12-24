"""Optional local voice-note transcription using faster-whisper (CPU-capable, fully offline).

Disabled by default (``VOICE_STT=false``). ``faster_whisper`` is imported lazily so the core package
keeps zero extra required dependencies.
"""
from __future__ import annotations

import os
import pathlib
import tempfile

from .config import config

MAX_VOICE_SECONDS = 300
MAX_VOICE_BYTES = 10 * 1024 * 1024
MAX_TRANSCRIPT_CHARS = 1500

_ALLOWED_SUFFIXES = frozenset({".ogg", ".oga", ".mp3", ".m4a", ".wav", ".webm", ".flac", ".opus"})
_model = None
_model_key = None
_missing_logged = False


def transcribe_audio_bytes(audio_bytes: bytes, *, suffix: str = ".ogg") -> str:
    """Transcribe raw audio bytes locally, returning plain text or ``""`` when disabled/unavailable/failed."""
    global _model, _model_key, _missing_logged
    if not config.voice_stt or not audio_bytes or len(audio_bytes) > MAX_VOICE_BYTES:
        return ""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        if not _missing_logged:
            print("[VoiceSTT] VOICE_STT is enabled, but faster-whisper is not installed.")
            _missing_logged = True
        return ""

    key = (config.voice_stt_model, config.voice_stt_device, config.voice_stt_compute_type)
    safe_suffix = suffix.lower() if suffix and suffix.lower() in _ALLOWED_SUFFIXES else ".ogg"
    tmp_path = ""
    try:
        if _model is None or _model_key != key:
            _model = WhisperModel(
                config.voice_stt_model,
                device=config.voice_stt_device,
                compute_type=config.voice_stt_compute_type,
            )
            _model_key = key
        with tempfile.NamedTemporaryFile(prefix="unscriptle-voice-", suffix=safe_suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        segments, _info = _model.transcribe(tmp_path, vad_filter=True)
        parts = [str(getattr(seg, "text", "") or "").strip() for seg in segments]
        return " ".join(p for p in parts if p)[:MAX_TRANSCRIPT_CHARS]
    except Exception as exc:
        print(f"[VoiceSTT] Transcription failed: {type(exc).__name__}.")
        return ""
    finally:
        if tmp_path:
            try:
                pathlib.Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass
