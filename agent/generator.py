"""Everything the models write or judge for the persona.

The parts: llm_transport (OpenRouter calls, retries and billing), public_writing (posts, replies, Bluesky messages,
checks), private_writing (Telegram with her operator, and how moments make her feel) and photo_writing (scenes,
pixel reviews and alt texts of her photos). Import ``generator`` from here; the other names stay importable too.
"""
from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request

from . import llm_transport, photo_writing, private_writing, public_writing
from .budget_manager import budget_manager
from .facade import share
from .llm_transport import (
    LLMTransport, _encode_review_image_data_url, OPENROUTER_URL, OPERATOR_MODEL_MIN_TOKENS,
    SPONTANEOUS_INBOUND_MARKER, parse_json_object,
)
from .notifier import notifier
from .photo_writing import PhotoWriting
from .private_prompts import private_prompt
from .private_writing import PrivateWriting, _without_her_habits
from .public_writing import PublicWriting
from .validator import validator


class ContentGenerator(LLMTransport, PublicWriting, PrivateWriting, PhotoWriting):
    """Everything the models write or judge for her, public and private."""


generator = ContentGenerator()

share(__name__, llm_transport, public_writing, private_writing, photo_writing)
