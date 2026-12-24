"""Operator-supplied prompt overrides kept out of the repository.

Source, in order: the PRIVATE_PROMPTS environment variable (a JSON object, if set),
then ``prompts.json`` in the persona folder, which Studio writes. A missing or invalid source yields the public defaults passed by each caller.
Adult-only guards are never configured here; they stay in code.

``personality`` shapes her on Telegram and in the mind's decisions. ``public_personality`` is the only one that
reaches the model writing her Bluesky posts, replies and DMs, so keep anything private out of it.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Dict

from . import sealed
from .persona import HOME

LOCAL_FILE = HOME / "prompts.json"
KEYS = ("private_persona", "who_he_is", "personality", "public_personality")
# Stands after her character wherever she reads it: a text about someone says most about what is special in them, and that
# read as the subject of every message.
NOT_A_TOPIC = ("That is who you are, not what to talk about. What it says most about is one part of you: most of a day, and most of what "
               "goes through your head, is something else, and it comes up when something brings it up.")


@lru_cache(maxsize=1)
def _load() -> Dict[str, str]:
    raw = os.environ.get("PRIVATE_PROMPTS", "").strip()
    if not raw and LOCAL_FILE.exists():
        try:
            raw = sealed.read(LOCAL_FILE).decode("utf-8")
        except OSError:
            raw = ""
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        print("[PrivatePrompts] Override source is not valid JSON; using defaults.")
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v.strip() for k, v in data.items() if k in KEYS and isinstance(v, str) and v.strip()}


def private_prompt(key: str, default: str) -> str:
    """Override text for ``key``, or ``default``. Never logs the value."""
    return _load().get(key, default)


def reload() -> None:
    _load.cache_clear()
