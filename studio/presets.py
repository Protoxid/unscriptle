"""Curated model presets for Unscriptle Studio.

Every preset uses only known settings (never secrets or API keys) and only fills fields in the UI until the owner
presses Save. OpenRouter catalog validation is optional, read-only, sends no API key, and degrades gracefully offline.
"""
from __future__ import annotations

import urllib.error
from typing import Any

from . import accounts

OPENROUTER_DEFAULT_BASE = "https://openrouter.ai/api/v1"

# Every setting key a preset may populate (all non-secret fields from studio/settings.json).
PRESET_FIELDS: tuple[str, ...] = (
    "LOCAL_LLM_URL",
    "LOCAL_LLM_MODEL",
    "LOCAL_LLM_THINKING",
    "ORCHESTRATOR_MODEL",
    "OPERATOR_TEXT_MODEL",
    "FEELINGS_MODEL",
    "PEOPLE_MODEL",
    "CLASSIFIER_MODEL",
    "VISION_MODEL",
    "FALLBACK_TEXT_MODEL",
    "POST_TEXT_MODEL",
    "PRIMARY_TEXT_MODEL",
    "CHAT_EFFORT",
)

_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "budget",
        "label": "Budget",
        "summary": "Lowest OpenRouter cost using fast, vision-capable models.",
        "local_only": False,
        "settings": {
            "LOCAL_LLM_MODEL": "",
            "LOCAL_LLM_THINKING": "false",
            "ORCHESTRATOR_MODEL": "anthropic/claude-haiku-5.5",
            "OPERATOR_TEXT_MODEL": "anthropic/claude-haiku-5.5",
            "FEELINGS_MODEL": "anthropic/claude-haiku-5.5",
            "PEOPLE_MODEL": "deepseek/deepseek-v4.1-flash",
            "CLASSIFIER_MODEL": "anthropic/claude-haiku-5.5",
            "VISION_MODEL": "anthropic/claude-haiku-5.5",
            "FALLBACK_TEXT_MODEL": "deepseek/deepseek-v4.1-flash",
            "POST_TEXT_MODEL": "anthropic/claude-haiku-5.5",
            "PRIMARY_TEXT_MODEL": "anthropic/claude-haiku-5.5",
            "CHAT_EFFORT": "none",
        },
    },
    {
        "id": "balanced",
        "label": "Balanced",
        "summary": "Strong writing and judgment with lower cost on background tasks.",
        "local_only": False,
        "settings": {
            "LOCAL_LLM_MODEL": "",
            "LOCAL_LLM_THINKING": "false",
            "ORCHESTRATOR_MODEL": "anthropic/claude-sonnet-5.6",
            "OPERATOR_TEXT_MODEL": "moonshotai/kimi-k3.1-pro",
            "FEELINGS_MODEL": "moonshotai/kimi-k3.1-pro",
            "PEOPLE_MODEL": "x-ai/grok-4.20",
            "CLASSIFIER_MODEL": "anthropic/claude-haiku-5.5",
            "VISION_MODEL": "anthropic/claude-haiku-5.5",
            "FALLBACK_TEXT_MODEL": "deepseek/deepseek-v4.1-flash",
            "POST_TEXT_MODEL": "anthropic/claude-sonnet-5.6",
            "PRIMARY_TEXT_MODEL": "anthropic/claude-haiku-5.5",
            "CHAT_EFFORT": "none",
        },
    },
    {
        "id": "best_quality",
        "label": "Best Quality",
        "summary": "Flagship reasoning and prose quality across every role.",
        "local_only": False,
        "settings": {
            "LOCAL_LLM_MODEL": "",
            "LOCAL_LLM_THINKING": "false",
            "ORCHESTRATOR_MODEL": "anthropic/claude-opus-5.6",
            "OPERATOR_TEXT_MODEL": "anthropic/claude-opus-5.6",
            "FEELINGS_MODEL": "moonshotai/kimi-k3.1-pro",
            "PEOPLE_MODEL": "x-ai/grok-4.7",
            "CLASSIFIER_MODEL": "anthropic/claude-haiku-5.5",
            "VISION_MODEL": "anthropic/claude-sonnet-5.6",
            "FALLBACK_TEXT_MODEL": "x-ai/grok-4.20",
            "POST_TEXT_MODEL": "anthropic/claude-opus-5.6",
            "PRIMARY_TEXT_MODEL": "anthropic/claude-sonnet-5.6",
            "CHAT_EFFORT": "none",
        },
    },
    {
        "id": "local",
        "label": "100% Local",
        "summary": "Every text step stays on your own server. Replace local-model with your loaded model name.",
        "local_only": True,
        "settings": {
            "LOCAL_LLM_URL": "http://127.0.0.1:1234/v1",
            "LOCAL_LLM_MODEL": "local-model",
            "LOCAL_LLM_THINKING": "false",
            "ORCHESTRATOR_MODEL": "",
            "OPERATOR_TEXT_MODEL": "",
            "FEELINGS_MODEL": "",
            "PEOPLE_MODEL": "",
            "CLASSIFIER_MODEL": "",
            "VISION_MODEL": "",
            "FALLBACK_TEXT_MODEL": "",
            "POST_TEXT_MODEL": "",
            "PRIMARY_TEXT_MODEL": "",
            "CHAT_EFFORT": "none",
        },
    },
)


def all_presets() -> list[dict[str, Any]]:
    """Return fresh copies of the curated model presets."""
    return [{**preset, "settings": dict(preset["settings"])} for preset in _PRESETS]


def _fetch_catalog_ids(base_url: str) -> tuple[set[str] | None, dict[str, Any]]:
    """Fetch public OpenRouter model IDs without sending any API key. Never raises."""
    url = f"{base_url.rstrip('/')}/models"
    try:
        payload = accounts.ask(url)
    except urllib.error.HTTPError as error:
        status = "offline" if error.code >= 500 else "unavailable"
        return None, {"ok": False, "status": status, "error_code": int(error.code)}
    except Exception:
        return None, {"ok": False, "status": "offline", "error_code": None}
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return None, {"ok": False, "status": "unavailable", "error_code": None}
    ids = {row["id"] for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"]}
    return ids, {"ok": True, "status": "ok", "count": len(ids)}


def load(validate: bool = False, openrouter_base_url: str = "") -> dict[str, Any]:
    """Return presets payload, optionally validated against OpenRouter's public model list."""
    items = all_presets()
    if not validate:
        return {"presets": items, "validation": None}
    available, validation = _fetch_catalog_ids(openrouter_base_url or OPENROUTER_DEFAULT_BASE)
    for preset in items:
        if preset["local_only"]:
            preset["validation"] = {"status": "local", "all_available": True, "missing": []}
            continue
        if available is None:
            preset["validation"] = {"status": validation["status"], "all_available": None, "missing": []}
            continue
        required = sorted({
            val for key, val in preset["settings"].items()
            if key.endswith("_MODEL") and val and not val.startswith("local/")
        })
        missing = [mid for mid in required if mid not in available]
        preset["validation"] = {
            "status": "ok" if not missing else "missing",
            "all_available": not missing,
            "missing": missing,
        }
    return {"presets": items, "validation": validation}
