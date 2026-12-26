"""Counts of things the fixed checks did, per day at her home, for ``/health``. Names and numbers only, never any text.

Kept in the encrypted vault. Counting never stops or changes what she does.
"""
from __future__ import annotations

import datetime as dt
import math

from .storage import file_lock, read_json, write_json

KEEP_DAYS = 31
# Only these can be written, so nothing she or anyone said can end up here.
HELD = ("held_name", "held_phrase", "held_details", "held_number", "held_address", "held_unavailable")
LIFE = ("life_not_an_object", "life_bad_what", "life_protected", "life_bad_now", "life_too_long", "life_link", "life_instruction",
        "life_bad_remove", "life_bad_private", "life_too_many")
CANON = ("canon_name", "canon_birthday")
LLM = ("llm_429", "llm_5xx", "llm_timeout", "llm_retry")
IMAGES = ("image_refusal", "image_fallback", "image_review_rejected")
# Problems the code works around, by what they touch.
AREAS = ("memory", "life", "feelings", "weather", "place", "pictures", "chat", "diary", "log", "review")
HIDDEN = tuple(f"hidden_{area}" for area in AREAS)
NAMES = frozenset(HELD + LIFE + CANON + LLM + IMAGES + HIDDEN)
LATENCY_AREAS = frozenset({"llm", "telegram_reply"})
MAX_LATENCY_SAMPLES = 50


def _path():
    from .vault import vault
    return vault.vault_dir / "diagnostics.json"


def _today() -> dt.date:
    from .context_engine import home_now
    return home_now().date()


def _days(path) -> dict:
    try:
        days = read_json(path, {}).get("days")
    except (ValueError, AttributeError):
        return {}  # only counters: a damaged file starts anew
    return {d: row for d, row in days.items() if isinstance(row, dict)} if isinstance(days, dict) else {}


def count(name: str, times: int = 1) -> None:
    if name not in NAMES:
        return
    try:
        path, today = _path(), _today()
        oldest = (today - dt.timedelta(days=KEEP_DAYS)).isoformat()
        with file_lock(path):
            days = {d: row for d, row in _days(path).items() if d > oldest}
            row = days.setdefault(today.isoformat(), {})
            row[name] = int(row.get(name) or 0) + times
            write_json(path, {"days": days})
    except Exception as error:
        print(f"[Diagnostics] Not counted: {type(error).__name__}")


def hidden(area: str, error: BaseException) -> None:
    """A problem that is worked around: noted for ``/health`` instead of passing unseen. A file that does not exist yet is none."""
    if not isinstance(error, FileNotFoundError):
        print(f"[Worked around] {area}: {type(error).__name__}")
        count(f"hidden_{area}")


def totals(days: int) -> dict:
    """{name: how often} over the last ``days`` days, today included."""
    since, out = (_today() - dt.timedelta(days=days - 1)).isoformat(), {}
    for day, row in _days(_path()).items():
        for name, times in row.items():
            if day >= since and name in NAMES and isinstance(times, int):
                out[name] = out.get(name, 0) + times
    return out


def record_latency(area: str, ms: float) -> None:
    """Record a bounded ring of elapsed millisecond timings for ``area`` (numbers only, never text)."""
    if area not in LATENCY_AREAS or not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms < 0:
        return
    try:
        path, today = _path(), _today()
        oldest = (today - dt.timedelta(days=KEEP_DAYS)).isoformat()
        with file_lock(path):
            days = {d: row for d, row in _days(path).items() if d > oldest}
            row = days.setdefault(today.isoformat(), {})
            latency = row.get("latency_ms")
            if not isinstance(latency, dict):
                latency = {}
            samples = [x for x in (latency.get(area) or []) if isinstance(x, int)]
            samples.append(int(round(ms)))
            latency[area] = samples[-MAX_LATENCY_SAMPLES:]
            row["latency_ms"] = latency
            write_json(path, {"days": days})
    except Exception as error:
        print(f"[Diagnostics] Latency not recorded: {type(error).__name__}")


def latency_stats(area: str, days: int) -> dict | None:
    """Return ``{count, p50_ms, p95_ms}`` for ``area`` over the last ``days`` days, or None when empty."""
    if area not in LATENCY_AREAS:
        return None
    since, samples = (_today() - dt.timedelta(days=days - 1)).isoformat(), []
    for day, row in _days(_path()).items():
        if day < since:
            continue
        latency = row.get("latency_ms")
        if isinstance(latency, dict):
            samples.extend(x for x in (latency.get(area) or []) if isinstance(x, int) and x >= 0)
    if not samples:
        return None
    samples.sort()
    n = len(samples)
    p50 = samples[(n - 1) // 2]
    p95 = samples[min(n - 1, math.ceil(n * 0.95) - 1)]
    return {"count": n, "p50_ms": p50, "p95_ms": p95}
