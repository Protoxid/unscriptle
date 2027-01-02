"""Counts of things the fixed checks did, per day at her home, for ``/health``. Names and numbers only, never any text.

Kept in the encrypted vault. Counting never stops or changes what she does.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import pathlib
import re
from typing import Any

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
HOLD_BACK_NAMES = frozenset(HELD + LIFE + CANON)
FALLBACK_NAMES = frozenset(LLM + IMAGES + HIDDEN)
LATENCY_AREAS = frozenset({"llm", "telegram_reply"})
MAX_LATENCY_SAMPLES = 50
_TICK_SCAN_LINES = 200
_ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$")
_PAGE_ACTION_RE = re.compile(r"^PAGE_[A-Z_]{1,24}$")
_KNOWN_ACTIONS = frozenset({
    "NO_ACTION", "PUBLISH_TEXT_POST", "PUBLISH_IMAGE_POST", "BROWSE_AND_LIKE", "BROWSE_AND_REPLY",
    "REPLY_COMMENT", "ANSWER_MENTION", "FOLLOW_ACCOUNT", "REPOST_POST", "ANSWER_DM", "PUBLISH_FANVUE_POST",
})
_KNOWN_EVENTS = frozenset({"discussion_selection", "wakeup", "tick"})
_KNOWN_SELECTIONS = frozenset({"mind_decision", "model_unavailable", "no_action", "skipped", "fallback"})
_KNOWN_DISCUSSION_STATUS = frozenset({
    "not_attempted", "ok", "generated", "aborted", "draft_unavailable", "model_unavailable",
    "held_back", "failed", "error",
})
_KNOWN_STATUS = frozenset({
    "ok", "posted", "failed", "error", "aborted_generation_failed", "image_generation_failed",
    "draft_unavailable", "model_unavailable", "held_back", "skipped", "rate_limited", "timeout",
    "refused", "dry_run", "not_attempted",
})
_ROLE_RULES = (
    ("private_image", ("private", "image")),
    ("image_generation", ("image",)),
    ("image_generation", ("photo",)),
    ("image_generation", ("scene",)),
    ("operator_chat", ("operator",)),
    ("operator_chat", ("telegram",)),
    ("operator_chat", ("outreach",)),
    ("operator_chat", ("chat",)),
    ("mind_wakeup", ("mind",)),
    ("mind_wakeup", ("wakeup",)),
    ("mind_wakeup", ("orchestrator",)),
    ("mind_wakeup", ("decision",)),
    ("feelings", ("feeling",)),
    ("feelings", ("appraisal",)),
    ("feelings", ("subtext",)),
    ("people", ("people",)),
    ("people", ("world",)),
    ("people", ("chance",)),
    ("classifier", ("classif",)),
    ("classifier", ("order",)),
    ("classifier", ("promise",)),
    ("vision", ("vision",)),
    ("vision", ("review",)),
    ("post_writing", ("post",)),
    ("post_writing", ("thread",)),
    ("post_writing", ("bluesky",)),
    ("reply_writing", ("reply",)),
    ("reply_writing", ("comment",)),
    ("reply_writing", ("mention",)),
    ("reply_writing", ("dm",)),
    ("diary_memory", ("diary",)),
    ("diary_memory", ("journal",)),
    ("diary_memory", ("memory",)),
    ("diary_memory", ("summary",)),
)


def _path() -> pathlib.Path:
    from .vault import vault
    return pathlib.Path(vault.vault_dir) / "diagnostics.json"


def _today() -> dt.date:
    from .context_engine import home_now
    result: dt.date = home_now().date()
    return result


def _days(path: pathlib.Path) -> dict[str, dict[str, Any]]:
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


def totals(days: int) -> dict[str, int]:
    """{name: how often} over the last ``days`` days, today included."""
    since = (_today() - dt.timedelta(days=days - 1)).isoformat()
    out: dict[str, int] = {}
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


def latency_stats(area: str, days: int) -> dict[str, int] | None:
    """Return ``{count, p50_ms, p95_ms}`` for ``area`` over the last ``days`` days, or None when empty."""
    if area not in LATENCY_AREAS:
        return None
    since = (_today() - dt.timedelta(days=days - 1)).isoformat()
    samples: list[int] = []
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


def _percentiles(samples: list[int]) -> dict[str, int] | None:
    if not samples:
        return None
    ordered = sorted(samples)
    n = len(ordered)
    return {
        "count": n,
        "p50_ms": ordered[(n - 1) // 2],
        "p95_ms": ordered[min(n - 1, math.ceil(n * 0.95) - 1)],
    }


def _nonneg_int(value: object) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else 0


def _nonneg_float(value: object) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else 0.0


def _latency_ms(value: object) -> int | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return int(round(value))
    return None


def _safe_ts(value: object) -> str:
    return value if isinstance(value, str) and _ISO_TS_RE.fullmatch(value) else ""


def _safe_action(value: object) -> str:
    if not isinstance(value, str) or not value:
        return ""
    return value if value in _KNOWN_ACTIONS or _PAGE_ACTION_RE.fullmatch(value) else "other"


def _safe_enum(value: object, allowed: frozenset[str], default: str = "") -> str:
    if not isinstance(value, str) or not value:
        return default
    return value if value in allowed else "other"


def _safe_role(purpose: object, action_type: object) -> str:
    text = f"{purpose if isinstance(purpose, str) else ''} {action_type if isinstance(action_type, str) else ''}".lower()
    for role, needles in _ROLE_RULES:
        if all(needle in text for needle in needles):
            return role
    if isinstance(action_type, str) and action_type == "image_generation":
        return "image_generation"
    if isinstance(action_type, str) and action_type == "llm_generation":
        return "llm_generation"
    return "other"


def _read_diagnostics_file(
    path: pathlib.Path, days: int
) -> tuple[str, dict[str, int], dict[str, int], dict[str, dict[str, int] | None]]:
    if not path.exists():
        return "missing", {}, {}, {area: None for area in sorted(LATENCY_AREAS)}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("not an object")
        raw_days = raw.get("days")
        if raw_days is None:
            raw_days = {}
        if not isinstance(raw_days, dict):
            raise ValueError("days not an object")
    except (OSError, ValueError):
        return "corrupt", {}, {}, {area: None for area in sorted(LATENCY_AREAS)}

    since = (_today() - dt.timedelta(days=days - 1)).isoformat()
    hold_backs: dict[str, int] = {}
    fallbacks: dict[str, int] = {}
    samples_by_area: dict[str, list[int]] = {area: [] for area in sorted(LATENCY_AREAS)}
    for day, row in raw_days.items():
        if not isinstance(day, str) or day < since or not isinstance(row, dict):
            continue
        for name, value in row.items():
            if name in NAMES and isinstance(value, int) and not isinstance(value, bool) and value > 0:
                bucket = hold_backs if name in HOLD_BACK_NAMES else fallbacks
                bucket[name] = bucket.get(name, 0) + value
        lat = row.get("latency_ms")
        if isinstance(lat, dict):
            for area in samples_by_area:
                arr = lat.get(area)
                if isinstance(arr, list):
                    samples_by_area[area].extend(
                        int(round(x)) for x in arr
                        if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
                    )
    latency = {area: _percentiles(samples) for area, samples in samples_by_area.items()}
    return "ok", hold_backs, fallbacks, latency


def _read_budget_ledger(path: pathlib.Path) -> tuple[str, dict[str, Any]]:
    empty = {
        "daily_spend_usd": 0.0,
        "monthly_spend_usd": 0.0,
        "daily_tokens": 0,
        "monthly_tokens": 0,
        "daily_cached_tokens": 0,
        "monthly_cached_tokens": 0,
        "daily_images_count": 0,
        "active_reservations_count": 0,
        "by_role": [],
    }
    if not path.exists():
        return "missing", empty
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("not an object")
    except (OSError, ValueError):
        return "corrupt", empty

    roles: dict[str, dict[str, Any]] = {}
    history = raw.get("history")
    if isinstance(history, list):
        for entry in history:
            if not isinstance(entry, dict):
                continue
            role = _safe_role(entry.get("purpose"), entry.get("action_type"))
            row = roles.setdefault(role, {
                "role": role, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0,
            })
            prompt_tok = _nonneg_int(entry.get("prompt_tokens"))
            comp_tok = _nonneg_int(entry.get("completion_tokens"))
            row["calls"] += 1
            row["prompt_tokens"] += prompt_tok
            row["completion_tokens"] += comp_tok
            row["total_tokens"] += prompt_tok + comp_tok
            row["cost_usd"] = round(row["cost_usd"] + _nonneg_float(entry.get("cost_usd")), 6)

    month_by_purpose = raw.get("month_by_purpose")
    if isinstance(month_by_purpose, dict):
        for purpose, amount in month_by_purpose.items():
            role = _safe_role(purpose, "")
            if role not in roles:
                roles[role] = {
                    "role": role, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                    "total_tokens": 0, "cost_usd": round(_nonneg_float(amount), 6),
                }

    active = raw.get("active_reservations")
    by_role = sorted(roles.values(), key=lambda r: (-r["cost_usd"], r["role"]))
    return "ok", {
        "daily_spend_usd": round(_nonneg_float(raw.get("daily_spend_usd")), 4),
        "monthly_spend_usd": round(_nonneg_float(raw.get("monthly_spend_usd")), 4),
        "daily_tokens": _nonneg_int(raw.get("daily_tokens")),
        "monthly_tokens": _nonneg_int(raw.get("monthly_tokens")),
        "daily_cached_tokens": _nonneg_int(raw.get("daily_cached_tokens")),
        "monthly_cached_tokens": _nonneg_int(raw.get("monthly_cached_tokens")),
        "daily_images_count": _nonneg_int(raw.get("daily_images_count")),
        "active_reservations_count": len(active) if isinstance(active, dict) else 0,
        "by_role": by_role,
    }


def _read_tick_history(path: pathlib.Path, limit: int) -> tuple[str, dict[str, Any], dict[str, int] | None, int]:
    if not path.exists():
        return "missing", {"recent": [], "count": 0, "skipped_lines": 0}, None, 0
    try:
        lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    except OSError:
        return "corrupt", {"recent": [], "count": 0, "skipped_lines": 0}, None, 0

    parsed: list[dict[str, Any]] = []
    skipped = 0
    tick_latencies: list[int] = []
    model_unavailable_ticks = 0
    for line in lines[-_TICK_SCAN_LINES:]:
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("not an object")
        except ValueError:
            skipped += 1
            continue
        diag_raw = row.get("diagnostics")
        diag: dict[str, Any] = diag_raw if isinstance(diag_raw, dict) else {}
        details_raw = row.get("details")
        details: dict[str, Any] = details_raw if isinstance(details_raw, dict) else {}
        selection = _safe_enum(diag.get("selection"), _KNOWN_SELECTIONS)
        if selection == "model_unavailable":
            model_unavailable_ticks += 1
        lat = _latency_ms(row.get("latency_ms"))
        if lat is None:
            lat = _latency_ms(row.get("duration_ms"))
        if lat is None:
            lat = _latency_ms(row.get("elapsed_ms"))
        if lat is not None:
            tick_latencies.append(lat)
        observed = row.get("observed")
        obs_out = None
        if isinstance(observed, dict):
            obs_out = {
                "notifications": _nonneg_int(observed.get("notifications")),
                "feed": _nonneg_int(observed.get("feed")),
            }
        parsed.append({
            "ts": _safe_ts(row.get("ts")),
            "action": _safe_action(row.get("action")),
            "event": _safe_enum(row.get("event"), _KNOWN_EVENTS),
            "status": _safe_enum(row.get("status") or details.get("status"), _KNOWN_STATUS),
            "selection": selection,
            "discussion_status": _safe_enum(row.get("discussion_status"), _KNOWN_DISCUSSION_STATUS),
            "executed": bool(row.get("executed")),
            "dry_run": bool(row.get("dry_run")),
            "latency_ms": lat,
            "observed": obs_out,
        })

    if not parsed and skipped:
        status = "corrupt"
    elif skipped:
        status = "partial"
    else:
        status = "ok"
    recent = list(reversed(parsed[-limit:]))
    return status, {"recent": recent, "count": len(parsed), "skipped_lines": skipped}, _percentiles(tick_latencies), model_unavailable_ticks


def summarize(
    data_dir: pathlib.Path | None = None,
    *,
    days: int = 7,
    tick_limit: int = 20,
    vault_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Read-only diagnostics summary for Studio. Contains counts, timings, role codes, and USD totals only."""
    from .config import DATA_DIR

    days = max(1, min(90, int(days)))
    tick_limit = max(1, min(100, int(tick_limit)))
    base = pathlib.Path(data_dir) if data_dir is not None else DATA_DIR
    vdir = pathlib.Path(vault_dir) if vault_dir is not None else base / ".vault"

    diag_status, hold_backs, fallbacks, latency = _read_diagnostics_file(vdir / "diagnostics.json", days)
    ledger_status, tokens_and_cost = _read_budget_ledger(base / "budget_ledger.json")
    tick_status, ticks, tick_latency, model_unavailable_ticks = _read_tick_history(base / "logs" / "tick_history.jsonl", tick_limit)

    return {
        "days": days,
        "sources": {
            "diagnostics": diag_status,
            "budget_ledger": ledger_status,
            "tick_history": tick_status,
        },
        "latency": {
            **latency,
            "ticks": tick_latency,
        },
        "tokens_and_cost": tokens_and_cost,
        "fallbacks_and_refusals": {
            "counts": dict(sorted(fallbacks.items())),
            "total": sum(fallbacks.values()),
            "model_unavailable_ticks": model_unavailable_ticks,
        },
        "hold_backs": {
            "counts": dict(sorted(hold_backs.items())),
            "total": sum(hold_backs.values()),
        },
        "ticks": ticks,
    }
