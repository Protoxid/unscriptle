"""Her feelings. She decides what she feels, how strongly and, if she can tell, how long it stays; code only stores and fades it.

Feelings never block an order, and private causes never reach the public side.

State lives in AgentState.emotions (encrypted vault):
    {name: {"level": 0..1, "cause": str, "scope": "private"|"public", "at": ISO time, "half_life_hours"?: float}}
A feeling without half_life_hours (she gave no time, or it was saved before she could) fades at HALF_LIFE_HOURS.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from typing import Dict, List, Optional

# Feeling words that may show in public. She can feel anything; this is only a privacy filter.
EMOTIONS = (
    "happy", "excited", "content", "affectionate", "playful", "naughty", "shy", "embarrassed", "bored",
    "irritated", "angry", "sad", "lonely", "anxious", "jealous", "proud", "scared", "terrified",
    "panicked", "desperate", "furious", "heartbroken", "devastated", "humiliated", "ashamed", "disgusted", "overwhelmed",
    "ecstatic", "warm", "amused", "relieved", "restless", "wistful", "grateful", "flustered", "touched",
    "hurt", "melancholy", "giddy", "nervous", "annoyed", "tender", "fond", "uneasy", "sulky",
    "calm", "peaceful", "hopeful", "drained", "sore", "guilty", "confused", "curious", "inspired",
    "nostalgic", "unsettled", "frustrated",
)
PRIVATE_ONLY = {"naughty", "aroused", "horny", "submissive", "obedient", "clingy", "devoted", "야함", "흥분", "복종적", "매달림"}  # never surfaces on the public side
HALF_LIFE_HOURS = 4.0  # only when she has not said how long a feeling stays
MAX_LASTS_HOURS = 24 * 60  # a sanity bound on the time she gives, not a limit on what she may feel
_NAME = re.compile(r"^[a-z가-힣][a-z가-힣' -]{1,39}$")


def feeling_name(name) -> Optional[str]:
    """A feeling in her own words (a few plain words), normalized; None if it is not a plausible name."""
    clean = re.sub(r"\s+", " ", str(name or "").replace("\u2019", "'").strip().lower())
    return clean if _NAME.match(clean) else None


def _hidden_in_public(name: str, item: dict) -> bool:
    """Private-only feelings, and feelings outside the known list that came from the private side, stay private."""
    return name in PRIVATE_ONLY or (name not in EMOTIONS and item.get("scope") != "public")


MIN_LEVEL = 0.05
MAX_SHOWN = 4


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _parse(ts: str) -> Optional[dt.datetime]:
    try:
        t = dt.datetime.fromisoformat(ts)
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def faded(emotions: Dict[str, dict], now: Optional[dt.datetime] = None) -> Dict[str, dict]:
    """Current strength of each feeling after fading; faint ones drop out."""
    now = now or _now()
    out: Dict[str, dict] = {}
    for name, item in (emotions or {}).items():
        if not feeling_name(name) or not isinstance(item, dict):
            continue
        at = _parse(item.get("at", "")) or now
        hours = max(0.0, (now - at).total_seconds() / 3600)
        level = float(item.get("level", 0.0)) * 0.5 ** (hours / _half_life(item))
        if level >= MIN_LEVEL:
            out[name] = {**item, "level": round(level, 3), "at": now.isoformat()}
    return out


def _half_life(item: dict) -> float:
    try:
        value = float(item.get("half_life_hours"))
    except (TypeError, ValueError):
        return HALF_LIFE_HOURS
    return value if math.isfinite(value) and value > 0 else HALF_LIFE_HOURS


def lasts_hours(value) -> Optional[float]:
    """How long she said a feeling stays, in hours; None when she gave no usable time."""
    if isinstance(value, bool):
        return None
    try:
        hours = float(value)
    except (TypeError, ValueError):
        return None
    return min(hours, MAX_LASTS_HOURS) if math.isfinite(hours) and hours > 0 else None


def feel(emotions: Dict[str, dict], name: str, level: float, cause: str, scope: str,
         now: Optional[dt.datetime] = None, lasts_hours: Optional[float] = None) -> Dict[str, dict]:
    """Set one feeling to the strength she gave it; 0 ends it.

    ``lasts_hours`` is how long she says it stays if nothing changes it: it fades to nothing over that time.
    Without it a feeling she already has keeps its pace, and a new one fades as any other.
    """
    name = feeling_name(name)
    if not name:
        return dict(emotions or {})
    now = now or _now()
    current = faded(emotions, now)
    level = max(0.0, min(1.0, float(level)))
    if level < MIN_LEVEL:
        current.pop(name, None)
        return current
    public = scope != "private"
    cause = (cause or "").strip()[:120]
    before = current.get(name)
    current[name] = {"level": round(level, 3), "cause": cause, "scope": "public" if public else "private", "at": now.isoformat(),
                     "felt_at": now.isoformat()}  # `at` moves with each fading; this stays when she last felt it
    hours = _lasts(lasts_hours)
    if hours:
        # It reaches the faint level where it drops out right when she said it would be gone.
        current[name]["half_life_hours"] = round(hours / max(1.0, math.log2(level / MIN_LEVEL)), 4)
    elif before and "half_life_hours" in before:
        current[name]["half_life_hours"] = before["half_life_hours"]
    if public:
        current[name]["public_cause"] = cause  # the only cause the public side ever reads
    return current


def apply_appraisal(emotions: Dict[str, dict], feelings: Dict[str, object], cause: str, scope: str,
                    now: Optional[dt.datetime] = None) -> Dict[str, dict]:
    """Apply several feelings from one event; unknown names and bad values are ignored.

    Each value is a strength, or {"level": strength, "lasts_hours": hours} when she said how long it stays.
    """
    out = dict(emotions or {})
    for name, value in list((feelings or {}).items())[:MAX_SHOWN + 2]:
        level, hours = (value.get("level"), value.get("lasts_hours")) if isinstance(value, dict) else (value, None)
        try:
            out = feel(out, name, float(level), cause, scope, now, lasts_hours=hours)
        except (TypeError, ValueError):
            continue
    return out


_lasts = lasts_hours  # feel() takes a parameter of the same name


def with_lasts(level: float, hours) -> object:
    """A strength, carrying how long it stays when she gave a usable time."""
    hours = lasts_hours(hours)
    return {"level": level, "lasts_hours": hours} if hours else level


def _strength(level: float) -> str:
    return ("overwhelmingly" if level >= 0.85 else "strongly" if level >= 0.6
            else "quite" if level >= 0.35 else "a little")


def describe(emotions: Dict[str, dict], scope: str, now: Optional[dt.datetime] = None) -> str:
    """The current blend in words. ``scope="public"`` hides private causes and private-only feelings."""
    current = faded(emotions, now)
    parts: List[str] = []
    said = set()
    items = [
        (name, item) for name, item in sorted(current.items(), key=lambda kv: -kv[1]["level"])
        if not (scope == "public" and _hidden_in_public(name, item))
    ][:MAX_SHOWN]
    for name, item in items:
        text = f"{_strength(item['level'])} {name}"
        cause = item.get("cause") if scope == "private" else item.get("public_cause")
        if cause and cause not in said:
            text += f" ({cause})"  # each cause once, after its strongest feeling
            said.add(cause)
        parts.append(text)
    return "; ".join(parts)


def listing(emotions: Dict[str, dict], now: Optional[dt.datetime] = None) -> str:
    """Every feeling she has now, a line each with its strength, reason and time. For /feelings in the operator's chat only."""
    from .operator_channel import ago
    now = now or _now()
    lines = []
    for name, item in sorted(faded(emotions, now).items(), key=lambda kv: -kv[1]["level"]):
        why = ", ".join(part for part in (item.get("cause"), ago(item.get("felt_at"), now)) if part)
        lines.append(f"{_strength(item['level'])} {name} ({item['level']:.0%})" + (f": {why}" if why else ""))
    return "\n".join(lines) or "even, nothing in particular"


def short_mood(emotions: Dict[str, dict], now: Optional[dt.datetime] = None) -> str:
    """Public-safe few words for the 'Current mindset' line (no causes)."""
    current = faded(emotions, now)
    words = [f"{_strength(i['level'])} {n}" for n, i in sorted(current.items(), key=lambda kv: -kv[1]["level"])
             if not _hidden_in_public(n, i)][:3]
    return ", ".join(words) or "even, nothing in particular"
