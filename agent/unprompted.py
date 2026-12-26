"""Feelings that come over her by themselves, as they do to anyone: nothing happened, and she can't say why.

Dice say whether one comes in this time and how strong it is. Which one it is, a separate call picks from who she is, how she has
been and how things stand between her and her human; no feeling is named or preferred here. What she does with it is hers. It is
kept as private, takes no place from a feeling she has a reason for, and is never explained by a made-up one.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import random

from .config import config
from .diagnostics import hidden
from .persona import worded

NO_REASON = "it came by itself, for no clear reason"
BEFORE = 5  # the last ones, so that it is not the same one again and again


def chance(hours: float) -> float | None:
    """How strong a feeling came over her in this time (mostly mild), or None when none did."""
    if random.random() >= 1 - math.exp(-max(0.0, config.unprompted_feelings_per_day) * max(0.0, hours) / 24):
        return None
    return round(0.1 + 0.8 * random.random() ** 2, 2)


def _task(strength: float) -> str:
    return worded(
        "\nTASK: This is not about a message. Like anyone, you sometimes notice a feeling that nothing brought on. One has just come over "
        f"you, with a strength of ⟦{strength}⟧ from 0 to 1. Which one it is follows from who you are, how you have been lately, the hour, and "
        "how things stand between you and him. It can be any feeling, welcome or not, of the mind or of the body, and it need not have "
        "anything to do with him. Name one that is not among YOUR FEELINGS RIGHT NOW and, unless it really is that one again, not in "
        "`came_before`. Give no reason: there is none that you know of. "
        'Return ONLY JSON {"feeling": "<one or two plain English words>", "lasts_hours": <hours it stays with you if nothing changes it>}.')


def come_over_her(context, state_manager, generator, now: dt.datetime | None = None) -> None:
    """Let a feeling come over her when the dice say so. The time counts as looked at whatever comes of it, so nothing is asked twice."""
    from .emotions import faded, feeling_name, with_lasts
    from .mind_state import parse_time
    try:
        now = now or dt.datetime.now(dt.timezone.utc)
        state = state_manager.get_state()
        last, before = parse_time(state.unprompted.get("at")), list(state.unprompted.get("before") or [])[-BEFORE:]
        strength = chance((now - last).total_seconds() / 3600) if last else None
        state.unprompted = {"at": now.isoformat(), "before": before}
        state_manager.save_state(state)
        if strength is None:
            return
        from .generator import parse_json_object
        raw, _ = generator._call_operator_llm(
            generator._build_private_system_prompt(context) + _task(strength), json.dumps({"came_before": before}, ensure_ascii=False),
            max_tokens=200, temperature=0.9, **({"model": config.feelings_model} if config.feelings_model else {}))
        try:
            answer = parse_json_object(raw)
            said = answer.get("feeling")
        except (ValueError, TypeError, AttributeError):
            return
        name = feeling_name(said) if isinstance(said, str) else None
        if not name or name in faded(state.emotions, now=now):
            return
        state.unprompted["before"] = [*before, name][-BEFORE:]
        state_manager.record_feelings({name: with_lasts(strength, answer.get("lasts_hours"))}, NO_REASON, scope="private")
        print("[Feelings] One came by itself.")
    except Exception as error:  # her day goes on without it
        hidden("feelings", error)
