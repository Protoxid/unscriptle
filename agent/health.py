"""The answer to ``/health`` on Telegram: how she is running, from stored numbers alone.

No model, no network and no spending, so it still works when one of those is the problem. It only reads, and it shows
counts, times and sums: nothing anyone said, nothing about her life, no names and no secrets.
"""
from __future__ import annotations

import datetime as dt
import os
from .persona import worded

DAYS = 7


def is_command(text, name: str = "/health") -> bool:
    first = str(text or "").strip().split(maxsplit=1)[:1]
    return bool(first) and first[0].split("@", 1)[0].lower() == name


def _ago(moment, now) -> str:
    from .operator_channel import ago
    return ago(moment.isoformat(), now) if moment else "none yet"


def _runs(now) -> list:
    from . import runtime
    from .config import config
    where = ("always-on process" if runtime.always_on else "GitHub Actions" if os.environ.get("GITHUB_ACTIONS") == "true" else "single run")
    return [f"running: {where}", f"wakeups: {'on' if config.enable_wakeups else 'paused'}"]


def _wakeups(now) -> list:
    from .context_engine import home_city, home_now
    from .mind_state import mind_store, parse_time
    from .storage import read_json
    data = read_json(mind_store().path, {})
    stream = [e for e in data.get("recent_stream") or [] if isinstance(e, dict)]
    last = parse_time(stream[-1].get("at")) if stream else None
    due = parse_time((data.get("phone") or {}).get("next_check_at"))
    when = "not set" if not due else "with the next run" if due <= now else f"{due.astimezone(home_now().tzinfo):%Y-%m-%d %H:%M} {home_city()}"
    return [f"last wakeup: {_ago(last, now)}", f"next check: {when}"]


def _deliveries(now) -> list:
    from .delivery import Outbox
    return [f"deliveries waiting: {len(Outbox().pending())}"]


def _orders(now) -> list:
    from .operator_channel import OperatorChannel
    turns = OperatorChannel().load()["turns"].values()
    return [f"interrupted orders: {sum(isinstance(t, dict) and t.get('stage') == 'running' for t in turns)}"]


def _money(now) -> list:
    from .budget_manager import budget_manager
    s = budget_manager.get_summary()
    lines = [f"spent today: ${s['daily_spend_usd']:.2f} of ${s['daily_budget_usd']:.2f}",
             f"this month: ${s['monthly_spend_usd']:.2f} of ${s['monthly_budget_usd']:.2f}",
             *(["most of it: " + ", ".join(f"{name.replace('_', ' ')} ${usd:.2f}" for name, usd in list(s["month_by_purpose"].items())[:5])]
               if s.get("month_by_purpose") else []),
             f"held for open requests: ${s['active_reservations_usd']:.2f} ({len(budget_manager.get_active_reservations())})"]
    cached = int(s.get("monthly_cached_tokens") or 0)
    if cached > 0:
        total_tok = int(s.get("monthly_tokens") or 0)
        pct = f" ({cached * 100 // total_tok}%)" if total_tok > 0 else ""
        lines.append(f"cached tokens this month: {cached:,}{pct}")
    return lines


def _search(now) -> list:
    from .memory_index import status
    return [f"memory search: {status()}"]


def _checks(now) -> list:
    from . import diagnostics
    found = diagnostics.totals(DAYS)

    def line(title, names):
        rows = [(n, found[n]) for n in names if found.get(n)]
        reasons = ", ".join(f"{n.split('_', 1)[1].replace('_', ' ')} {times}" for n, times in rows)
        return f"{title}: {sum(times for _, times in rows)}" + (f" ({reasons})" if reasons else "")
    return [f"last {DAYS} days:", line("texts held back", diagnostics.HELD), line("life changes refused", diagnostics.LIFE), line("hidden problems", diagnostics.HIDDEN),
            f"name or birthday notes: {sum(found.get(n, 0) for n in diagnostics.CANON)}"]


SHORT = 5  # words


def _talk(now) -> list:
    """The shape of her texts to him next to his. People mostly write very short ones; a model does not unless it is kept in view."""
    import statistics
    from .mind_state import parse_time
    from .habits import how_long
    from .operator_channel import OperatorChannel
    since = now - dt.timedelta(days=DAYS)
    turns = [t for t in OperatorChannel().load()["turns"].values()
             if isinstance(t, dict) and t.get("ack_sent") and not t.get("forgotten") and (parse_time(t.get("created_at")) or since) > since]
    hers = [n for n in (how_long(t.get("reply")) for t in turns) if n]
    his = [n for n in (how_long(t.get("inbound")) for t in turns if not t.get("spontaneous")) if n]
    shape = (f", usually {statistics.median(hers):.0f} words" + (f" (yours {statistics.median(his):.0f})" if his else "")
             + f", {sum(n <= SHORT for n in hers)} of {len(hers)} at most {SHORT} words") if hers else ""
    return [worded(f"her texts to you, last ⟦{DAYS}⟧ days: ⟦{len(hers)}⟧⟦{shape}⟧"),
            f"only an emoji {sum(bool(t.get('reacted')) for t in turns)}, left unanswered {sum(bool(t.get('left_unanswered')) for t in turns)}"]


def _alerts(now) -> list:
    """Alerts are kept here instead of being sent on Telegram."""
    from .context_engine import home_city, home_now
    from .mind_state import parse_time
    from .operator_channel import OperatorChannel
    from .telegram_outreach import ALERTS
    since, kept = now - dt.timedelta(days=DAYS), []
    for value in OperatorChannel().load()["alerts"].values():
        at = parse_time(value.get("at")) if isinstance(value, dict) else None  # older entries are only True
        if at and at >= since and value.get("code") in ALERTS:
            kept.append((at, ALERTS[value["code"]]))
    kept.sort(reverse=True)
    home = home_now().tzinfo
    return [f"alerts in the last {DAYS} days: {len(kept)}"] + [f"{at.astimezone(home):%Y-%m-%d %H:%M} {home_city()}: {text}" for at, text in kept[:10]]


def _network(now) -> list:
    from . import diagnostics
    found = diagnostics.totals(DAYS)
    rows = [(n.split("_", 1)[1], found[n]) for n in diagnostics.LLM if found.get(n)]
    total = sum(times for _, times in rows)
    reasons = ", ".join(f"{label} {times}" for label, times in rows)
    lines = [f"llm issues ({DAYS}d): {total}" + (f" ({reasons})" if reasons else "")]
    reply_lat = diagnostics.latency_stats("telegram_reply", DAYS)
    if reply_lat:
        lines.append(f"reply latency: median {reply_lat['p50_ms'] / 1000:.1f}s, p95 {reply_lat['p95_ms'] / 1000:.1f}s ({reply_lat['count']} turns)")
    llm_lat = diagnostics.latency_stats("llm", DAYS)
    if llm_lat:
        lines.append(f"llm latency: median {llm_lat['p50_ms'] / 1000:.1f}s, p95 {llm_lat['p95_ms'] / 1000:.1f}s ({llm_lat['count']} calls)")
    img_rows = [(n.split("_", 1)[1].replace("_", " "), found[n]) for n in diagnostics.IMAGES if found.get(n)]
    if img_rows:
        img_total = sum(times for _, times in img_rows)
        img_reasons = ", ".join(f"{label} {times}" for label, times in img_rows)
        lines.append(f"image issues ({DAYS}d): {img_total} ({img_reasons})")
    return lines


PARTS = (("running", _runs), ("alerts", _alerts), ("wakeups", _wakeups), ("deliveries waiting", _deliveries), ("interrupted orders", _orders),
         ("spending", _money), ("memory search", _search), ("chat", _talk), ("checks", _checks), ("network", _network))


def report(now=None) -> str:
    now, lines = now or dt.datetime.now(dt.timezone.utc), []
    for title, part in PARTS:
        try:
            lines += part(now)
        except Exception as error:  # the rest is needed most when something is broken
            lines.append(f"{title}: unreadable ({type(error).__name__})")
    return "\n".join(lines)
