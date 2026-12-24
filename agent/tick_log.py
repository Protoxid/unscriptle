"""The log of what each run did (kept in the encrypted vault), and console headings."""
from __future__ import annotations

import json
from typing import Any, Dict

from .diagnostics import hidden
from .config import LOGS_DIR
from .generator import generator


TICK_LOG_FILE = LOGS_DIR / "tick_history.jsonl"


def log_tick(entry: Dict[str, Any]) -> None:
    entry.setdefault("discussion_status", getattr(generator, "last_discussion_status", "not_attempted"))
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(TICK_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _has_consecutive_model_unavailable(min_streak: int = 3) -> bool:
    if not TICK_LOG_FILE.exists():
        return False
    try:
        selections = []
        for line in TICK_LOG_FILE.read_text(encoding="utf-8").splitlines()[-40:]:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") == "discussion_selection" and not row.get("dry_run"):
                selections.append((row.get("diagnostics") or {}).get("selection"))
        return len(selections) >= min_streak and all(s == "model_unavailable" for s in selections[-min_streak:])
    except Exception as error:
        hidden("log", error)
        return False


def print_header(title: str) -> None:
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)
