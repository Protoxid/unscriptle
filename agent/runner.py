"""Runs the persona once.

One run:
  1. Answers her operator's Telegram messages.
  2. One wakeup of the mind (agent/mind.py): she looks at what is there and decides, once, what she does.
     With ENABLE_WAKEUPS=false she is paused and only the upkeep runs.
  3. Carries out what she chose through the same drafting, review and delivery steps, and remembers it.

``--force-action`` carries out exactly one action the operator names, without a decision of hers.

The parts: tick (vault, sign-in, delivery recovery, his messages), wakeup (what she sees, her decision, forced runs),
social_actions (carrying one action out), tick_log (the encrypted log) and runner_cli (status and arguments).

Usage:
  python -m agent.runner --auto
  python -m agent.runner --dry-run
  python -m agent.runner --status
  python -m agent.runner --force-action PUBLISH_TEXT_POST
"""
from __future__ import annotations

import sys

# Module execution must establish isolation before persistent singletons are imported.
if __name__ == "__main__":
    from .cli import main as isolated_main
    sys.exit(isolated_main())

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from . import runner_cli, social_actions, tick, tick_log, wakeup
from .bsky_client import bsky_client
from .budget_manager import budget_manager
from .candidates import gather_candidates
from .config import LOGS_DIR
from .facade import share
from .generator import generator
from .image_engine import image_engine
from .memory_store import memory_store
from .notifier import notifier
from .runner_cli import main
from .social_actions import (
    _EARLY_EXIT, _execute_action, _execute_dm, _execute_image_post, _execute_quote, _execute_reply_comment,
    _generate_reviewed_photo, _log_abort, _publish_thread, _record_life,
)
from .tick import run_tick
from .tick_log import log_tick, TICK_LOG_FILE
from .wakeup import _mind_background, _mind_do, _run_mind_tick, _wait_but_listen

share(__name__, tick_log, social_actions, wakeup, tick, runner_cli)
