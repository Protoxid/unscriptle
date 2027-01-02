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
from .bsky_client import bsky_client  # noqa: F401
from .budget_manager import budget_manager  # noqa: F401
from .candidates import gather_candidates  # noqa: F401
from .config import LOGS_DIR  # noqa: F401
from .facade import share
from .generator import generator  # noqa: F401
from .image_engine import image_engine  # noqa: F401
from .memory_store import memory_store  # noqa: F401
from .notifier import notifier  # noqa: F401
from .runner_cli import main  # noqa: F401
from .social_actions import (
    _EARLY_EXIT,  # noqa: F401
    _execute_action,  # noqa: F401
    _execute_dm,  # noqa: F401
    _execute_image_post,  # noqa: F401
    _execute_quote,  # noqa: F401
    _execute_reply_comment,  # noqa: F401
    _generate_reviewed_photo,  # noqa: F401
    _log_abort,  # noqa: F401
    _publish_thread,  # noqa: F401
    _record_life,  # noqa: F401
)
from .tick import run_tick  # noqa: F401
from .tick_log import TICK_LOG_FILE, log_tick  # noqa: F401
from .wakeup import (
    _mind_background,  # noqa: F401
    _mind_do,  # noqa: F401
    _run_mind_tick,  # noqa: F401
    _wait_but_listen,  # noqa: F401
)

share(__name__, tick_log, social_actions, wakeup, tick, runner_cli)
