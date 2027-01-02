"""Always-on mode (``agent_runner.py --daemon``): the same runs as on GitHub Actions, started from one process that stays.

It answers him as soon as he writes, wakes her at the time she chose, and looks in every half hour in between, which is
free while her phone is away. Every run goes through ``run_tick``; nothing is decided, sent or stored differently here.

Only one copy of her may run. The process holds the ``runtime`` lock of its data folder, and it stops for good when the
``state`` branch changed without it, because then something else (GitHub Actions) has been running her as well.
Setup and the switch from GitHub Actions: deploy/README_VPS.md.
"""
from __future__ import annotations

import _thread
import contextlib
import datetime as dt
import os
import signal
import threading
import time
from typing import TYPE_CHECKING

from . import runtime, shutdown
from .bsky_client import bsky_client
from .config import DATA_DIR, PROJECT_ROOT, config
from .generator import generator
from .git_checkpoint import CheckpointError, prune_old_states, publish_state, state_moved
from .memory_store import memory_store
from .mind_state import mind_store, parse_time
from .notifier import notifier
from .persona import worded
from .places import DO_NOT_RESTART, ENDS_WITH_STUDIO, MOVED
from .runner import run_tick
from .storage import LockBusy, file_lock
from .vault import vault

if TYPE_CHECKING:
    from .app_context import AppContext

MINUTE = 60
LOOK_EVERY = 30 * MINUTE     # as often as the external scheduler does it
SOONEST_LOOK = 5 * MINUTE    # nothing makes her decide more often than this
STATE_CHECK_EVERY = 60 * MINUTE
LONG_POLL = 25


class StateConflict(Exception):
    """Something else has been running her."""


def _growing(failures, first, most):
    return min(first * 2 ** (failures - 1), most) if failures else 0


class Daemon:
    def __init__(
        self,
        root,
        *,
        backup_minutes=0,
        clock=time.monotonic,
        now=lambda: dt.datetime.now(dt.UTC),
        sleep=time.sleep,
        app_context: AppContext | None = None,
    ):
        self.root, self.clock, self.now, self.sleep = root, clock, now, sleep
        self.app_context = app_context
        self.backup = backup_minutes > 0
        self.sync_every = backup_minutes * MINUTE if self.backup else STATE_CHECK_EVERY
        self.last_sync, self.sync_failures, self.last_prune = clock(), 0, clock()
        self.last_look, self.look_failures, self.chatted = None, 0, False
        self.tried, self.answer_failures, self.answer_again = set(), 0, 0.0
        self.telegram_failures, self.conflicts, self.telegram_again = 0, 0, 0.0

    def run(self) -> int:
        runtime.always_on = True
        try:
            while not shutdown.requested():
                if self.answer_him():
                    continue
                if self.until_look() <= 0:
                    self.look()
                elif self.until_sync() <= 0:
                    self.sync()
                else:
                    self.wait()
            self.save()
            if self.backup:
                self.sync()
        except StateConflict:
            print("[Daemon] The state branch was changed by something else. Stopping; nothing was overwritten. See deploy/README_VPS.md.")
            self.alert("state_conflict")
            self.save()
            return DO_NOT_RESTART
        finally:
            runtime.always_on = False
        print("[Daemon] Stopped; everything is saved.")
        return 0

    # --- Runs ---

    def guarded(self, work):
        """The result of ``work()``, or None after an error. Error types only: no private text in logs."""
        try:
            return work()
        except CheckpointError as error:
            if error.category == "remote_changed":
                raise StateConflict from None
            print(f"[Daemon] State was not published: {error.category}.")
        except Exception as error:
            print(f"[Daemon] Run failed: {type(error).__name__}.")
        return None

    def save(self) -> None:
        active_vault = self.app_context.vault if self.app_context is not None else vault
        if not active_vault._load_failed:  # otherwise the next run has to load it first
            self.guarded(active_vault.save_vault)

    def tick(self, **kwargs) -> bool:
        # A run loads the vault again: everything written since has to be in it. The rest starts as in a new process.
        self.save()
        bsky_client.action_identity = notifier.action_identity = ""
        bsky_client.held_back = ""
        bsky_client._did_cache.clear()
        bsky_client._saved_feed_uris = None
        active_generator = self.app_context.generator if self.app_context is not None else generator
        active_generator.last_scene = {}
        from .state_manager import state_manager
        state_manager._state = None
        return self.guarded(lambda: run_tick(dry_run=False, **kwargs)) == 0

    def alert(self, code) -> None:
        try:
            notifier.operational_alert(code)
        except Exception as error:
            print(f"[Daemon] Alert not sent: {type(error).__name__}.")

    # --- Him ---

    def answer_him(self) -> bool:
        """Answer what waits. What cannot be answered now is tried again with growing pauses, or with his next message."""
        waiting = set(self.guarded(notifier.waiting_messages) or ())
        if not waiting:
            self.tried, self.answer_failures = set(), 0
            return False
        if waiting <= self.tried and self.clock() < self.answer_again:
            return False
        self.tick(telegram_only=True)
        self.chatted = True
        left = set(self.guarded(notifier.waiting_messages) or ())
        self.answer_failures = self.answer_failures + 1 if waiting <= left else 0
        self.tried = left if self.answer_failures else set()
        self.answer_again = self.clock() + _growing(self.answer_failures, MINUTE, LOOK_EVERY)
        return True

    def heard(self, result) -> None:
        active_memory = self.app_context.memory_store if self.app_context is not None else memory_store
        if result == "message":
            before = active_memory.get_telegram_last_update_id()
            self.guarded(lambda: notifier.get_operator_messages(dry_run=False))
            if active_memory.get_telegram_last_update_id() == before:
                result = "failed"
        if result == "conflict":
            self.conflicts += 1
            if self.conflicts >= 5:
                self.alert("telegram_other_reader")
            self.telegram_again = self.clock() + MINUTE
        elif result == "failed":
            self.telegram_failures += 1
            self.telegram_again = self.clock() + _growing(self.telegram_failures, 5, 5 * MINUTE)
        elif result:
            self.telegram_failures = self.conflicts = 0

    # --- Her ---

    def until_look(self) -> float:
        """Seconds until her next look: at the time she chose, and at least every half hour."""
        if self.last_look is None:
            return 0
        since = self.clock() - self.last_look
        if self.look_failures:
            return _growing(self.look_failures, SOONEST_LOOK, LOOK_EVERY) - since
        hers = parse_time(((self.guarded(lambda: mind_store().load()) or {}).get("phone") or {}).get("next_check_at"))
        active_config = self.app_context.config if self.app_context is not None else config
        # After a chat she may decide anew, but not more often than with the half-hourly runs.
        if hers is None or self.chatted or not active_config.enable_wakeups:
            return LOOK_EVERY - since
        return min(LOOK_EVERY - since, max((hers - self.now()).total_seconds(), SOONEST_LOOK - since))

    def look(self) -> None:
        worked = self.tick()
        self.last_look = self.clock()
        self.look_failures = 0 if worked else self.look_failures + 1
        if self.look_failures >= 3:
            self.alert("daemon_failing")
        hers = parse_time(((self.guarded(lambda: mind_store().load()) or {}).get("phone") or {}).get("next_check_at"))
        self.chatted = hers is not None and hers <= self.now()  # he wrote during the run

    # --- The state branch ---

    def until_sync(self) -> float:
        return self.last_sync + self.sync_every - self.clock()

    def sync(self) -> None:
        """Make sure nobody else is running her, and publish the encrypted backup when that is switched on."""
        self.last_sync = self.clock()
        from .git_checkpoint import BASE_FILE, _data
        base = _data(self.root) / BASE_FILE
        never_backed_up = base.exists() and not base.read_text(encoding="utf-8").strip()
        if not self.backup and never_backed_up:
            self.save()
            return

        def work():
            moved = state_moved(self.root)
            if moved:
                raise CheckpointError("remote_changed")
            if self.backup:
                publish_state(self.root)
                if self.clock() - self.last_prune > 24 * 60 * MINUTE:
                    self.last_prune = self.clock()
                    prune_old_states(self.root)
            return moved is not None
        self.save()
        self.sync_failures = 0 if self.guarded(work) else self.sync_failures + 1
        if self.backup and self.sync_failures >= 3:
            self.alert("backup_failing")

    # --- Nothing to do ---

    def wait(self) -> None:
        now = self.clock()
        until = [self.until_look(), self.until_sync(), LONG_POLL]
        if self.tried:
            until.append(self.answer_again - now)
        active_config = self.app_context.config if self.app_context is not None else config
        listening = bool(active_config.telegram_bot_token)
        if listening and now < self.telegram_again:
            listening = False
            until.append(self.telegram_again - now)
        seconds = max(1, int(min(until)))
        if listening:
            self.heard(shutdown.interruptible(lambda: notifier.wait_for_updates(seconds)))
        else:
            shutdown.interruptible(lambda: self.sleep(seconds))


@contextlib.contextmanager
def stop_signals():
    """Ctrl+C and the service manager ask it to stop; they never break into work that has begun."""
    names = [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, name)]
    before = {name: signal.signal(name, shutdown.request) for name in names}
    try:
        yield
    finally:
        for name, handler in before.items():
            signal.signal(name, handler)


@contextlib.contextmanager
def stop_with_studio(line: int = 0):
    """Started by Studio, it stops like with Ctrl+C when Studio closes its line, also because Studio itself is gone."""
    over = threading.Event()

    def listen():
        try:
            while os.read(line, 1):
                pass
        except OSError:
            pass
        if not over.is_set():
            shutdown.request(signal.SIGINT, None)
            _thread.interrupt_main(signal.SIGINT)
    if os.environ.get(ENDS_WITH_STUDIO) == "1":
        threading.Thread(target=listen, daemon=True).start()
    try:
        yield
    finally:
        over.set()


def _backup_minutes() -> int:
    try:
        minutes = int(os.environ.get("PERSONA_BACKUP_MINUTES", "").strip() or 0)
    except ValueError:
        return 0
    return max(10, minutes) if minutes > 0 else 0


def _problem(*, app_context: AppContext | None = None):
    """Why it may not start: (exit code, reason), or None."""
    from .runtime import MODE
    active_config = app_context.config if app_context is not None else config
    active_vault = app_context.vault if app_context is not None else vault
    if MODE.get() != "live" or active_config.dry_run:
        return DO_NOT_RESTART, "the always-on mode is live only; use --dry-run or --preview without --daemon to try things"
    if (DATA_DIR / MOVED).exists():
        return DO_NOT_RESTART, worded(f"she lives on another computer now, and two copies would both answer; if she came back for good, delete the file ⟦{DATA_DIR / MOVED}⟧")
    if not (os.environ.get("DATA_ENCRYPTION_KEY") or os.environ.get("VAULT_KEY") or "").strip():
        return DO_NOT_RESTART, "DATA_ENCRYPTION_KEY is missing"
    operational, reason = active_config.is_operational()
    if not operational:
        return DO_NOT_RESTART, reason
    if not active_vault.enc_file.exists():
        return DO_NOT_RESTART, worded("data/vault.enc is missing; restore it from the backup, she never starts empty by itself (a new persona: python scripts/maintain.py new-life)")
    try:
        base = DATA_DIR / ".state_base"
        never_backed_up = base.exists() and not base.read_text().strip()
        moved = False if never_backed_up and not _backup_minutes() else state_moved(PROJECT_ROOT)
    except CheckpointError:
        return DO_NOT_RESTART, "data/.state_base is missing; restore the state as described in deploy/README_VPS.md"
    if moved:
        return DO_NOT_RESTART, worded("the state branch is not the one this copy started from; something else has been running her")
    if moved is None:
        return 1, "the state branch could not be checked"
    if not active_vault.load_vault():
        return DO_NOT_RESTART, "data/vault.enc could not be decrypted"
    return None


def main(*, app_context: AppContext | None = None) -> int:
    active_config = app_context.config if app_context is not None else config
    active_vault = app_context.vault if app_context is not None else vault
    try:
        with file_lock(DATA_DIR / "runtime", wait=False):
            problem = _problem(app_context=app_context) if app_context is not None else _problem()
            if problem:
                print(f"[Daemon] Not started: {problem[1]}.")
                return problem[0]
            backup = _backup_minutes()
            print(f"[Daemon] Started. Backup to the state branch: {f'every {backup} minutes' if backup else 'off'}.")
            if not active_config.uses_bluesky:
                print("[Daemon] No Bluesky account: Telegram only.")
            with stop_signals(), stop_with_studio(), contextlib.closing(active_vault):  # no readable copy of the memory stays behind
                kwargs = {"backup_minutes": backup}
                if app_context is not None:
                    kwargs["app_context"] = app_context
                return Daemon(PROJECT_ROOT, **kwargs).run()
    except LockBusy:
        print("[Daemon] Not started: another process is using this data folder.")
        return 1
