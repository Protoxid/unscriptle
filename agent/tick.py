"""One run from start to end: vault, sign-in, delivery recovery, his messages, then her wakeup."""
from __future__ import annotations

import pathlib
import sys
from typing import Optional

from . import shutdown
from .bsky_client import bsky_client
from .budget_manager import budget_manager
from .candidates import ActionType
from .config import config
from .context_engine import build_environment_context
from .image_engine import image_engine
from .memory_store import memory_store
from .notifier import notifier
from .persona import FULL_NAME
from .tick_log import print_header
from .wakeup import _mind_background, _run_mind_tick, _run_forced_action, _save_everything


def run_tick(
    dry_run: Optional[bool] = None,
    force_action: Optional[str] = None,
    telegram_only: bool = False,
) -> int:
    """One autonomous tick. ``telegram_only`` answers the operator's Telegram messages (and runs the
    orders in them), then stops before her own Bluesky observation and decision steps."""
    from .runtime import MODE

    def _prepare_bluesky(on_bluesky: bool, is_dry: bool) -> tuple[bool, bool, bool]:
        """Authenticate with Bluesky, verify the AI marker, and recover pending deliveries."""
        auth_ok = bsky_client.authenticate() if on_bluesky and MODE.get() != "offline" else False
        if on_bluesky and not auth_ok and not is_dry:
            notifier.operational_alert("authentication_failed")
            print("[ERROR] Bluesky authentication failed; no simulated success.")

        if auth_ok and not is_dry:
            from .own_page import open_about_ai
            if not open_about_ai(bsky_client):
                auth_ok = False
                notifier.operational_alert("not_marked_as_ai")
                print("[HALTED] The Bluesky account could not be marked as an AI, so nothing is done there. Give the profile a name once, by hand.")

        ready, deliveries_ok = auth_ok or not on_bluesky, True
        if ready and not is_dry:
            from .delivery import recover_delivery
            deliveries_ok = recover_delivery()
            if not deliveries_ok:
                notifier.operational_alert("delivery_pending")
                print("[Delivery] An uncertain action requires reconciliation before new actions.")
        return auth_ok, ready, deliveries_ok

    is_dry = (dry_run if dry_run is not None else config.dry_run) or MODE.get() != "live"
    if is_dry and MODE.get() == "live":
        import subprocess
        command = [sys.executable, str(pathlib.Path(__file__).resolve().parent.parent / "agent_runner.py"), "--dry-run"]
        if force_action:
            command.extend(["--force-action", force_action])
        if telegram_only:
            command.append("--telegram-only")
        return subprocess.call(command)

    forced = None
    if force_action:
        try:
            forced = ActionType(force_action)
        except ValueError:
            print(f"[ERROR] Invalid force action: {force_action}")
            return 1

    from .vault import vault
    if vault.enc_file.exists():
        if getattr(vault, "_opened", False) is not True or getattr(vault, "_load_failed", False):
            if not vault.load_vault():
                print("[CRITICAL] Existing encrypted vault (vault.enc) could not be decrypted.")
                print("Stopping execution safely to prevent data loss or state corruption.")
                return 1
    else:
        vault.load_vault()

    print_header(f"{FULL_NAME}: one tick {'[DRY-RUN]' if is_dry else '[LIVE]'}")

    # 1. Check Operational Status
    ok, status_msg = config.is_operational()
    if not ok and not is_dry:
        print(f"[HALTED] {status_msg}")
        return 1

    # 3. Authenticate with Bluesky (deferred on telegram_only runs until a Bluesky order arrives)
    on_bluesky = config.uses_bluesky  # without an account she lives, and talks on Telegram alone
    bsky_client.dry_run = is_dry
    ensure_bluesky = None
    if telegram_only:
        auth_ok, ready = False, True
        if is_dry:
            deliveries_ok = True
        else:
            from .delivery import recover_delivery
            deliveries_ok = recover_delivery(include_bluesky=False)
            if not deliveries_ok:
                notifier.operational_alert("delivery_pending")
                print("[Delivery] An uncertain action requires reconciliation before new actions.")
        if on_bluesky and not is_dry:
            bsky_checked: list[bool] = []

            def ensure_bluesky() -> bool:
                if not bsky_checked:
                    _, bsky_ready, bsky_deliveries_ok = _prepare_bluesky(on_bluesky, is_dry)
                    bsky_checked.append(bsky_ready and bsky_deliveries_ok)
                return bsky_checked[0]
    else:
        auth_ok, ready, deliveries_ok = _prepare_bluesky(on_bluesky, is_dry)

    if not is_dry:
        try:
            image_engine.reconcile_pending_image_reservations(budget_manager, dry_run=is_dry)
        except Exception as exc:
            print(f"[ImageEngine] Pending reservation check skipped: {type(exc).__name__}")
        try:
            from .generator import generator
            generator.reconcile_pending_openrouter_reservations(budget_manager, dry_run=is_dry)
        except Exception as exc:
            print(f"[Generator] Pending reservation check skipped: {type(exc).__name__}")

        from .model_catalog import catalog
        catalog.refresh()

    # 2. Build Environment & Temporal Context
    posts_today, replies_today, dms_today, likes_today = memory_store.get_activity_counts_today()
    hours_since_post = memory_store.get_hours_since_last_post()
    hours_since_action = memory_store.get_hours_since_last_action()

    context = build_environment_context(
        hours_since_last_post=hours_since_post,
        hours_since_last_action=hours_since_action,
        posts_today=posts_today,
        replies_today=replies_today,
        dms_today=dms_today,
        likes_today=likes_today,
    )

    print(f"Time:     {context.local_time_display} ({context.day_of_week}, {context.circadian_phase})")
    print(f"Weather:  {context.weather.summary()}")
    if context.holiday_note:
        print(f"Calendar: {context.holiday_note}")
    print(f"Recency:  Last post {context.hours_since_last_post:.1f}h ago | Today: {posts_today} posts, {replies_today} replies, {dms_today} DMs, {likes_today} likes")

    # 2b. Check Inbound Operator Messages
    inbox_kwargs = {"dry_run": is_dry, "actions_available": ready and deliveries_ok}
    if ensure_bluesky is not None:
        inbox_kwargs["ensure_bluesky"] = ensure_bluesky
    processed_operator_msgs = notifier.process_operator_inbox(context, **inbox_kwargs)
    if processed_operator_msgs > 0:
        print(f"  [Operator Telegram Interaction] Processed {processed_operator_msgs} message(s) from my human.")

    if telegram_only or shutdown.requested():
        # Her own Bluesky activity stays on its own schedule.
        if not is_dry:
            if processed_operator_msgs > 0:
                from .mind_state import mind_store
                mind_store().wake()
            vault.save_vault()
            from .delivery import checkpoint
            checkpoint()
        print(f"[{'Telegram-only run' if telegram_only else 'Stopping'}] Done; the autonomous Bluesky tick was not run.")
        return 0

    if not is_dry and (not ready or not deliveries_ok):
        return 1

    if force_action and not on_bluesky:
        print("[Forced] There is no Bluesky account, so nothing was done.")
        return 1
    if force_action:
        return _run_forced_action(context, is_dry, auth_ok, forced)
    if not config.enable_wakeups:
        print("[Paused] ENABLE_WAKEUPS is off: only upkeep runs; nothing is decided or published.")
        _mind_background(context, is_dry)
        if not is_dry:
            _save_everything()
        return 0
    return _run_mind_tick(context, is_dry, auth_ok, processed_operator_msgs > 0)
