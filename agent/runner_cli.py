"""Command line: status and arguments."""
from __future__ import annotations

import argparse
import datetime as dt
import os
from typing import TYPE_CHECKING

from . import local_llm, version
from .budget_manager import budget_manager
from .config import config
from .context_engine import build_environment_context, home_now
from .generator import generator
from .memory_store import memory_store
from .notifier import notifier
from .persona import FULL_NAME, NAME, worded
from .tick import run_tick
from .tick_log import print_header
from .wakeup import _shown

if TYPE_CHECKING:
    from .app_context import AppContext


def show_status(*, app_context: AppContext | None = None) -> int:
    active_config = app_context.config if app_context is not None else config
    active_memory = app_context.memory_store if app_context is not None else memory_store
    active_budget = app_context.budget_manager if app_context is not None else budget_manager
    print_header(f"{FULL_NAME}: status")
    now_home = home_now()
    context = build_environment_context()

    print(f"Version:      {version.current()}")
    print(f"Current Time: {context.local_time_display} ({context.day_of_week}, {context.circadian_phase})")
    print(f"Current Weather:    {context.weather.summary()}")
    print(f"Current Season:     {context.season}")

    print("\n[Activity Metrics]")
    posts_today, replies_today, dms_today, likes_today = active_memory.get_activity_counts_today()
    print(f"  Posts Today:    {posts_today} / {_shown(active_config.post_cap)}")
    print(f"  Replies Today:  {replies_today} / {_shown(active_config.reply_cap)}")
    print(f"  DMs Today:      {dms_today} / {_shown(active_config.dm_cap)}")
    print(f"  Likes Today:    {likes_today} / {_shown(active_config.like_cap)}")
    print(f"  Last Post:      {active_memory.get_hours_since_last_post():.1f} hours ago")
    print(f"  Last Action:    {active_memory.get_hours_since_last_action():.1f} hours ago")

    print("\n[the mind]")
    print(f"  Wakeups:        {'on' if active_config.enable_wakeups else 'PAUSED (ENABLE_WAKEUPS=false)'}")
    print(f"  Orchestrator:   {active_config.orchestrator_model}")
    try:
        from .mind_state import mind_store
        mind_data = mind_store().load()
        open_plans = sum(1 for p in mind_data.get("active_plans", []) if p.get("status") in ("planned", "in_progress"))
        next_check = (mind_data.get("phone") or {}).get("next_check_at") or "none"
        print(f"  Mind Spend:      ${mind_store().spent_today():.3f} / ${active_config.wakeup_daily_budget:.2f}")
        print(f"  Open Plans:     {open_plans}")
        print(f"  Next Check At:  {next_check}")
    except Exception as e:
        print(f"  (Failed to load Mind state: {e})")

    print("\n[Budget Ledger]")
    summary = active_budget.get_summary()
    active_res = active_budget.get_active_reservations()
    print(f"  Daily Spend:    ${summary['daily_spend_usd']:.3f} / ${summary['daily_budget_usd']:.2f}")
    print(f"  Monthly Spend:  ${summary['monthly_spend_usd']:.3f} / ${summary['monthly_budget_usd']:.2f}")
    print(f"  Active Holds:   ${summary['active_reservations_usd']:.4f} ({len(active_res)} open reservation(s))")
    print(f"  Images Today:   {summary['daily_images_count']} / {'no limit' if summary['max_daily_images'] is None else summary['max_daily_images']}")

    print("\n[Feelings]")
    try:
        from .state_manager import state_manager
        st = state_manager.get_state()
        print(f"  Mood:                '{st.mood_descriptor or 'nothing noted'}'")
        print(f"  Last Consolidation:  {st.last_consolidation_date or 'none'}")
        print(f"  Last Daily Report:   {active_memory.get_last_daily_report_date() or 'none'}")
    except Exception as e:
        print(f"  (Failed to load state: {e})")

    print("\n[Memory Summary]")
    ident = active_memory.get_identity()
    recent = active_memory.get_recent_context()
    import datetime as _dt

    from .context_engine import age_on
    born = _dt.date.fromisoformat(ident["birthday"])
    age = age_on(ident["birthday"], now_home.date())
    print(f"  Identity:       {ident['full_name']} , born {born.day} {born:%B %Y}, age {age}")
    print(f"  Recent Posts:   {len(recent.get('posts', []))} tracked for repetition defense")

    print("\n[Offline snapshot: credentials intentionally not loaded]")
    print(f"  Bluesky Handle:    {active_config.bsky_handle or 'none (Telegram only)'}")
    if active_config.uses_bluesky:
        print(f"  App Password:      {'Configured' if active_config.bsky_app_password else 'MISSING'}")
    print(f"  Kie API Key:       {'Configured' if active_config.kie_api_key else 'Missing'}")
    print(f"  OpenRouter Key:    {'Configured' if active_config.openrouter_api_key else 'Missing'} {'' if local_llm.needs_openrouter(os.environ) else '(not needed)'}")
    if active_config.local_llm_url:
        print(f"  Local Models:      {active_config.local_llm_url}")
    print(f"  Primary Model:     {active_config.primary_text_model}")
    print(f"  Fallback Model:    {active_config.fallback_text_model}")
    print(f"  Operator:            my human ({active_config.operator_telegram_handle})")
    print(f"  Telegram Bot:      {'Configured' if active_config.telegram_bot_token else 'Token Unset (Outbox Active)'}")
    print(f"  Emergency Stop:    {'ACTIVE' if active_config.emergency_stop else 'OFF'}")

    print("=" * 65 + "\n")
    return 0


def run_preflight(*, app_context: AppContext | None = None) -> int:
    """Zero-spend, read-only live readiness check for configured models and accounts."""
    import json
    import urllib.request

    from .bsky_client import bsky_client

    active_config = app_context.config if app_context is not None else config
    failures = 0

    def say(level: str, label: str, detail: str = "") -> None:
        nonlocal failures
        if level == "FAIL":
            failures += 1
        print(f"[{level}] {label}" + (f": {detail}" if detail else ""))

    ok, reason = active_config.is_operational()
    say("OK" if ok else "FAIL", "config", reason)

    models = {role.lower(): getattr(active_config, role.lower()) for role in local_llm.ROLES}
    at_home = sorted({local_llm.bare(m) for m in models.values() if local_llm.is_local(m)})
    if at_home:
        server = local_llm.look(active_config.local_llm_url) if active_config.local_llm_url else None
        for name in at_home:
            models_there = (server or {}).get("models") or []
            row = local_llm.called(models_there, name) or (models_there[0] if models_there and server["app"] == "llama.cpp" else None)
            if not row:
                say("FAIL", "local_model", f"{name} not found" if server else "nothing answers at LOCAL_LLM_URL")
            elif row["context"] and row["context"] < local_llm.ENOUGH:
                say("FAIL", "local_model", f"{name} holds only {row['context']} tokens; load it with {local_llm.ENOUGH} or more")
            else:
                say("OK", "local_model", name)
    if all(local_llm.is_local(m) for m in models.values() if m):
        say("OK", "openrouter", "not needed")
    elif not active_config.openrouter_api_key:
        say("FAIL", "openrouter", "OPENROUTER_API_KEY is missing")
    else:
        base_or = active_config.openrouter_base_url.rstrip("/")
        try:
            key_req = urllib.request.Request(
                f"{base_or}/key",
                headers={"Authorization": f"Bearer {active_config.openrouter_api_key}", "User-Agent": "PersonaBase/1.0"},
            )
            with urllib.request.urlopen(key_req, timeout=15) as kresp:
                kresp.read(100_000)
            say("OK", "openrouter_key", "key accepted")
        except Exception as exc:
            say("FAIL", "openrouter_key", f"could not verify /key ({type(exc).__name__})")
        url = f"{base_or}/models"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PersonaBase/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            available = {row["id"] for row in (data.get("data") or []) if isinstance(row, dict) and row.get("id")}
            configured = {name: model for name, model in models.items() if not local_llm.is_local(model)}
            missing = []
            checked = 0
            for name, model in configured.items():
                if not model:
                    continue
                checked += 1
                base_model = model.split(":", 1)[0]
                if model not in available and base_model not in available:
                    missing.append(f"{name}={model}")
            if missing:
                say("FAIL", "openrouter_models", "not found in /models: " + ", ".join(missing))
            else:
                say("OK", "openrouter_models", f"{checked} configured model(s) listed")
        except Exception as exc:
            say("FAIL", "openrouter_models", f"could not read /models ({type(exc).__name__})")

    if active_config.telegram_bot_token:
        tg_url = f"{active_config.telegram_api}/bot{active_config.telegram_bot_token}/getMe"
        try:
            req = urllib.request.Request(tg_url, headers={"User-Agent": "PersonaBase/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                tg_data = json.loads(resp.read().decode("utf-8"))
            if tg_data.get("ok") is True:
                say("OK", "telegram", "getMe OK")
                if active_config.telegram_chat_id:
                    chat_url = f"{active_config.telegram_api}/bot{active_config.telegram_bot_token}/getChat?{urllib.parse.urlencode({'chat_id': active_config.telegram_chat_id})}"
                    try:
                        with urllib.request.urlopen(urllib.request.Request(chat_url, headers={"User-Agent": "PersonaBase/1.0"}), timeout=15) as cresp:
                            cdata = json.loads(cresp.read().decode("utf-8"))
                        say("OK" if cdata.get("ok") is True else "FAIL", "telegram_chat", "getChat OK" if cdata.get("ok") is True else "getChat returned not ok")
                    except Exception as exc:
                        say("FAIL", "telegram_chat", f"getChat failed ({type(exc).__name__})")
            else:
                say("FAIL", "telegram", "getMe returned not ok")
        except Exception as exc:
            say("FAIL", "telegram", f"getMe failed ({type(exc).__name__})")
    else:
        say("WARN", "telegram", "token not set")

    if active_config.uses_bluesky:
        try:
            auth_ok = bsky_client.authenticate()
            say("OK" if auth_ok else "FAIL", "bluesky", "session OK" if auth_ok else "authentication failed")
        except Exception as exc:
            say("FAIL", "bluesky", f"authentication error ({type(exc).__name__})")
    else:
        say("OK", "bluesky", "disabled (Telegram only)")

    say("OK" if active_config.kie_api_key else "WARN", "kie_ai", "configured" if active_config.kie_api_key else "not set")
    if active_config.comfyui_url or active_config.comfyui_workflow:
        from . import comfy_engine
        comfy_lvl = "FAIL" if active_config.comfyui_primary else "WARN"
        for row in comfy_engine.check(active_config.comfyui_url, active_config.comfyui_workflow, active_config.comfyui_lora):
            say("OK" if row["ok"] else "WARN" if row["ok"] is None else comfy_lvl, "comfyui", row["says"])
    else:
        say("WARN", "comfyui", "not set")
    import os

    if app_context is not None:
        active_vault = app_context.vault
    else:
        from .vault import vault as active_vault
    has_key = bool(os.environ.get("DATA_ENCRYPTION_KEY", "").strip())
    if active_vault.enc_file.exists() and not has_key:
        say("FAIL", "vault", "vault.enc exists but DATA_ENCRYPTION_KEY is missing")
    elif active_vault.enc_file.exists():
        say("OK", "vault", "vault.enc present and key configured")
    else:
        say("WARN", "vault", "no vault.enc yet")
    return 1 if failures else 0


def main(*, app_context: AppContext | None = None) -> int:
    active_config = app_context.config if app_context is not None else config
    active_memory = app_context.memory_store if app_context is not None else memory_store
    active_generator = app_context.generator if app_context is not None else generator
    parser = argparse.ArgumentParser(description=NAME + ", an openly AI persona")
    parser.add_argument("--auto", action="store_true", help="Execute single autonomous cognitive tick")
    parser.add_argument("--dry-run", action="store_true", help="Simulate tick without publishing any live content")
    parser.add_argument("--version", action="version", version=f"Unscriptle {version.current()}")
    parser.add_argument("--status", action="store_true", help="Display agent metrics, memory stats, and environment context")
    parser.add_argument("--preflight", action="store_true", help="Zero-spend read-only check of configured models and accounts")
    parser.add_argument("--force-action", type=str, help="Force a specific ActionType (e.g. PUBLISH_TEXT_POST, NO_ACTION)")
    parser.add_argument("--ask-operator", type=str, help="Send a direct Telegram question/inquiry to my human")
    parser.add_argument("--check-operator", action="store_true", help="Poll and reply to incoming Telegram messages from my human")
    parser.add_argument("--telegram-only", action="store_true",
                        help="Full-state run that only answers Telegram messages (and their orders); no autonomous Bluesky tick")
    parser.add_argument("--consolidate", action="store_true", help="Run nightly memory consolidation and private journal pass")
    parser.add_argument("--daily-summary", action="store_true", help="Generate and send Telegram check-in to my human")
    parser.add_argument("--preview", action="store_true", help="Paid provider preview in isolated state; never publish")
    parser.add_argument("--replay", type=str, help="Offline observation fixture JSON")
    parser.add_argument("--date", type=str, help="Target date for daily summary (YYYY-MM-DD)")
    parser.add_argument("--daemon", action="store_true",
                        help=worded("Stay on: answer Telegram at once and wake her at her own times (live; see deploy/README_VPS.md)"))
    args = parser.parse_args()
    if args.replay:
        os.environ["PERSONA_REPLAY_FILE"] = args.replay
        args.dry_run = True
    if args.preview:
        args.dry_run = True

    if args.status:
        return show_status(app_context=app_context) if app_context is not None else show_status()

    if args.preflight:
        return run_preflight(app_context=app_context) if app_context is not None else run_preflight()

    if args.check_operator:
        context = build_environment_context()
        print("\n[Checking inbound messages from operator...]")
        count = notifier.process_operator_inbox(context, dry_run=args.dry_run)
        print(f"Processed {count} new message(s) from my human.")
        return 0

    if args.consolidate:
        if app_context is not None:
            active_vault = app_context.vault
        else:
            from .vault import vault as active_vault
        if active_vault.enc_file.exists():
            if not active_vault.load_vault():
                print("[CRITICAL] Existing encrypted vault (vault.enc) could not be decrypted.")
                print("Stopping consolidation safely to prevent data loss.")
                return 1
        else:
            active_vault.load_vault()
        context = build_environment_context()
        from .consolidator import consolidator
        res = consolidator.consolidate(context, dry_run=args.dry_run, force=True)
        if not active_vault._load_failed:
            active_vault.save_vault()
        return 0 if res.get("status") in ("success", "already_consolidated") else 1

    if args.ask_operator:
        print(f"\n[Sending Telegram message to my human ({active_config.operator_telegram_handle})...]")
        success = notifier.ask_operator(args.ask_operator, context="Direct CLI request", dry_run=args.dry_run)
        if success:
            print("  Message sent / queued successfully.")
            return 0
        else:
            print("  Failed to deliver Telegram message.")
            return 1

    if args.daily_summary and not active_config.uses_bluesky:
        print("The daily summary is about Bluesky, and there is no account.")
        return 0
    if args.daily_summary:
        context = build_environment_context()
        now_home = home_now()

        if args.date:
            try:
                target_date = dt.date.fromisoformat(args.date)
            except Exception:
                print(f"[ERROR] Invalid date format: {args.date}. Expected YYYY-MM-DD.")
                return 1
            target_str = target_date.strftime("%Y-%m-%d")
            summary_data = active_memory.get_daily_activity_summary(target_date)
            is_catchup = target_date < now_home.date()
            print(f"\n[Generating Daily Summary for {target_str} ({'catchup' if is_catchup else 'interim'})...]")
            report_text, model = active_generator.generate_daily_report(summary_data, context, is_catchup=is_catchup)
            print(f"  Model: {model}\n\n{report_text}\n")
            sent = notifier.send_daily_summary(report_text, summary_data, dry_run=args.dry_run)
            if sent and not args.dry_run:
                active_memory.set_last_daily_report_date(target_str)
                print(f"  Delivered and recorded for {target_str}.")
            return 0

        # He asks for today's note himself; nothing sends one on its own.
        today_str = now_home.strftime("%Y-%m-%d")
        summary_data = active_memory.get_daily_activity_summary(now_home.date())
        print(f"\n[Generating Interim Daily Summary for {today_str} ({context.local_time_display})...]")
        report_text, model = active_generator.generate_daily_report(summary_data, context, is_catchup=False)
        print(f"  Model: {model}\n\n{report_text}\n")
        sent = notifier.send_daily_summary(report_text, summary_data, dry_run=args.dry_run)
        if sent and not args.dry_run:
            active_memory.set_last_daily_report_date(today_str)
            print(f"  Delivered and recorded for {today_str}.")
        return 0

    if args.telegram_only:
        return run_tick(dry_run=args.dry_run, telegram_only=True)

    if args.auto or args.dry_run or args.force_action:
        return run_tick(dry_run=args.dry_run, force_action=args.force_action)

    parser.print_help()
    return 1
