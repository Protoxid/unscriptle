"""One wakeup: what she sees, her one decision, carrying it out, and forced runs without a decision."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import pathlib
import time
from typing import TYPE_CHECKING, Any

from . import shutdown
from .bsky_client import bsky_client
from .budget_manager import budget_manager
from .candidates import (
    FEED_ACTIONS,
    NAMED_BY_HIM,
    ActionType,
    DecisionOutcome,
    candidate_uri,
    eligible_candidates,
    gather_candidates,
)
from .config import config
from .context_engine import home_now
from .generator import generator
from .memory_store import memory_store
from .notifier import notifier
from .persona import worded
from .social_actions import _EARLY_EXIT, _execute_action, _handle
from .tick_log import _has_consecutive_model_unavailable, log_tick

if TYPE_CHECKING:
    from .app_context import AppContext


def _replayed(is_dry, auth_ok) -> dict[str, Any]:
    """Recorded observations for an offline ``--replay`` run; empty otherwise."""
    path = os.environ.get("PERSONA_REPLAY_FILE")
    if auth_ok or not is_dry or not path:
        return {}
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def _waiting_for_her(is_dry, auth_ok):
    """(notifications, direct conversations)"""
    if auth_ok:
        return bsky_client.list_notifications(limit=30), bsky_client.list_convos(limit=10)
    seen = _replayed(is_dry, auth_ok)
    return seen.get("notifications", []), seen.get("dms", [])


def _feed(notifications, is_dry, auth_ok):
    if not auth_ok:
        return _replayed(is_dry, auth_ok).get("feed", [])
    feed_items = _discover(notifications, is_dry)
    if not is_dry:
        _remember_observations(feed_items)
    return feed_items


def _action_identity(action, target, context) -> str:
    """Stable name of one action on one target, so an interrupted delivery is never sent twice."""
    target = target or {}
    post = target.get("post") or target.get("notification") or {}
    previous = memory_store.get_recent_context().get("posts", [])
    return action.value + ":" + (
        target.get("last_message_id") or post.get("uri") or target.get("did")
        or (context.date_display + ":" + (previous[0].get("post_id", "") if previous else "start")))


def _discover(notifications, is_dry):
    """Her feed, including posts of new followers she has not looked at yet."""
    seen_recent = memory_store.recently_inspected_followers(days=7.0)
    follower_dids: list[str] = []
    for n in notifications:
        if n.get("reason") != "follow":
            continue
        author = n.get("author") or {}
        did = author.get("did", "")
        if not did or did in seen_recent or did in follower_dids:
            continue
        if (author.get("viewer") or {}).get("following"):
            continue
        follower_dids.append(did)
        if len(follower_dids) >= 2:
            break
    if follower_dids:
        feed_items = bsky_client.get_discovery_feed(limit=25, follower_dids=follower_dids)
        if not is_dry:
            memory_store.record_inspected_followers(follower_dids)
    else:
        feed_items = bsky_client.get_discovery_feed(limit=25)
    return feed_items


def _remember_observations(feed_items):
    from .continuity import ContinuityStore
    posts = [item.get("post", item) for item in feed_items[:10]]
    ContinuityStore().observe_posts(
        [(p["uri"], p["record"]["text"], p.get("author", {}).get("did", "")) for p in posts
         if p.get("uri") and p.get("record", {}).get("text")], config.observation_days)


def _wait_but_listen(seconds, context, sleep=time.sleep, clock=time.monotonic) -> bool:
    """Take her time, but answer him at once: checks Telegram every 15 seconds. True as soon as he wrote.

    A message she could not answer is tried once here and stays queued for the next run, so an outage
    cannot repeat paid calls for the rest of the wait.
    """
    until = clock() + seconds
    while (left := until - clock()) > 0 and not shutdown.requested():
        sleep(min(15, left))
        if shutdown.requested():
            break
        if notifier.process_operator_inbox(context, dry_run=False, actions_available=True) > 0 or notifier.has_waiting_message():
            return True
    return False


def _save_everything(*, app_context: AppContext | None = None):
    from .delivery import checkpoint
    if app_context is not None:
        active_vault = app_context.vault
    else:
        from .vault import vault as active_vault
    active_vault.save_vault()
    checkpoint()


def _mind_background(context, is_dry) -> None:
    """What happens whether or not she picks up her phone."""
    from .mind_state import COMPACT_STREAM_THRESHOLD, mind_store
    from .state_manager import state_manager
    now = home_now()
    missed_night = now.hour >= 5 and state_manager.get_state().last_consolidation_date != now.date().isoformat()
    if context.circadian_phase == "deep_night" or missed_night:
        from .consolidator import consolidator
        consolidator.consolidate(context, dry_run=is_dry)
    elif not is_dry and int(mind_store().load().get("stream_since_compact") or 0) >= COMPACT_STREAM_THRESHOLD:
        from .consolidator import consolidator
        consolidator.compact_memories(context, now.date().isoformat())
    if not is_dry:
        notifier.appraise_silence(context)
        from .unprompted import come_over_her
        come_over_her(context, state_manager, generator)


def _shown(cap) -> str:
    return str(cap) if math.isfinite(cap) else "no limit"


def _own_post_allowed(*, app_context: AppContext | None = None) -> bool:
    """The ceiling and the ten-minute guard against a double post, read fresh."""
    active_config = app_context.config if app_context is not None else config
    active_memory = app_context.memory_store if app_context is not None else memory_store
    return bool(active_config.allow_posts and active_memory.get_activity_counts_today()[0] < active_config.post_cap
                and active_memory.get_hours_since_last_post() * 60 >= 10)


def _mind_action_allowed(action: dict[str, Any]) -> bool:
    """Re-verify fresh daily caps, toggles, and like deduplication right before execution."""
    kind = action.get("type")
    if kind in ("post", "quote"):
        return _own_post_allowed()
    _, replies_today, dms_today, likes_today = memory_store.get_activity_counts_today()
    if kind == "reply":
        return bool(config.allow_replies and replies_today < config.reply_cap)
    if kind == "answer_dm":
        return bool(config.allow_dms and dms_today < config.dm_cap)
    if kind == "like":
        if not (config.allow_likes and likes_today < config.like_cap):
            return False
        post = (action["candidate"].target_data or {}).get("post") or {}
        uri = post.get("uri", "")
        recent_likes = {
            row.get("post_uri")
            for row in (memory_store.get_recent_context().get("likes") or [])
            if isinstance(row, dict)
        }
        return not uri or uri not in recent_likes
    if kind == "repost":
        return bool(config.allow_reposts)
    if kind == "follow":
        return bool(config.allow_follows)
    return True


def _mind_do(action, context, is_dry, auth_ok, executed_notes=None, order="") -> bool:
    """Carry out one chosen Bluesky action through the same drafting, review and delivery steps as always.

    ``order``: the delivery identity when he told her to do it. A post he named himself may be older than her feed goes.
    """
    candidate = action["candidate"]
    if not is_dry and not _mind_action_allowed(action):
        return False
    from .recency import candidate_recency
    target = candidate.target_data or {}
    if candidate_recency(candidate) != "recent" and not (order and target.get("source") == NAMED_BY_HIM):
        return False
    bsky_client.action_identity = order or _action_identity(candidate.action, target, context)
    outcome = DecisionOutcome(candidate.action, worded("He asked for it.") if order else worded("Her own decision."), target, candidate.intent)
    generator.last_discussion_status = "not_attempted"
    result = _execute_action(outcome, context, is_dry, auth_ok)
    if result is _EARLY_EXIT:  # already logged by the action itself
        return False
    executed, details = result
    log_tick({"ts": dt.datetime.now(dt.UTC).isoformat(), "local_time": context.local_time_display,
              "action": candidate.action.value, "reason": outcome.reason, "dry_run": is_dry, "executed": executed,
              "details": details, "budget": budget_manager.get_summary()})
    if executed and not is_dry and executed_notes is not None:
        kind = action.get("type")
        if kind == "answer_dm":
            executed_notes.append({"type": "answer_dm"})
        else:
            note_text = str((details or {}).get("text") or (details or {}).get("reply_text") or "").strip()[:200]
            executed_notes.append({"type": kind, **({"text": note_text} if note_text else {})})
    return bool(executed)


def _her_page(is_dry, auth_ok) -> dict:
    """Her page as it is now. When it cannot be read she simply does not look at it this time."""
    if is_dry or not auth_ok:
        return {}
    from .own_page import look
    try:
        return look(bsky_client)
    except Exception as exc:
        print(f"[Page] Not read this time: {type(exc).__name__}")
        return {}


def _run_her_page(action, context, executed_notes, order="") -> bool:
    """Carry out what she chose to do with her own page. A failure never stops the rest of her wakeup."""
    from .own_page import carry_out
    kind, page = action["type"], action["page"]
    bsky_client.action_identity = order
    try:
        executed = carry_out(kind, page, bsky_client, context)
    except Exception as exc:
        print(f"[Page] {kind} did not work: {type(exc).__name__}")
        executed = False
    log_tick({"ts": dt.datetime.now(dt.UTC).isoformat(), "local_time": context.local_time_display, "action": "PAGE_" + kind.upper(),
              "reason": worded("He asked for it.") if order else worded("Her own decision."), "dry_run": False, "executed": executed, "details": {}, "budget": budget_manager.get_summary()})
    if executed:
        text = " / ".join(str(page[k]) for k in ("name", "bio", "picture", "banner", "text", "handle") if page.get(k))[:200]
        executed_notes.append({"type": kind, **({"text": text} if text else {})})
    return executed


def _run_fanvue_post(action, context, executed_notes) -> bool:
    """Carry out a Mind-chosen Fanvue post from the local photo queue."""
    from .fanvue_queue import publish_chosen_post
    fv = action.get("fanvue") or {}
    try:
        res = publish_chosen_post(
            context,
            filename=fv.get("file"),
            photos=fv.get("photos", 1),
            scene_idea=fv.get("scene_idea") or "",
            text_only=bool(fv.get("text_only")),
            publish_at=fv.get("publish_at"),
            audience=fv.get("audience"),
            price_cents=fv.get("price"),
            impulse=action.get("impulse", ""),
            dry_run=False,
        )
        executed = res.get("status") == "posted"
    except Exception as exc:
        print(f"[Fanvue] Post failed: {type(exc).__name__}")
        res = {"status": "error"}
        executed = False
    log_tick({"ts": dt.datetime.now(dt.UTC).isoformat(), "local_time": context.local_time_display,
              "action": "PUBLISH_FANVUE_POST", "reason": worded("Her own decision."), "dry_run": False,
              "executed": executed, "details": {"status": res.get("status"), "file": res.get("file")},
              "budget": budget_manager.get_summary()})
    if executed:
        executed_notes.append({"type": "post_fanvue", "text": str(res.get("caption") or res.get("file") or "")[:200]})
    return executed


def _build_mind_limits(context, candidates: list, is_dry: bool, *, app_context: AppContext | None = None) -> dict:
    """Assemble capability limits, reading material, and optional Fanvue state for one mind decision."""
    from .reading import gather_reading
    active_config = app_context.config if app_context is not None else config
    active_budget = app_context.budget_manager if app_context is not None else budget_manager
    can_image = bool(active_config.allow_images and active_budget.can_generate_image()[0])
    can_own_post = _own_post_allowed(app_context=app_context) if app_context is not None else _own_post_allowed()
    limits = {
        "can_post": active_config.uses_bluesky and can_own_post,
        "can_photo": can_image,
        **({"posts_left_today": max(0, active_config.post_cap - context.posts_today)} if math.isfinite(active_config.post_cap) else {}),
        **({"replies_left_today": max(0, active_config.reply_cap - context.replies_today)} if math.isfinite(active_config.reply_cap) else {}),
        "reading": gather_reading([c.target_data for c in candidates if (c.target_data or {}).get("post")], include_web=not is_dry),
    }
    if active_config.uses_fanvue:
        from . import fanvue_queue
        fv_snap = fanvue_queue.mind_snapshot(include_live=not is_dry)
        limits["can_fanvue"] = bool(fv_snap["can_post"]) and context.circadian_phase != "deep_night"
        limits["fanvue_files"] = [p["file"] for p in fv_snap["upcoming_photos"]]
        limits["fanvue_snapshot"] = fv_snap
    return limits


def _filter_safe_actions(actions: list, decision: dict, safe: bool, *, app_context: AppContext | None = None) -> list:
    """Apply public and Fanvue privacy review filters to the chosen actions."""
    from . import mind
    active_generator = app_context.generator if app_context is not None else generator
    if not safe:
        # What she wanted to say may hint at something private: no own post, and replies are drafted without it.
        if any(a["type"] == "post" for a in actions):
            print(worded("[Mind] Her own post was left out: the review did not clear it."))
        actions = [a for a in actions if a["type"] not in ("post", "edit_profile")]
        for action in actions:
            if action["candidate"] is not None:
                action["candidate"].target_data.pop("idea", None)
    fv_words = mind._wants_to_say_fanvue(decision)
    if any(a["type"] == "post_fanvue" for a in actions) and fv_words and not active_generator.is_public_safe({"wants_to_say": fv_words}, allow_adult=True):
        print(worded("[Mind] Her Fanvue post was left out: the privacy review did not clear it."))
        actions = [a for a in actions if a["type"] != "post_fanvue"]
    return actions


def _execute_mind_actions(
    actions: list,
    context,
    is_dry: bool,
    auth_ok: bool,
    bond: dict,
    talked_to_him: bool,
    store,
    delay: float,
):
    """Wait naturally while listening for Telegram, then execute chosen actions."""
    import random
    if (
        (actions or bond["can_message_him"])
        and config.wakeup_max_delay_minutes > 0
        and _wait_but_listen(delay * 60 + random.uniform(5, 45), context)
    ):
        talked_to_him = True  # they are talking now, so her own message to him is moot
        store.wake()
        # What he said may change her plans: anything of her own to publish waits for the next decision.
        if any(a["type"] in ("post", "quote") for a in actions):
            print(worded("[Mind] Her own post waits: he wrote meanwhile."))
        actions = [a for a in actions if a["type"] not in ("post", "quote", "edit_profile", "post_fanvue")]
    # When Mind schedules both like and reply on the same notification, liking first must not mark it replied.
    replied_uris = {candidate_uri(a["candidate"]) for a in actions if a["type"] == "reply" and a.get("candidate") is not None}
    for action in actions:
        cand = action.get("candidate")
        if action["type"] == "like" and cand is not None and candidate_uri(cand) in replied_uris:
            (cand.target_data or {})["also_replying"] = True
    done, failed, just_did = [], [], []
    public_started = 0
    for action in actions:
        if shutdown.requested():  # what has begun is finished, nothing new starts; she decides anew next time
            store.wake()
            break
        if talked_to_him and action["type"] in ("post", "quote", "edit_profile", "post_fanvue"):
            continue
        if action["type"] != "message_him":
            if (
                public_started > 0
                and config.wakeup_max_delay_minutes > 0
                and _wait_but_listen(random.uniform(8, 25), context)
            ):
                # Brief natural pause between consecutive Bluesky actions while still listening for Telegram.
                talked_to_him = True
                store.wake()
                if action["type"] in ("post", "quote", "edit_profile", "post_fanvue"):
                    continue
            if shutdown.requested():
                store.wake()
                break
            public_started += 1
        if "fanvue" in action:
            (done if _run_fanvue_post(action, context, just_did) else failed).append(action["type"])
        elif "page" in action:
            (done if _run_her_page(action, context, just_did) else failed).append(action["type"])
        elif action["type"] != "message_him":
            (done if _mind_do(action, context, is_dry, auth_ok, executed_notes=just_did) else failed).append(action["type"])
    return done, failed, just_did, talked_to_him


def _record_mind_stream(store, context, moment: dict, done: list, failed: list, just_did: list, safe: bool, *, app_context: AppContext | None = None) -> None:
    """Record the finished wakeup moment, reflect, log budget usage, and persist state."""
    active_budget = app_context.budget_manager if app_context is not None else budget_manager
    did_details = [
        {k: v for k, v in item.items() if k in ("type", "text")}
        for item in just_did if isinstance(item, dict)
    ]
    store.add_stream({
        "local_time": context.local_time_display,
        "location": moment["location"][:120],
        "activity": moment["activity"][:240],
        "thought": str(moment.get("inner_thought") or "")[:300],
        "did": done,
        **({"in_short": str(moment["in_short"])[:120]} if moment.get("in_short") else {}),
        **{k: v for k, v in store.load()["right_now"].items() if k in ("with", "at_home")},
        **({"did_details": did_details[:6]} if did_details else {}),
        **({"did_not_go_through": failed} if failed else {}),
        **({"private": True} if not safe else {}),
    })
    from .continuity import reflect
    if not shutdown.requested():
        try:
            reflect(context)
        except Exception as exc:
            print(f"[Mind] Reflection skipped: {type(exc).__name__}")
    summary = active_budget.get_summary()
    print(f"[Budget] ${summary['daily_spend_usd']:.3f} / ${summary['daily_budget_usd']:.2f} today")
    _save_everything(app_context=app_context) if app_context is not None else _save_everything()


def _run_mind_tick(
    context,
    is_dry: bool,
    auth_ok: bool,
    talked_to_him: bool,
    *,
    app_context: AppContext | None = None,
) -> int:
    """One wakeup of one continuous life (the mind). His messages were already answered before this."""
    from . import mind
    from .mind_state import mind_store, parse_time
    from .operator_channel import OperatorChannel
    active_memory = app_context.memory_store if app_context is not None else memory_store
    active_generator = app_context.generator if app_context is not None else generator
    store = mind_store()
    _mind_background(context, is_dry)
    now = dt.datetime.now(dt.UTC)
    notifications, dms = _waiting_for_her(is_dry, auth_ok)
    waiting = mind.direct_uris(gather_candidates(context, notifications, dms, [])[0])
    if not talked_to_him and mind.should_stay_away(store.load(), context.circadian_phase, waiting, now):
        print(worded("[Mind] Her phone stays away for now."))
        if not is_dry:
            _save_everything(app_context=app_context) if app_context is not None else _save_everything()
        return 0

    feed_items = _feed(notifications, is_dry, auth_ok)
    candidates, feed_counts = gather_candidates(context, notifications, dms, feed_items)
    candidates, left_out = eligible_candidates(candidates, context)
    limits = _build_mind_limits(context, candidates, is_dry, app_context=app_context) if app_context is not None else _build_mind_limits(context, candidates, is_dry)
    news = [{"what": n.get("reason"), "by": _handle(n)} for n in notifications
            if not n.get("isRead") and n.get("reason") not in ("reply", "mention", "quote")][:8]
    if not is_dry:
        from .her_people import meanwhile
        meanwhile(context, store, active_generator)
    bond = notifier.bond_facts(just_talked=talked_to_him)
    picture, refs = mind.build_picture(context, store.load(), candidates, bond, limits, news, _her_page(is_dry, auth_ok))
    if not is_dry:
        active_memory.record_offered_candidates([candidate_uri(c) for c in candidates if c.action in FEED_ACTIONS])
    stream = store.load()["recent_stream"]
    last_wakeup = parse_time(stream[-1].get("at")) if stream and isinstance(stream[-1], dict) else None
    decision = mind.decide(picture)
    log_tick({"ts": now.isoformat(), "event": "discussion_selection", "dry_run": is_dry,
              "observed": {"notifications": len(notifications), "feed": len(feed_items)},
              "diagnostics": {"selection": "mind_decision" if decision else "model_unavailable", "feed": feed_counts, **left_out}})

    def look_again_later():
        print(worded("[Mind] No usable decision; nothing is done and she looks again in 30 minutes."))
        if not is_dry:
            store.set_phone(now + dt.timedelta(minutes=30), waiting)

    if not decision:
        look_again_later()
        if not is_dry:
            if _has_consecutive_model_unavailable(3):
                notifier.operational_alert("model_unavailable", dry_run=is_dry)
            _save_everything(app_context=app_context) if app_context is not None else _save_everything()
        return 0

    safe = False
    try:
        actions = mind.valid_actions(decision, refs, limits, bond)
        delay, next_check = mind.timing(decision, context.circadian_phase)
        if not is_dry:
            from .life import journal
            before = journal().changes()
            safe = mind.live(decision, context)
            changed = [c for c in journal().changes() if c not in before]
            if changed:
                notifier.tell_life_changes(changed)
    except Exception as exc:  # a misshapen answer must not end the run; saving still fails loudly below
        print(f"[Mind] The decision could not be used: {type(exc).__name__}")
        look_again_later()
        if not is_dry:
            _save_everything(app_context=app_context) if app_context is not None else _save_everything()
        return 0
    # Types and times only: these logs are public.
    print(f"[Mind] Decided: {', '.join(a['type'] for a in actions) or worded('nothing on her phone')}; next look in {next_check} min.")
    if is_dry:
        return 0
    actions = _filter_safe_actions(actions, decision, safe, app_context=app_context) if app_context is not None else _filter_safe_actions(actions, decision, safe)
    next_look, for_him = now + dt.timedelta(minutes=next_check), OperatorChannel().look_for_him_at()
    # The time she had set herself to look because of him came since her last wakeup: he is a reason to pick it up now.
    looked_for_him = bool(for_him and last_wakeup and last_wakeup < for_him <= now)
    if for_him and now < for_him < next_look:  # her private side wanted to look sooner because of him; only the time comes over
        next_look = for_him
    store.set_phone(next_look, waiting)
    _save_everything(app_context=app_context) if app_context is not None else _save_everything()

    done, failed, just_did, talked_to_him = _execute_mind_actions(actions, context, is_dry, auth_ok, bond, talked_to_him, store, delay)
    if bond["can_message_him"] and not talked_to_him and not shutdown.requested():
        thought = next((a for a in actions if a["type"] == "message_him"), None)
        if (thought or looked_for_him) and notifier.reach_out(
                context, decision["right_now"], thought["impulse"] if thought else "", just_did=just_did):
            done.append("message_him")
    if app_context is not None:
        _record_mind_stream(store, context, decision["right_now"], done, failed, just_did, safe, app_context=app_context)
    else:
        _record_mind_stream(store, context, decision["right_now"], done, failed, just_did, safe)
    return 0


def _run_forced_action(context, is_dry: bool, auth_ok: bool, action: ActionType) -> int:
    """Carry out exactly the one action the operator named; without a fitting target nothing is done."""
    outcome = DecisionOutcome(action, f"Manually forced via CLI: {action.value}", {})
    if action not in (ActionType.NO_ACTION, ActionType.PUBLISH_TEXT_POST, ActionType.PUBLISH_IMAGE_POST):
        notifications, dms = _waiting_for_her(is_dry, auth_ok)
        found, _ = gather_candidates(context, notifications, dms, _feed(notifications, is_dry, auth_ok))
        found, _ = eligible_candidates(found, context, hide_offered=False)
        from .candidates import is_notification_candidate
        if action == ActionType.BROWSE_AND_LIKE:
            match = next(
                (c for c in found if c.action == action and not is_notification_candidate(c)),
                None,
            )
        else:
            match = next((c for c in found if c.action == action), None)
        if match is None:
            outcome = DecisionOutcome(ActionType.NO_ACTION, f"No eligible target for the forced action {action.value}.", {})
        else:
            outcome.target_data, outcome.intent = match.target_data, match.intent
    print(f"\n[Forced] {action.value} -> {outcome.selected_action.value}")
    bsky_client.action_identity = _action_identity(outcome.selected_action, outcome.target_data, context)
    generator.last_discussion_status = "not_attempted"
    result = _execute_action(outcome, context, is_dry, auth_ok)
    executed = True  # an early exit was already logged by the action itself
    if result is not _EARLY_EXIT:
        executed, details = result
        log_tick({"ts": dt.datetime.now(dt.UTC).isoformat(), "local_time": context.local_time_display,
                  "action": outcome.selected_action.value, "reason": outcome.reason, "dry_run": is_dry, "executed": executed,
                  "details": details, "discussion_status": getattr(generator, "last_discussion_status", "not_attempted"),
                  "budget": budget_manager.get_summary()})
    if not is_dry:
        _save_everything()
    return 0 if executed else 1
