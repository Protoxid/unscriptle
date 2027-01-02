"""Carrying out one action on Bluesky: drafting, review, publishing and remembering it."""
from __future__ import annotations

import datetime as dt
import json
from typing import Any, Dict, Optional

from .persona import NAME, worded
from .bsky_client import bsky_client
from .budget_manager import budget_manager
from .candidates import ActionType
from .config import config
from .generator import generator
from .image_engine import image_engine
from .memory_store import memory_store
from .tick_log import log_tick


def _record_life(context, text, uri, kind):
    """Keep her fictional life consistent: what she published about her day becomes continuity."""
    try:
        from .life import journal
        journal().record(context.date_display, text, kind=kind, uri=uri)
    except Exception as exc:  # Continuity is best-effort; delivery already succeeded.
        print(f"[Life] Could not record post in life journal: {type(exc).__name__}")


def _own_idea(outcome) -> Dict[str, str]:
    """What she wanted to say, when her wakeup decision named it."""
    idea = outcome.target_data.get("idea")
    return {"idea": idea} if idea else {}


def _held_back(context, text, is_dry, *, direct=False, counterpart="") -> bool:
    """The fixed private-detail check, before a draft is logged (these logs are public) or a photo is paid for."""
    from .privacy_guard import screen
    ordered = str(getattr(bsky_client, "action_identity", "") or "").startswith("operator:")
    found = screen(text, direct=direct, ordered=ordered, dry_run=is_dry, counterpart=counterpart)
    if found:
        _log_abort(context, is_dry, "Held back: the draft contained something only private records know.", {"status": "held_back", "found": found})
    return bool(found)


THREAD_SEPARATOR = "\n---\n"


def _publish_thread(post_text):
    """Publish a post, plus up to two continuation replies when the draft is split with ---.

    Each part gets its own delivery identity so the outbox does not treat a continuation as a
    duplicate of the first post. If the run stops between parts, the first post stands alone.
    """
    parts = [p.strip() for p in post_text.split(THREAD_SEPARATOR) if p.strip()][:3]
    if not parts:
        return {}, []
    first = bsky_client.publish_text_post(parts[0])
    uris = [first.get("uri")] if first.get("uri") else []
    if not uris or len(parts) == 1:
        return first, uris
    base_identity = getattr(bsky_client, "action_identity", "")
    root = parent = first
    try:
        for number, part in enumerate(parts[1:], start=2):
            bsky_client.action_identity = f"{base_identity}:thread{number}"
            reply = bsky_client.publish_reply(part, parent.get("uri", ""), parent.get("cid", ""), root.get("uri", ""), root.get("cid", ""))
            if not reply.get("uri"):
                print(f"  [Thread] Part {number} not confirmed; leaving the thread as is.")
                break
            uris.append(reply["uri"])
            parent = reply
    finally:
        bsky_client.action_identity = base_identity
    return first, uris


def scene_note(scene) -> str:
    """One photo of a set in short, for the plan of the next: the same moment, so the same clothes."""
    note = str(scene.get("description") or "").strip()[:160]
    return f"{note} (wearing {scene['wearing']})" if note and scene.get("wearing") else note


def _generate_reviewed_photo(post_text, context, hint, index, total, is_dry, image_kind="unspecified",
                             aspect=None, earlier_scenes=(), *, counts_toward_limit: bool = True,
                             ordered: bool = False, purpose: str = "provider completion; estimated tariff",
                             record_history: bool = True, meta: Optional[Dict[str, Any]] = None,
                             gen=None, engine=None, budget=None):
    """Plan, generate and review one photo. Returns (bytes or None, alt_text, status)."""
    gen = gen or generator
    engine = engine or image_engine
    budget = budget or budget_manager
    if total == 1:
        photo_hint = hint
    else:
        prior = f"\nEarlier frame(s) in this same post: {' | '.join(earlier_scenes)}" if earlier_scenes else ""
        photo_hint = f"{hint or ''}{prior}\n(photo {index + 1} of {total}: a different angle, object or moment of the same scene)"
    scene_desc = gen.determine_image_scene(post_text, context, hint=photo_hint, image_kind=image_kind)
    scene = dict(getattr(gen, "last_scene", {}) or {})
    if meta is not None:
        meta["scene"] = scene
        meta["scene_desc"] = scene_desc or ""
    if ordered:
        print("[Operator] Private scene redacted.")
    else:
        print(f"  Photo plan {index + 1}/{total}: {'selfie' if scene.get('is_selfie') else 'pov'}, location={scene.get('location')}")
    if not scene_desc:
        return None, "", "image_scene_unavailable"
    from .privacy_guard import screen
    from .visual_identity import split_scene_scaffolding
    screened_text = "\n".join(
        [*split_scene_scaffolding(scene_desc), *(str(x) for x in (scene.get("place"), scene.get("expression"), scene.get("light")) if x)]
    )
    found = screen(screened_text, ordered=ordered, dry_run=is_dry)
    if found:
        if meta is not None:
            meta["found"] = found
        return None, "", "held_back"
    if not counts_toward_limit:
        can_img, img_reason = budget.can_generate_image(counts_toward_limit=False)
        if not can_img:
            if meta is not None:
                meta["error"] = img_reason
            return None, "", "image_budget_unavailable"
    reserve_kwargs = {"action_type": "image_generation", "provider": "kie.ai"}
    if not counts_toward_limit:
        reserve_kwargs["counts_toward_image_limit"] = False
    img_res_id = budget.reserve(config.image_price_usd, **reserve_kwargs)
    if not img_res_id:
        if meta is not None:
            meta["error"] = "the spending cap was reached while reserving the image cost"
        return None, "", "image_budget_unavailable"
    engine.reservation_id = img_res_id
    engine.budget_mgr = budget
    try:
        chosen_aspect = aspect or scene.get("aspect") or "3:4"
        img_bytes, _, err = engine.generate_image(
            scene_desc,
            aspect=chosen_aspect,
            is_selfie=scene.get("is_selfie", True if ordered else None),
            location=scene.get("location"),
            place=scene.get("place"),
            expression=scene.get("expression"),
            face_in_photo=scene.get("face_in_photo") is not False,
            light=scene.get("light"),
            dry_run=is_dry,
            record_history=record_history,
        )
        if not img_bytes:
            if meta is not None and err:
                meta["error"] = err
            if getattr(engine, "last_outcome", "uncertain") in {"not_sent", "rejected"}:
                budget.release(img_res_id)
            return None, "", "image_generation_failed"
        if is_dry:
            budget.release(img_res_id)
        else:
            budget.reconcile(img_res_id, config.image_price_usd, action_type="image_generation", details=purpose)
        if hasattr(engine, "last_face_in_photo") and not engine.last_face_in_photo and isinstance(getattr(gen, "last_scene", None), dict):
            gen.last_scene["face_in_photo"] = False
            gen.last_scene["expression"] = None
        if meta is not None:
            meta["generated"] = True
            meta["visual_entry"] = getattr(engine, "last_visual_entry", None)
        approved, alt_text = gen.review_image(img_bytes, post_text, scene_desc)
        if not approved and not is_dry:
            from . import diagnostics
            diagnostics.count("image_review_rejected")
        return (img_bytes, alt_text, "approved") if approved else (None, "", "image_review_rejected")
    finally:
        engine.reservation_id = None
        engine.budget_mgr = None


# Sentinel returned by an action executor when it has already logged the tick and the run must end with exit code 0.
_EARLY_EXIT = object()


def _log_abort(context, is_dry, reason, result_details):
    """Log a NO_ACTION tick for a safety/restraint abort."""
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    log_tick({
        "ts": now_iso,
        "local_time": context.local_time_display,
        "action": "NO_ACTION",
        "reason": reason,
        "dry_run": is_dry,
        "executed": True,
        "details": result_details,
        "budget": budget_manager.get_summary(),
    })


def _log_draft_unavailable(is_dry, status="draft_unavailable"):
    log_tick({"ts": dt.datetime.now(dt.timezone.utc).isoformat(), "action": "NO_ACTION", "executed": False, "status": status, "dry_run": is_dry})


def _execute_no_action(outcome, context, is_dry):
    print("\n[Outcome] NO_ACTION. Nothing is done on Bluesky.")
    return True, {"action": "NO_ACTION", "reason": outcome.reason}


def _execute_text_post(outcome, context, is_dry):
    executed = False
    result_details: Dict[str, Any] = {}
    print("\n[Generating Original Text Post...]")
    post_text, model_used = generator.generate_post(outcome.intent, context, topic_hint=outcome.target_data.get("topic_hint"),
                                                    post_kind=outcome.target_data.get("post_kind", "thought"),
                                                    allow_thread=bool(outcome.target_data.get("thread")))
    if _held_back(context, post_text, is_dry):
        return _EARLY_EXIT
    print(f"  Draft ({model_used}): \"{post_text}\"")

    if not post_text:
        _log_draft_unavailable(is_dry)
        return _EARLY_EXIT
    res, part_uris = _publish_thread(post_text)
    if res.get("uri"):
        print(f"  [SUCCESS] Published: {res.get('uri')}" + (f" (+{len(part_uris) - 1} thread replies)" if len(part_uris) > 1 else ""))
        if not is_dry:
            memory_store.record_recent_post(post_text, topic="general_thought", post_id=res.get("uri", ""))
            from .continuity import learn_interaction
            learn_interaction(res["uri"], "", post_text, "self")
            _record_life(context, post_text, res["uri"], "post")
        executed = True
        result_details = {"uri": res.get("uri"), "text": post_text, "model": model_used, "thread_parts": len(part_uris)}
    return executed, result_details


def _execute_image_post(outcome, context, is_dry):
    executed = False
    result_details: Dict[str, Any] = {}
    # The proposal step decides selfie vs first-person shot; anything else keeps the scene planner's choice.
    raw_kind = outcome.target_data.get("image_kind")
    image_kind = raw_kind if raw_kind in ("selfie", "pov") else "unspecified"
    topic_hint = outcome.target_data.get("topic_hint")
    seed = (topic_hint or outcome.intent or worded("a moment from her day")).strip()
    if _held_back(context, seed, is_dry):
        return _EARLY_EXIT
    # Photo-first flow: plan, generate, and inspect the delivered pixels before drafting the caption.
    # Occasionally a small photo dump; each extra photo needs its own image budget.
    try:
        wanted = max(1, min(int(outcome.target_data.get("photos") or 1), 3))
    except (TypeError, ValueError):
        wanted = 1
    photos, statuses, earlier_scenes, visual_entries, scenes = [], [], [], [], []
    first_is_selfie = False
    for index in range(wanted):
        if index and not budget_manager.can_generate_image()[0]:
            break
        frame_kind = "pov" if image_kind == "pov" else (image_kind if index == 0 else "unspecified")
        frame_meta: Dict[str, Any] = {}
        img_bytes, alt_text, status = _generate_reviewed_photo(
            seed, context, topic_hint, index, wanted, is_dry,
            image_kind=frame_kind, earlier_scenes=tuple(earlier_scenes),
            record_history=False, meta=frame_meta,
        )
        statuses.append(status)
        if status == "held_back":
            details = {"status": "held_back", **({"found": frame_meta["found"]} if frame_meta.get("found") else {})}
            _log_abort(context, is_dry, "Held back: the photo plan contained something only private records know.", details)
            return _EARLY_EXIT
        if img_bytes:
            last_scene = frame_meta.get("scene") or getattr(generator, "last_scene", {}) or {}
            if not photos:
                first_is_selfie = bool(last_scene.get("is_selfie"))
            if scene_note(last_scene):
                earlier_scenes.append(scene_note(last_scene))
            if frame_meta.get("visual_entry"):
                visual_entries.append(frame_meta["visual_entry"])
            photos.append((img_bytes, alt_text))
            scenes.append(last_scene)
        elif index == 0 and status == "image_scene_unavailable":
            _log_draft_unavailable(is_dry, status)
            return _EARLY_EXIT  # No justified scene, no fabricated fallback.
    if not photos:
        result_details = {"status": statuses[0] if statuses else "image_generation_failed", "request_id": getattr(image_engine, "last_task_id", "")}
        return executed, result_details
    seen_photos = "; ".join(a for _, a in photos if a) or "; ".join(earlier_scenes)
    post_text, model_used = generator.generate_post(
        outcome.intent, context, topic_hint=topic_hint, include_image=True,
        post_kind=outcome.target_data.get("post_kind", "moment"), image_kind=image_kind,
        photo_description=seen_photos or None,
    )
    if _held_back(context, post_text, is_dry):
        return _EARLY_EXIT
    print(f"  Caption Draft ({model_used}, {getattr(generator, 'last_discussion_status', '')}): \"{post_text}\"")
    if not post_text:
        _log_draft_unavailable(is_dry)
        return _EARLY_EXIT
    if len(photos) == 1:
        res = bsky_client.publish_image_post(post_text, photos[0][0], alt_text=photos[0][1])
    else:
        res = bsky_client.publish_image_post(post_text, [b for b, _ in photos], alt_text=[a for _, a in photos])
    executed = bool(res.get("uri"))
    if executed and not is_dry:
        for entry in visual_entries:
            image_engine.record_visual_entry(entry)
        from .mind_state import wore
        for scene in scenes:
            wore(scene, private=False)
        memory_store.record_recent_post(post_text, topic="image_post", post_id=res["uri"], has_image=True, is_selfie=first_is_selfie)
        from .continuity import learn_interaction
        learn_interaction(res["uri"], "", post_text, "self")
        _record_life(context, post_text, res["uri"], "selfie" if first_is_selfie else "photo")
    result_details = {"uri": res.get("uri"), "text": post_text, "alt_text": [a for _, a in photos],
                      "photos": len(photos), "photo_statuses": statuses,
                      "status": "delivered" if executed else "delivery_uncertain"}
    return executed, result_details


def _execute_reply_comment(outcome, context, is_dry, auth_ok):
    executed = False
    result_details: Dict[str, Any] = {}
    notif = outcome.target_data.get("notification", {})
    author_did = notif.get("author", {}).get("did", "")
    target_author = notif.get("author", {}).get("handle", "user")
    target_uri = notif.get("uri", "")
    target_cid = notif.get("cid", "")
    user_text = outcome.target_data.get("text", "")
    profile = outcome.target_data.get("profile") or memory_store.get_user_profile(target_author, did=author_did)

    print(f"\n[Processing Inbound Mention/Comment from @{target_author}...]")
    print(f"  User said: \"{user_text}\"")

    # 1. Pre-execution Safety: Check memory store
    if memory_store.has_replied_to_notification(target_uri) or memory_store.has_replied_to_post(target_uri):
        print(f"  [SAFETY ABORT] Target {target_uri} already marked as replied in memory. Preventing duplicate comment.")
        memory_store.mark_notification_handled(notif.get("uri", ""), target_post_uri=target_uri)
        if auth_ok:
            bsky_client.update_seen()
        result_details = {"status": "aborted_duplicate_comment", "target_uri": target_uri}
        _log_abort(context, is_dry, f"Safety abort: already replied to {target_author}'s comment ({target_uri}).", result_details)
        return _EARLY_EXIT

    # 2. Pre-execution Safety: Inspect live thread context
    thread_ctx = bsky_client.get_thread_context(target_uri)
    can_reply, block_reason = bsky_client.can_reply_to_thread(target_uri, thread_ctx)
    if not can_reply:
        print(f"  [SAFETY ABORT] {block_reason}. Preventing duplicate comment on same post.")
        memory_store.mark_notification_handled(notif.get("uri", ""), target_post_uri=target_uri)
        if auth_ok:
            bsky_client.update_seen()
        result_details = {"status": "aborted_thread_safety", "reason": block_reason, "target_uri": target_uri}
        _log_abort(context, is_dry, f"Safety abort: {block_reason}.", result_details)
        return _EARLY_EXIT

    # 3. Draft in-character reply
    reply_text, model_used = generator.generate_reply(
        target_author,
        user_text,
        thread_ctx,
        profile,
        context,
        intent=outcome.intent or "friendly_reply",
        **_own_idea(outcome),
    )
    if _held_back(context, reply_text, is_dry):
        if not is_dry and target_uri and memory_store.record_notification_attempt(target_uri) >= 2:
            memory_store.mark_notification_handled(notif.get("uri", ""), target_post_uri=target_uri)
        return _EARLY_EXIT
    print(f"  Draft Reply ({model_used}): \"{reply_text}\"")

    if not reply_text or model_used in ("failed", "fallback"):
        print(f"  [RESTRAINT ABORT] Could not formulate authentic contextual reply. Remaining silent.")
        status = getattr(generator, "last_discussion_status", "")
        should_retire = (status == "chosen_silence") or (
            not is_dry and bool(target_uri) and memory_store.record_notification_attempt(target_uri) >= 2
        )
        if should_retire:
            memory_store.mark_notification_handled(notif.get("uri", ""), target_post_uri=target_uri)
            if auth_ok:
                bsky_client.update_seen()
        result_details = {"status": "aborted_generation_failed", "discussion_status": status, "retired": should_retire, "target_uri": target_uri}
        _log_abort(context, is_dry, f"Restraint abort: could not formulate authentic contextual reply to {target_author}.", result_details)
        return _EARLY_EXIT

    # Resolve root & parent
    record = notif.get("record", {})
    reply_meta = record.get("reply", {})
    root_uri = reply_meta.get("root", {}).get("uri", target_uri) if reply_meta else target_uri
    root_cid = reply_meta.get("root", {}).get("cid", target_cid) if reply_meta else target_cid

    res = bsky_client.publish_reply(reply_text, target_uri, target_cid, root_uri, root_cid)
    if res.get("uri"):
        print(f"  [SUCCESS] Published Reply: {res.get('uri')}")
        if not is_dry:
            memory_store.clear_notification_attempt(target_uri)
        if not is_dry:
            if outcome.target_data.get("like_target", True) is not False:
                _like_along(outcome, target_uri, target_cid, target_author, user_text)
            memory_store.record_user_interaction(target_author, user_text, reply_text, "reply", did=notif.get("author", {}).get("did", ""))
            memory_store.record_recent_reply(
                target_handle=target_author,
                user_text=user_text,
                reply_text=reply_text,
                uri=res.get("uri", ""),
                target_uri=target_uri,
                root_uri=root_uri,
                notification_uri=notif.get("uri", "")
            )
            from .continuity import learn_interaction
            learn_interaction(res["uri"], user_text, reply_text, author_did or profile.did or target_author)
            _record_life(context, reply_text, res["uri"], "reply")
        executed = True
        result_details = {"reply_uri": res.get("uri"), "reply_text": reply_text}

    if auth_ok:
        bsky_client.update_seen()
    return executed, result_details


def _execute_dm(outcome, context, is_dry):
    from .vault import vault
    executed = False
    result_details: Dict[str, Any] = {}
    convo_id = outcome.target_data.get("convo_id", "")
    handle = outcome.target_data.get("handle", "user")
    profile = outcome.target_data.get("profile") or memory_store.get_user_profile(handle)
    last_msg_id = outcome.target_data.get("last_message_id", "")

    print("\n[Processing Direct Message Thread...]")  # no counterpart identifiers: Actions logs are public

    # 1. Pre-execution Safety: Verify message not already handled in memory
    if last_msg_id and memory_store.has_replied_to_dm(last_msg_id):
        print(f"  [SAFETY ABORT] Direct message {last_msg_id} already marked handled in memory. Preventing duplicate reply.")
        result_details = {"status": "aborted_duplicate_dm", "last_message_id": last_msg_id}
        _log_abort(context, is_dry, "Safety abort: already replied to direct message.", result_details)
        return _EARLY_EXIT

    raw_msgs = bsky_client.get_convo_messages(convo_id, limit=10) if convo_id else []
    if not raw_msgs:
        print("  [SAFETY ABORT] Direct message thread could not be loaded. Failing closed.")
        result_details = {"status": "aborted_dm_history_unavailable", "convo_id": convo_id}
        _log_abort(context, is_dry, "Safety abort: direct message history unavailable.", result_details)
        return _EARLY_EXIT

    # 2. Pre-execution Safety: Verify last message was not sent by the persona
    newest = raw_msgs[-1] if isinstance(raw_msgs, list) else {}
    newest_sender_did = newest.get("sender", {}).get("did", "")
    if bsky_client.did and newest_sender_did == bsky_client.did:
        print(f"  [SAFETY ABORT] Most recent message in convo {convo_id} was already sent by {NAME}. Preventing double response.")
        if last_msg_id and not is_dry:
            memory_store.mark_dm_handled(last_msg_id)
        result_details = {"status": "aborted_already_sent_by_self", "convo_id": convo_id}
        _log_abort(context, is_dry, "Safety abort: already sent last message in direct message thread.", result_details)
        return _EARLY_EXIT

    dm_history = []
    for m in raw_msgs:
        dm_history.append({
            "sender_handle": handle if m.get("sender", {}).get("did") != bsky_client.did else config.bsky_handle,
            "text": m.get("text", "")
        })

    reply_text, model_used = generator.generate_dm_reply(dm_history, profile, context)
    print(f"  Draft DM ({model_used}): [private message generated: {len(reply_text)} chars]")

    if not reply_text or model_used in ("failed", "fallback", "budget_exceeded"):
        print(f"  [RESTRAINT ABORT] Could not formulate authentic DM response. Remaining silent.")
        # Silence she chose closes the message; so do two failed drafts. An outage or an empty budget does not.
        status = getattr(generator, "last_discussion_status", "")
        outage = model_used == "budget_exceeded" or status in ("draft_unavailable", "review_unavailable")
        if last_msg_id and not is_dry and (status == "chosen_silence" or (
                not outage and memory_store.record_notification_attempt("dm:" + last_msg_id) >= 2)):
            memory_store.mark_dm_handled(last_msg_id)
        result_details = {"status": "aborted_generation_failed", "convo_id": convo_id}
        _log_abort(context, is_dry, "Restraint abort: could not formulate authentic DM response.", result_details)
        return _EARLY_EXIT

    counterpart = profile.did or handle
    if _held_back(context, reply_text, is_dry, direct=True, counterpart=counterpart):
        if last_msg_id and not is_dry and memory_store.record_notification_attempt("dm:" + last_msg_id) >= 2:
            memory_store.mark_dm_handled(last_msg_id)
        return _EARLY_EXIT

    bsky_client._dm_incoming_id = last_msg_id
    bsky_client._dm_counterpart = counterpart
    try:
        res = bsky_client.send_dm(convo_id, reply_text)
    finally:
        bsky_client._dm_incoming_id = ""
        bsky_client._dm_counterpart = ""
    is_delivered = False
    if res and (res.get("id") or res.get("simulated")):
        is_delivered = True

    if is_delivered:
        print("  [SUCCESS] Direct Message Sent")
        sent_msg_id = res.get("id") or last_msg_id
        if convo_id and (sent_msg_id or last_msg_id):
            bsky_client.mark_convo_read(convo_id, sent_msg_id or last_msg_id)
        if not is_dry:
            if last_msg_id:
                memory_store.mark_dm_handled(last_msg_id)
            if sent_msg_id:
                memory_store.mark_dm_handled(sent_msg_id)
            memory_store.record_user_interaction(handle, "[private direct message]", "[private direct message reply]", "dm", did=profile.did)
            vault.append_private_dm(convo_id, handle, dm_history[-1]["text"] if dm_history else "", reply_text)
            from .continuity import learn_interaction
            learn_interaction(last_msg_id or sent_msg_id, dm_history[-1]["text"] if dm_history else "", reply_text,
                              profile.did or handle, scope="private:" + (profile.did or handle))
        executed = True
        result_details = {"dm_sent": True, "to": handle, "char_count": len(reply_text)}
    else:
        print("  [ERROR] DM delivery failed or uncertain. Leaving message unhandled for next tick.")
        executed = False
        result_details = {"dm_sent": False, "to": handle, "error": "delivery_failed_or_uncertain"}
    return executed, result_details


def _execute_like(outcome, context, is_dry):
    post = outcome.target_data.get("post", {})
    post_uri = post.get("uri", "")
    post_cid = post.get("cid", "")
    author = post.get("author", {}).get("handle", "")
    print(f"\n[Liking Feed Post from @{author}...]")
    if not is_dry:
        res = bsky_client.like_post(post_uri, post_cid)
        if res.get("uri"):
            memory_store.record_recent_like(post_uri, author)
            if outcome.target_data.get("notification") and post_uri and not outcome.target_data.get("also_replying"):
                memory_store.mark_notification_handled(post_uri, target_post_uri=post_uri)
        print("  [SUCCESS] Like confirmed." if res.get("uri") else "  [ERROR] Like not confirmed.")
    else:
        print(f"  [DRY-RUN] Would like post: {post_uri}")
    executed = is_dry or bool(res.get("uri"))
    return executed, {"liked_post": post_uri, "status": "delivered" if executed else "delivery_uncertain"}


def _like_along(outcome, uri, cid, author, text) -> None:
    """The like she leaves with a reply, within the same limits as any other like and never for an instruction override."""
    from .validator import ContentValidator
    if outcome.target_data.get("instruction_override_attempt") or ContentValidator.detect_prompt_injection(text)[0]:
        return
    if not config.allow_likes or memory_store.get_activity_counts_today()[3] >= config.like_cap:
        return
    if any(isinstance(row, dict) and row.get("post_uri") == uri for row in memory_store.get_recent_context().get("likes") or []):
        return
    liked = bsky_client.like_post(uri, cid)
    if isinstance(liked, dict) and liked.get("uri"):
        memory_store.record_recent_like(uri, author)


def _execute_browse_reply(outcome, context, is_dry):
    executed = False
    result_details: Dict[str, Any] = {}
    post = outcome.target_data.get("post", {})
    target_author = post.get("author", {}).get("handle", "user")
    author_did = post.get("author", {}).get("did", "")
    target_uri = post.get("uri", "")
    target_cid = post.get("cid", "")
    user_text = post.get("record", {}).get("text", "")
    profile = memory_store.get_user_profile(target_author, did=author_did)

    print(f"\n[Thoughtfully Replying to Feed Post by @{target_author}...]")
    print(f"  Post said: \"{user_text}\"")

    # 1. Pre-execution Safety: Check memory store
    if memory_store.has_replied_to_post(target_uri):
        print(f"  [SAFETY ABORT] Feed post {target_uri} already replied to in memory. Preventing duplicate comment.")
        result_details = {"status": "aborted_duplicate_feed_reply", "target_uri": target_uri}
        _log_abort(context, is_dry, f"Safety abort: already replied to feed post ({target_uri}).", result_details)
        return _EARLY_EXIT

    # 2. Pre-execution Safety: Inspect live thread context
    thread_ctx = bsky_client.get_thread_context(target_uri)
    can_reply, block_reason = bsky_client.can_reply_to_thread(target_uri, thread_ctx)
    if not can_reply:
        print(f"  [SAFETY ABORT] {block_reason}. Aborting feed reply.")
        memory_store.mark_notification_handled(target_uri, target_post_uri=target_uri)
        result_details = {"status": "aborted_thread_safety", "reason": block_reason, "target_uri": target_uri}
        _log_abort(context, is_dry, f"Safety abort: {block_reason}.", result_details)
        return _EARLY_EXIT

    reply_text, model_used = generator.generate_reply(target_author, user_text, thread_ctx, profile, context, **_own_idea(outcome))
    if _held_back(context, reply_text, is_dry):
        return _EARLY_EXIT
    print(f"  Draft Reply ({model_used}): \"{reply_text}\"")

    if not reply_text or model_used in ("failed", "fallback"):
        print(f"  [RESTRAINT ABORT] Could not formulate authentic contextual reply to feed. Remaining silent.")
        result_details = {"status": "aborted_generation_failed", "target_uri": target_uri}
        _log_abort(context, is_dry, f"Restraint abort: could not formulate authentic contextual reply to @{target_author}'s post.", result_details)
        return _EARLY_EXIT

    record = post.get("record", {})
    reply_meta = record.get("reply", {})
    root_uri = reply_meta.get("root", {}).get("uri", target_uri) if reply_meta else target_uri
    root_cid = reply_meta.get("root", {}).get("cid", target_cid) if reply_meta else target_cid

    res = bsky_client.publish_reply(reply_text, target_uri, target_cid, root_uri, root_cid)
    if res.get("uri"):
        print(f"  [SUCCESS] Published Feed Reply: {res.get('uri')}")
        if not is_dry:
            if outcome.target_data.get("like_target") is True:
                _like_along(outcome, target_uri, target_cid, target_author, user_text)
            memory_store.record_user_interaction(target_author, user_text, reply_text, "reply", did=post.get("author", {}).get("did", ""))
            memory_store.record_recent_reply(
                target_handle=target_author,
                user_text=user_text,
                reply_text=reply_text,
                uri=res.get("uri", ""),
                target_uri=target_uri,
                root_uri=root_uri,
                notification_uri=target_uri
            )
            from .continuity import learn_interaction
            learn_interaction(res["uri"], user_text, reply_text, author_did or profile.did or target_author)
            _record_life(context, reply_text, res["uri"], "reply")
        executed = True
        result_details = {"reply_uri": res.get("uri"), "reply_text": reply_text}
    return executed, result_details


def _execute_quote(outcome, context, is_dry):
    executed = False
    result_details: Dict[str, Any] = {}
    post = outcome.target_data.get("post", {})
    target_author = post.get("author", {}).get("handle", "user")
    target_uri = post.get("uri", "")
    target_cid = post.get("cid", "")
    user_text = post.get("record", {}).get("text", "")
    print(f"\n[Quote-Posting Thought by @{target_author}...]")
    print(f"  Quoted Post: \"{user_text}\"")

    post_media_urls = bsky_client.extract_image_urls(post)
    if not post_media_urls and bsky_client.has_attached_images(post) and target_uri:
        quote_ctx = bsky_client.get_thread_context(target_uri, depth=0)
        post_media_urls = (quote_ctx.get("current") or {}).get("media_urls", [])
    linked_material = json.dumps({
        "links": [f.get("uri") for facet in post.get("record", {}).get("facets", [])
                  for f in facet.get("features", []) if f.get("$type") == "app.bsky.richtext.facet#link"],
        "media_present_not_inspected": bool(post.get("embed") and not post_media_urls),
        "media_alt_texts": bsky_client.extract_image_alt_texts(post),
    })
    quote_comment, model_used = generator.generate_quote_post(
        target_author, user_text, context, source_context=linked_material, media_urls=post_media_urls, **_own_idea(outcome)
    )
    if _held_back(context, quote_comment, is_dry):
        return _EARLY_EXIT
    print(f"  Draft Quote ({model_used}): \"{quote_comment}\"")

    if not quote_comment or model_used in ("failed", "fallback"):
        print(f"  [RESTRAINT ABORT] Could not formulate authentic quote commentary. Remaining silent.")
        result_details = {"status": "aborted_generation_failed", "target_uri": target_uri}
        _log_abort(context, is_dry, f"Restraint abort: could not formulate authentic quote commentary on @{target_author}.", result_details)
        return _EARLY_EXIT

    res = bsky_client.quote_post(quote_comment, target_uri, target_cid)
    if res.get("uri"):
        print(f"  [SUCCESS] Published Quote Post: {res.get('uri')}")
        if not is_dry:
            memory_store.record_recent_post(quote_comment, topic="quote_post", post_id=res.get("uri", ""))
            author_did = post.get("author", {}).get("did", "")
            memory_store.record_user_interaction(target_author, user_text, quote_comment, "quote", did=author_did)
            notif_uri = (outcome.target_data.get("notification") or {}).get("uri", "")
            memory_store.mark_notification_handled(notif_uri, target_post_uri=target_uri)
            from .continuity import learn_interaction
            learn_interaction(res["uri"], user_text, quote_comment, author_did or target_author)
            _record_life(context, quote_comment, res["uri"], "quote")
        executed = True
        result_details = {"uri": res.get("uri"), "text": quote_comment, "target_uri": target_uri}
    return executed, result_details


def _execute_repost(outcome, context, is_dry):
    post = outcome.target_data.get("post", {})
    post_uri = post.get("uri", "")
    post_cid = post.get("cid", "")
    author = post.get("author", {}).get("handle", "")
    print(f"\n[Reposting Post by @{author}...]")
    if not is_dry:
        res = bsky_client.repost(post_uri, post_cid)
        print("  [SUCCESS] Repost confirmed." if res.get("uri") else "  [ERROR] Repost not confirmed.")
    else:
        print(f"  [DRY-RUN] Would repost: {post_uri}")
    executed = is_dry or bool(res.get("uri"))
    return executed, {"reposted_post": post_uri}


def _execute_follow(outcome, context, is_dry):
    subject_did = outcome.target_data.get("did", "")
    handle = outcome.target_data.get("handle", "")
    print(f"\n[Following User @{handle} ({subject_did})...]")
    if not is_dry:
        res = bsky_client.follow(subject_did)
        print("  [SUCCESS] Follow confirmed." if res.get("uri") else "  [ERROR] Follow not confirmed.")
    else:
        print(f"  [DRY-RUN] Would follow: @{handle}")
    executed = is_dry or bool(res.get("uri"))
    return executed, {"followed_did": subject_did}


def _execute_action(outcome, context, is_dry, auth_ok):
    """Dispatch the selected action. Returns (executed, result_details) or _EARLY_EXIT."""
    action = outcome.selected_action
    if action == ActionType.NO_ACTION:
        return _execute_no_action(outcome, context, is_dry)
    if action == ActionType.PUBLISH_TEXT_POST:
        return _execute_text_post(outcome, context, is_dry)
    if action == ActionType.PUBLISH_IMAGE_POST:
        return _execute_image_post(outcome, context, is_dry)
    if action in (ActionType.REPLY_COMMENT, ActionType.ANSWER_MENTION):
        return _execute_reply_comment(outcome, context, is_dry, auth_ok)
    if action == ActionType.ANSWER_DM:
        return _execute_dm(outcome, context, is_dry)
    if action == ActionType.BROWSE_AND_LIKE:
        return _execute_like(outcome, context, is_dry)
    if action == ActionType.BROWSE_AND_REPLY:
        return _execute_browse_reply(outcome, context, is_dry)
    if action == ActionType.QUOTE_POST:
        return _execute_quote(outcome, context, is_dry)
    if action == ActionType.REPOST:
        return _execute_repost(outcome, context, is_dry)
    if action == ActionType.FOLLOW:
        return _execute_follow(outcome, context, is_dry)
    return False, {}


def _handle(item) -> str:
    post = item.get("post", item) if isinstance(item, dict) else {}
    return str(((post or {}).get("author") or {}).get("handle") or "")
