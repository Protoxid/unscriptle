"""What she could do right now: the options found in what she sees, and which of them are still open.

Nothing here decides or ranks by merit. the mind (agent/mind.py) chooses; an operator's forced action names its own.
"""

from __future__ import annotations

import datetime as dt
import enum
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .config import config
from .context_engine import EnvironmentContext
from .persona import worded
from .validator import ContentValidator


class ActionType(enum.Enum):
    NO_ACTION = "NO_ACTION"
    REPLY_COMMENT = "REPLY_COMMENT"
    ANSWER_MENTION = "ANSWER_MENTION"
    ANSWER_DM = "ANSWER_DM"
    BROWSE_AND_LIKE = "BROWSE_AND_LIKE"
    BROWSE_AND_REPLY = "BROWSE_AND_REPLY"
    QUOTE_POST = "QUOTE_POST"
    REPOST = "REPOST"
    FOLLOW = "FOLLOW"
    PUBLISH_TEXT_POST = "PUBLISH_TEXT_POST"
    PUBLISH_IMAGE_POST = "PUBLISH_IMAGE_POST"


FEED_ACTIONS = {ActionType.BROWSE_AND_REPLY, ActionType.BROWSE_AND_LIKE, ActionType.QUOTE_POST,
                ActionType.REPOST, ActionType.FOLLOW}
OFFERED_MEMORY_HOURS = 6.0
MAX_WAITING_DMS = 3
MAX_WAITING_NOTIFICATIONS = 5
MAX_FEED_POSTS = 10
NAMED_BY_HIM = worded("named by him")  # the source of what he pointed at in an order


@dataclass
class ActionCandidate:
    action: ActionType
    reason: str = ""
    target_data: dict[str, Any] = field(default_factory=dict)
    intent: str = ""


@dataclass
class DecisionOutcome:
    """One action to carry out."""
    selected_action: ActionType
    reason: str
    target_data: dict[str, Any]
    intent: str = ""


def waits_for_answer(convo: dict[str, Any], my_did: str, handled: bool) -> bool:
    """Whether the last message of a conversation is theirs and still open.

    Opening the chat in the Bluesky app marks it read, so a read message counts too, for as long as
    posts count as recent. Unread ones have no age limit.
    """
    last = convo.get("lastMessage") or {}
    if last.get("$type") == "chat.bsky.convo.defs#deletedMessageView" or not str(last.get("text") or "").strip():
        return False
    sender = (last.get("sender") or {}).get("did", "")
    if handled or (my_did and sender == my_did):
        return False
    if (convo.get("unreadCount") or 0) > 0:
        return True
    from .recency import post_recency
    return bool(my_did and sender and post_recency({"record": {"createdAt": last.get("sentAt")}}) == "recent")


def gather_candidates(context: EnvironmentContext, notifications: list[dict[str, Any]], dms: list[dict[str, Any]],
                      feed_items: list[dict[str, Any]]) -> tuple[list[ActionCandidate], dict[str, Any]]:
    """(options, feed counts). People talking to her come first, then posts of people she knows, then the rest of her feed."""
    feed, diagnostics = _from_feed(context, feed_items)
    return _from_dms(dms) + _from_notifications(notifications) + feed, diagnostics


def _my_handle() -> str:
    return (config.bsky_handle or "").lower().lstrip("@")


def _from_dms(dms) -> list[ActionCandidate]:
    from .bsky_client import bsky_client
    from .memory_store import memory_store
    found: list[ActionCandidate] = []
    if not config.allow_dms:
        return found
    my_did = bsky_client.did
    for dm in dms or []:
        if len(found) >= MAX_WAITING_DMS:
            break
        convo_id = dm.get("id")
        last = dm.get("lastMessage") or {}
        last_id = last.get("id", "")
        if not convo_id or not waits_for_answer(dm, my_did, bool(last_id) and memory_store.has_replied_to_dm(last_id)):
            continue
        other = next((m for m in dm.get("members", []) if (m.get("handle") or "").lower().lstrip("@") != _my_handle()
                      and (not my_did or m.get("did") != my_did)), {})
        handle, did = other.get("handle", "user"), other.get("did", "")
        profile = memory_store.get_user_profile(handle, did=did)
        profile.did = did or profile.did
        injection, _ = ContentValidator.detect_prompt_injection(last.get("text", ""))
        target = {"convo_id": convo_id, "handle": handle, "profile": profile, "last_message_id": last_id, "sent_at": last.get("sentAt")}
        if injection:
            target["instruction_override_attempt"] = True
        found.append(ActionCandidate(ActionType.ANSWER_DM, f"Unanswered private message from @{handle}.", target,
                                     "dry_boundary_or_silence" if injection else "warm_personal_reply"))
    return found


def _from_notifications(notifications) -> list[ActionCandidate]:
    """Unanswered replies, mentions and quotes, each followed by the option to follow its author.

    Attempts to instruct her stay possible to answer dryly or ignore, but come last and are never liked or followed.
    """
    from .memory_store import memory_store
    honest: list[ActionCandidate] = []
    attempts: list[ActionCandidate] = []
    follow_offered = set()
    if not config.allow_replies:
        return honest
    count = 0
    for notif in (notifications or [])[:20]:
        if count >= MAX_WAITING_NOTIFICATIONS:
            break
        reason, uri = notif.get("reason"), notif.get("uri", "")
        if reason not in ("reply", "mention", "quote"):
            continue
        if uri and (memory_store.has_replied_to_notification(uri) or memory_store.has_replied_to_post(uri)):
            continue
        author = notif.get("author", {})
        handle, did = (author.get("handle") or "").lower().lstrip("@"), author.get("did", "")
        text = notif.get("record", {}).get("text", "")
        if handle == _my_handle() or not text.strip():
            continue
        count += 1
        injection, _ = ContentValidator.detect_prompt_injection(text)
        target = {"notification": notif, "profile": memory_store.get_user_profile(author.get("handle", ""), did=did), "text": text,
                  "notification_reason": reason, "source": f"notification:{reason}"}
        if injection:
            target.update(instruction_override_attempt=True, like_target=False)
        intent = "dry_boundary_or_silence" if injection else {
            "reply": "acknowledge_and_converse", "quote": "respond_to_quote"}.get(reason, "evaluate_mention_and_react")
        action = ActionType.ANSWER_MENTION if reason == "mention" else ActionType.REPLY_COMMENT
        (attempts if injection else honest).append(ActionCandidate(
            action, f"{reason.capitalize()} from @{author.get('handle')}: \"{text[:40]}...\"", target, intent))
        if not injection and config.allow_likes and uri:
            honest.append(ActionCandidate(
                ActionType.BROWSE_AND_LIKE,
                f"Quietly like {reason} from @{author.get('handle')}.",
                {"post": notif, "notification": notif, "source": f"notification:{reason}"},
            ))
        if not injection and config.allow_follows and did and did not in follow_offered and not (author.get("viewer") or {}).get("following"):
            follow_offered.add(did)
            honest.append(ActionCandidate(ActionType.FOLLOW, f"Consider following @{author.get('handle')} after {reason} interaction.",
                                          {"did": did, "handle": handle, "post": notif, "source": f"notification:{reason}"}))
    return honest + attempts


def _filter_category(filter_reason) -> str:
    """Category only (keyword, account filter or language family), never the post text."""
    reason = str(filter_reason)
    keyword = re.search(r"negative keyword: '([^']+)'", reason)
    if keyword:
        return "keyword:" + keyword.group(1)
    lowered = reason.lower()
    return ("account" if "account filter" in lowered else "language" if "language" in lowered
            else "injection" if "inject" in lowered else "other")


def _from_feed(context, feed_items) -> tuple[list[ActionCandidate], dict[str, Any]]:
    from .memory_store import memory_store
    diagnostics: dict[str, Any] = {"observed": len(feed_items or []), "eligible": 0, "filtered": 0, "already_replied": 0}
    others: list[ActionCandidate] = []
    for item in feed_items or []:
        if diagnostics["eligible"] >= MAX_FEED_POSTS:
            break
        post = item.get("post", item) if isinstance(item, dict) else {}
        if not isinstance(post, dict) or not post.get("uri"):
            continue
        uri, author = post["uri"], post.get("author", {})
        handle, did = (author.get("handle") or "").lower().lstrip("@"), author.get("did", "")
        record = post.get("record", {}) if isinstance(post.get("record", {}), dict) else {}
        text = record.get("text", "")
        if handle == _my_handle() or not text or not text.strip():
            continue
        eligible, filter_reason = ContentValidator.filter_feed_post(
            text, handle, langs=record.get("langs", []), author_bio=author.get("description", "") or "",
            author_name=author.get("displayName", "") or "")
        if not eligible:
            diagnostics["filtered"] += 1
            reasons = diagnostics.setdefault("filter_reasons", {})
            category = _filter_category(filter_reason)
            reasons[category] = reasons.get(category, 0) + 1
            continue
        diagnostics["eligible"] += 1
        replied = memory_store.has_replied_to_post(uri)
        if replied:
            diagnostics["already_replied"] += 1
        cooling_down = memory_store.has_replied_to_author_recently(handle, hours=48.0)
        if cooling_down:
            diagnostics["author_cooldown"] = diagnostics.get("author_cooldown", 0) + 1
        source = item.get("source", "feed")
        shown = author.get("handle")

        def option(action, reason, intent="", _post=post, _source=source, **extra):
            return ActionCandidate(action, reason, {**extra, "post": _post, "source": _source}, intent)

        options = []
        viewer = post.get("viewer") or {}
        if config.allow_replies and context.replies_today < config.reply_cap and not replied and not cooling_down and not viewer.get("replyDisabled"):
            options.append(option(ActionType.BROWSE_AND_REPLY, f"Thoughtful reply to post by @{shown}: \"{text[:40]}...\"", "add_perspective"))
        if config.allow_follows and did and not author.get("viewer", {}).get("following"):
            options.append(option(ActionType.FOLLOW, "Consider following this public author if their work is worth returning to.",
                                  did=did, handle=handle))
        if config.allow_posts and context.posts_today < config.post_cap and not replied and len(text.strip()) >= 30:
            options.append(option(ActionType.QUOTE_POST, f"Quote-post thought by @{shown}: \"{text[:40]}...\"", "quote_with_perspective"))
        if config.allow_reposts:
            options.append(option(ActionType.REPOST, f"Quietly repost post by @{shown}."))
        if config.allow_likes and context.likes_today < config.like_cap:
            options.append(option(ActionType.BROWSE_AND_LIKE, f"Quietly like post by @{shown} during feed browsing."))
        others.extend(options)
    return others, diagnostics


def candidate_uri(candidate: ActionCandidate) -> str:
    data = candidate.target_data or {}
    return ((data.get("post") or data.get("notification") or {}).get("uri")) or ""


def is_notification_candidate(candidate) -> bool:
    """True when this candidate came from a direct notification rather than a timeline/discovery feed."""
    return str((getattr(candidate, "target_data", None) or {}).get("source") or "").startswith("notification:")


def eligible_candidates(candidates: list[ActionCandidate], context, *, hide_offered: bool = True
                        ) -> tuple[list[ActionCandidate], dict[str, Any]]:
    """(options still open, how many were left out and why): not completed, recent, within the caps and not just shown."""
    from .delivery import exclude_completed_candidates
    from .memory_store import memory_store
    from .recency import candidate_recency
    from .runtime import MODE
    likes = memory_store.get_recent_context().get("likes") or []
    rows = exclude_completed_candidates(candidates, [row.get("post_uri") for row in likes if isinstance(row, dict)])
    excluded: dict[str, Any] = {"closed_social_candidates_removed": len(candidates) - len(rows)}
    dated = [(c, candidate_recency(c)) for c in rows]
    excluded["recency_exclusions"] = dict(Counter(status for _, status in dated if status != "recent"))
    reply_actions = {ActionType.REPLY_COMMENT, ActionType.ANSWER_MENTION, ActionType.BROWSE_AND_REPLY}
    rows = [c for c, status in dated if status == "recent"
            and not (c.action == ActionType.QUOTE_POST and context.posts_today >= config.post_cap)
            and not (c.action in reply_actions and context.replies_today >= config.reply_cap)
            and not (c.action == ActionType.ANSWER_DM and context.dms_today >= config.dm_cap)
            and not (c.action == ActionType.BROWSE_AND_LIKE and context.likes_today >= config.like_cap)]
    # Feed posts she was shown recently are not shown again. Direct notifications and DMs are never hidden here.
    offered = memory_store.recently_offered(OFFERED_MEMORY_HOURS) if hide_offered and MODE.get() != "offline" else set()
    kept = [
        c for c in rows
        if not (
            c.action in FEED_ACTIONS
            and not is_notification_candidate(c)
            and candidate_uri(c) in offered
        )
    ]
    excluded["offered_excluded"] = len(rows) - len(kept)
    return kept, excluded


def _relative_age(created_at):
    from .context_engine import parse_utc
    created = parse_utc(created_at, allow_naive=False)
    if created is None:
        return ""
    try:
        seconds = (dt.datetime.now(dt.UTC) - created).total_seconds()
        if seconds < 0:
            return ""
        minutes = int(seconds // 60)
        if minutes < 60:
            return f"{max(1, minutes)}m ago"
        hours = seconds / 3600.0
        if hours < 24:
            return f"{hours:.1f}h ago"
        return f"{int(hours // 24)}d ago"
    except (ValueError, TypeError, OverflowError):
        return ""


def read_threads(candidates):
    """The conversations around at most four posts."""
    from .bsky_client import bsky_client
    from .runtime import MODE
    threads = {}
    # At most four unique thread lookups; direct conversations first. No social writes.
    direct = {ActionType.REPLY_COMMENT, ActionType.ANSWER_MENTION}
    ordered = sorted(candidates, key=lambda c: c.action not in direct)
    if MODE.get() != "offline":
        for candidate in ordered:
            data = candidate.target_data or {}
            post = data.get("post") or data.get("notification") or {}
            uri = post.get("uri")
            is_quote_notif = data.get("notification_reason") == "quote"
            if not uri or uri in threads or (not post.get("record", {}).get("reply") and not is_quote_notif):
                continue
            if len(threads) >= 4:
                break
            ctx = bsky_client.get_thread_context(uri)
            full_chain = ctx.get("chain", [])
            selected_chain = ([full_chain[0]] + full_chain[-5:]) if len(full_chain) > 6 else list(full_chain)
            my_handle = (config.bsky_handle or "").lower().lstrip("@")
            my_turns = sum(1 for p in full_chain if (p.get("author") or "").lower().lstrip("@") == my_handle)
            threads[uri] = {
                "chain": [
                    {
                        "author": p.get("author"),
                        "text": p.get("text", "")[:1200],
                        "media_alt_texts": p.get("media_alt_texts", []),
                        "has_images": bool(p.get("media_urls")),
                    }
                    for p in selected_chain
                ],
                "my_turns_in_thread": my_turns,
                "sibling_replies": ctx.get("sibling_replies", [])[:2],
                "current": ctx.get("current") or {},
            }
    return threads


def post_cards(candidates, store, threads):
    """What she sees of each post: ({ref: card}, {post uri or idx:N: ref}, what she knows about the authors)."""
    from .bsky_client import bsky_client
    from .memory_store import memory_store
    posts_by_ref, post_refs, public_memories = {}, {}, {}
    seen_authors = set()
    for i, candidate in enumerate(candidates):
        if candidate.action == ActionType.ANSWER_DM:
            continue
        data = candidate.target_data or {}
        post = data.get("post") or data.get("notification") or {}
        post_key = post.get("uri") or f"idx:{i}"
        if post_key not in post_refs:
            ref = f"p{len(post_refs) + 1}"
            post_refs[post_key] = ref
            author = post.get("author", {}) or {}
            author_handle = author.get("handle", "") or data.get("handle", "")
            author_id = author.get("did") or data.get("did") or author_handle
            if author_id and author_id not in seen_authors:
                seen_authors.add(author_id)
                subj_ctx = store.subject_context(author_id, limit=3)
                pub_hist = memory_store.get_public_history_for_user(author_handle or author_id, did=author_id, limit=2)
                if subj_ctx or pub_hist:
                    rel_entry = {}
                    if subj_ctx:
                        rel_entry["continuity"] = subj_ctx
                    if pub_hist:
                        rel_entry["recent_public_exchanges"] = pub_hist
                    public_memories[author_id] = rel_entry

            post_alt_texts = bsky_client.extract_image_alt_texts(post)
            thread_entry = threads.get(post.get("uri"), {})
            thread_items = thread_entry.get("chain", [])
            sibling_replies = thread_entry.get("sibling_replies", [])
            embed_summary = bsky_client.extract_embed_summary(post) or (thread_entry.get("current") or {}).get("embed_summary") or {}
            image_urls_available = bool(bsky_client.has_attached_images(post) or any(t.get("has_images") for t in thread_items))
            created_at = (post.get("record") or {}).get("createdAt")
            card = {
                "text": (post.get("record") or {}).get("text", "")[:600],
                "created_at": created_at,
                "author": author_handle,
                "author_id": author_id,
                "image_urls_available": image_urls_available,
                "media_not_inspected": bool(post.get("embed") and not image_urls_available and not embed_summary),
            }
            age = _relative_age(created_at)
            if age:
                card["age"] = age
            if data.get("source"):
                card["source"] = data["source"]
            if author.get("displayName"):
                card["author_name"] = str(author["displayName"])[:60]
            if author.get("description"):
                card["author_bio"] = str(author["description"])[:160]
            viewer = author.get("viewer") or {}
            if viewer.get("followedBy"):
                card["follows_me"] = True
            if viewer.get("following"):
                card["following"] = True
            for stat_key, out_key in (("replyCount", "replies"), ("likeCount", "likes"), ("quoteCount", "quotes")):
                val = post.get(stat_key)
                if isinstance(val, int) and val > 0:
                    card[out_key] = val
            if embed_summary:
                card.update(embed_summary)
            if thread_items:
                card["thread"] = thread_items
            if thread_entry.get("my_turns_in_thread", 0) > 0:
                card["my_turns_in_thread"] = thread_entry["my_turns_in_thread"]
            if sibling_replies:
                card["sibling_replies"] = sibling_replies
            if post_alt_texts:
                card["media_alt_texts"] = post_alt_texts
            posts_by_ref[ref] = card
    return posts_by_ref, post_refs, public_memories
