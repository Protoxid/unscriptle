"""
agent/memory_store.py — her identity seed and the plain bookkeeping around Bluesky.

  1. Identity: name, birthday, handle and the life she has chosen (persona.json and agent/life.py).
  2. People: who she has talked with and a short public history per person, for context only.
     What someone means to her is learned from evidence in agent/continuity.py, never from counts.
  3. Recent context: her recent posts, replies, likes and handled messages, against repetition and double replies.

Her memories, feelings and life journal live in the encrypted vault, not here.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
from .persona import FULL_NAME, NATIVE_NAME, PERSONA, worded
from .diagnostics import hidden
from .storage import file_lock, read_json, serialized, write_json
import pathlib
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Tuple

from .config import MEMORY_DIR, config


# --- 1. Canon Identity Memory ---
# Who she is on paper always comes from the persona's own file, so a correction there counts at the next start.
CANON_IDENTITY = {
    "full_name": FULL_NAME,
    "native_name": NATIVE_NAME,
    "handle": PERSONA["handle"],
    "birthday": PERSONA["birthday"],
    "residence": "",
    "education": "",
    "past_career": "",
    "current_vocation": "",
    "financial_reality": "",
    "family": "",
    "friends": "",
    "voice_rules": [
        worded("How she writes is up to her.")
    ],
    "creator_relationship": {
        "description": worded("Her human creator. What she calls him is up to her.")
    },
    "disclosures": {
        "is_virtual": True,
        "policy": worded("If directly asked whether she is AI or virtual, state it plainly and calmly, then continue normal conversation. Never deceive or claim verifiable human-physical miracles.")
    }
}


# Her tastes and opinions live in her continuity memory, which she builds herself.
# The old opinions_memory.json held only retired preset tastes; it is removed on start.
_RETIRED_OPINIONS_FILE = "opinions_memory.json"


@dataclass
class UserProfile:
    handle: str
    did: str = ""
    # What someone means to her is learned from evidence (agent/continuity.py), never from counts or levels.
    last_interaction: str = ""
    history: List[Dict[str, Any]] = field(default_factory=list)


MAX_HANDLED = 1000  # far more than Bluesky still shows as waiting


def _keep_latest(ctx: dict, key: str, *ids) -> None:
    """Remember what was handled, in order, so that the oldest is what goes when there are too many."""
    new = [i for i in ids if i]
    ctx[key] = ([i for i in ctx.get(key, []) if i not in new] + list(dict.fromkeys(new)))[-MAX_HANDLED:]


class MemoryStore:
    def __init__(self, memory_dir: pathlib.Path = MEMORY_DIR):
        self.memory_dir = memory_dir
        self.memory_dir.mkdir(parents=True, exist_ok=True)

        self.users_file = self.memory_dir / "user_memory.json"
        self.recent_context_file = self.memory_dir / "recent_context.json"

        self._init_defaults()

    def _init_defaults(self) -> None:
        """Initializes default files if they do not exist."""
        (self.memory_dir / _RETIRED_OPINIONS_FILE).unlink(missing_ok=True)
        if not self.users_file.exists():
            self.users_file.write_text("{}", encoding="utf-8")
        if not self.recent_context_file.exists():
            self.recent_context_file.write_text(json.dumps({"posts": [], "replies": [], "dms": []}, indent=2), encoding="utf-8")

    # --- Identity Memory Access ---
    def get_identity(self) -> Dict[str, Any]:
        """The authored core facts, with everything she has since chosen or changed herself."""
        ident = copy.deepcopy(CANON_IDENTITY)
        try:
            from .life import LIFE_FACTS, journal
            for change in journal().changes():
                what = change.get("what")
                if what not in LIFE_FACTS:
                    continue
                key = LIFE_FACTS[what]
                ident.setdefault("before", {})[key] = ident.get(key)
                ident[key] = "" if change.get("removed") else change["now"]
        except Exception as exc:  # her authored facts are still right when the journal cannot be read
            print(worded(f"[Memory] Her own life changes are unavailable: ⟦{type(exc).__name__}⟧"))
        return ident

    def format_identity_prompt(self, *, public_persona: bool = True) -> str:
        """Her identity block: name, age, and every public life choice she has made.

        Strictly public-safe (never includes private_details, even when ``public_persona=False``).
        """
        ident = self.get_identity()
        from .context_engine import age_on
        born = dt.date.fromisoformat(ident["birthday"])
        age = age_on(ident["birthday"])
        before = ident.get("before") or {}
        was = lambda key: f" (before: {str(before[key]).rstrip('.')})" if before.get(key) else ""
        lines = [
            f"You are {ident['full_name']}{' (' + ident['native_name'] + ')' if ident.get('native_name') else ''}, born {born.day} {born:%B %Y}, age {age}.",
        ]
        undecided = []
        core_fields = (
            ("Home", "residence", "home"),
            ("Work", "current_vocation", "work"),
            ("Money", "financial_reality", "money"),
            ("Family", "family", "family"),
            ("Friends", "friends", "friends"),
            ("Education", "education", "education"),
            ("Past", "past_career", "past"),
        )
        for label, key, short_name in core_fields:
            if ident.get(key):
                lines.append(f"{label}: {str(ident[key]).rstrip('.')}{was(key)}.")
            else:
                undecided.append(short_name)
        try:
            from .life import journal
            lines.extend(journal().format_details(include_private=False))
        except Exception as exc:
            print(worded(f"[Memory] Her life details unavailable: ⟦{type(exc).__name__}⟧"))
        if undecided:
            lines.append(f"Not decided yet, yours to decide: {', '.join(undecided)}.")
        lines.append(
            "Everything about your life (exact city, neighborhood, home, past, work, money, people, routines, "
            "hobbies, pets, tastes and any small detail) is yours to choose and change."
        )
        if not public_persona:
            return "\n".join(lines)
        # No fixed temperament or voice rules: her personality comes from the moment, her feelings and her life.
        lines.append("Creator & Operator Relationship:")
        lines.append(worded("  - He is your human creator and operator. What you call him is up to you; in public never his real name."))
        lines.append(worded("  - If you ever need guidance or need to ask him for something, you message him on Telegram."))
        lines.append(f"AI/Virtual Disclosure: {ident['disclosures']['policy']}")
        return "\n".join(lines)

    def home_place(self) -> str:
        """Where her home is now: the place she chose, otherwise the configured fallback (blank by default)."""
        ident = self.get_identity()
        res = str(ident.get("residence") or "").strip()
        return res if res else config.home_place

    # --- User Memory Access ---
    @serialized("users_file")
    def get_user_profile(self, handle_or_did: str, did: str = "") -> UserProfile:
        target_did = did or (handle_or_did if handle_or_did.startswith("did:") else "")
        clean_handle = handle_or_did.lstrip("@").lower().strip()
        try:
            data = json.loads(self.users_file.read_text(encoding="utf-8"))
            # 1. Primary DID lookup
            if target_did:
                for k, u in data.items():
                    if u.get("did") == target_did or k == target_did:
                        return UserProfile(
                            handle=u.get("handle", clean_handle),
                            did=target_did,
                            last_interaction=u.get("last_interaction", ""),
                            history=u.get("history", []),
                        )
            # 2. Handle fallback lookup
            if clean_handle in data:
                u = data[clean_handle]
                stored_did = u.get("did", "")
                if target_did and stored_did and stored_did != target_did:
                    # The handle now belongs to a different account: never hand it the previous owner's record.
                    return UserProfile(handle=clean_handle, did=target_did)
                return UserProfile(
                    handle=u.get("handle", clean_handle),
                    did=u.get("did", target_did),
                    last_interaction=u.get("last_interaction", ""),
                    history=u.get("history", []),
                )
        except Exception as error:
            hidden("memory", error)
        return UserProfile(handle=clean_handle, did=target_did)

    def save_user_profile(self, profile: UserProfile) -> None:
        clean_handle = profile.handle.lstrip("@").lower().strip()
        with file_lock(self.users_file):
            data = read_json(self.users_file, {})
            if not isinstance(data, dict):
                raise ValueError("user_memory.json is not a JSON object")
            # If this profile has a DID, remove any legacy key for the same DID with a different handle
            if profile.did:
                old_keys = [k for k, v in data.items() if (v.get("did") == profile.did or k == profile.did) and k != clean_handle]
                for ok in old_keys:
                    del data[ok]
            data[clean_handle] = asdict(profile)
            write_json(self.users_file, data)

    @serialized("users_file")
    def record_user_interaction(
        self,
        handle: str,
        incoming_text: str,
        outgoing_text: str,
        interaction_type: str,
        did: str = "",
    ) -> None:
        """Updates user profile following an interaction."""
        prof = self.get_user_profile(handle, did=did)
        clean_handle = handle.lstrip("@").lower().strip()
        if clean_handle and not clean_handle.startswith("did:"):
            prof.handle = clean_handle
        if did:
            prof.did = did
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        prof.last_interaction = now_iso


        # Append to rolling interaction history
        prof.history.append({
            "ts": now_iso,
            "type": interaction_type,
            "user": incoming_text[:200],
            "agent": outgoing_text[:200],
        })
        if len(prof.history) > 6:
            prof.history.pop(0)

        self.save_user_profile(prof)

    def get_public_history_for_user(self, handle_or_did: str, did: str = "", limit: int = 3) -> List[Dict[str, Any]]:
        """Returns recent public exchanges with an interlocutor, strictly excluding private DMs."""
        if limit <= 0:
            return []
        prof = self.get_user_profile(handle_or_did, did=did)
        public_rows = [
            {"type": h.get("type", "reply"), "user": h.get("user", ""), "agent": h.get("agent", "")}
            for h in (prof.history or [])
            if isinstance(h, dict) and h.get("type") != "dm"
        ]
        return public_rows[-limit:]

    # --- Recent Context Memory (Repetition & Duplicate Protection) ---
    def _seed_historical_replied_uris(self) -> Set[str]:
        uris: Set[str] = set()
        candidates = [
            self.memory_dir.parent / "historical" / "bsky_replied_notifications.jsonl",
            self.memory_dir.parent.parent / "growth" / "bsky_replied_notifications.jsonl",
            self.memory_dir.parent.parent / "_trash" / "growth" / "bsky_replied_notifications.jsonl",
        ]
        for p1 in candidates:
            if p1.exists():
                try:
                    for line in p1.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if line.strip():
                            e = json.loads(line)
                            if e.get("reply_to_uri"):
                                uris.add(e["reply_to_uri"])
                            if e.get("published_uri"):
                                uris.add(e["published_uri"])
                except Exception as error:
                    hidden("memory", error)
                break

        candidates_comments = [
            self.memory_dir.parent / "historical" / "bsky_comments.jsonl",
            self.memory_dir.parent.parent / "growth" / "bsky_comments.jsonl",
            self.memory_dir.parent.parent / "_trash" / "growth" / "bsky_comments.jsonl",
        ]
        for p2 in candidates_comments:
            if p2.exists():
                try:
                    for line in p2.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if line.strip():
                            e = json.loads(line)
                            if e.get("target_uri"):
                                uris.add(e["target_uri"])
                            if e.get("reply_uri"):
                                uris.add(e["reply_uri"])
                except Exception as error:
                    hidden("memory", error)
                break
        return uris

    def get_recent_context(self) -> Dict[str, Any]:
        with file_lock(self.recent_context_file):
            ctx = read_json(self.recent_context_file, {"posts": [], "replies": [], "dms": []})
            if not isinstance(ctx, dict):
                raise ValueError("recent_context.json is not a JSON object")
            changed = False
            if "posts" not in ctx:
                ctx["posts"] = []
                changed = True
            if "replies" not in ctx:
                ctx["replies"] = []
                changed = True
            if "dms" not in ctx:
                ctx["dms"] = []
                changed = True
            if "replied_notification_uris" not in ctx or "replied_post_uris" not in ctx:
                historical = self._seed_historical_replied_uris()
                # Also include any URIs found in current replies array
                for r in ctx.get("replies", []):
                    for k in ("notification_uri", "target_uri", "uri"):
                        v = r.get(k)
                        if v:
                            historical.add(v)
                if "replied_notification_uris" not in ctx:
                    ctx["replied_notification_uris"] = list(historical)
                    changed = True
                if "replied_post_uris" not in ctx:
                    ctx["replied_post_uris"] = list(historical)
                    changed = True

            if changed:
                try:
                    write_json(self.recent_context_file, ctx)
                except Exception as exc:
                    print(f"[Memory] Recent context not saved: {type(exc).__name__}")
            return ctx

    def has_replied_to_notification(self, notif_uri: str) -> bool:
        if not notif_uri:
            return False
        ctx = self.get_recent_context()
        if notif_uri in ctx.get("replied_notification_uris", []):
            return True
        if notif_uri in ctx.get("replied_post_uris", []):
            return True
        for r in ctx.get("replies", []):
            if r.get("notification_uri") == notif_uri or r.get("target_uri") == notif_uri or r.get("uri") == notif_uri:
                return True
        return False

    def has_replied_to_post(self, post_uri: str) -> bool:
        if not post_uri:
            return False
        ctx = self.get_recent_context()
        if post_uri in ctx.get("replied_post_uris", []):
            return True
        if post_uri in ctx.get("replied_notification_uris", []):
            return True
        for r in ctx.get("replies", []):
            if r.get("target_uri") == post_uri or r.get("uri") == post_uri:
                return True
        return False

    def has_replied_to_author_recently(self, handle: str, hours: float = 48.0) -> bool:
        """Checks whether the persona already replied to this author within the last ``hours``."""
        target = (handle or "").lstrip("@").lower().strip()
        if not target:
            return False
        ctx = self.get_recent_context()
        now = dt.datetime.now(dt.timezone.utc)
        window_seconds = max(0.0, float(hours)) * 3600.0
        from .context_engine import parse_utc
        for row in ctx.get("replies", []):
            row_handle = (row.get("target_handle") or "").lstrip("@").lower().strip()
            if row_handle != target:
                continue
            created = parse_utc(row.get("created_at"))
            if created is None:
                continue
            age_seconds = (now - created).total_seconds()
            if -300.0 <= age_seconds <= window_seconds:
                return True
        return False

    @serialized("recent_context_file")
    def mark_notification_handled(self, notif_uri: str, target_post_uri: str = "") -> None:
        if not notif_uri and not target_post_uri:
            return
        ctx = self.get_recent_context()
        _keep_latest(ctx, "replied_notification_uris", notif_uri, target_post_uri)
        _keep_latest(ctx, "replied_post_uris", target_post_uri)
        write_json(self.recent_context_file, ctx)

    def has_replied_to_dm(self, message_id: str) -> bool:
        """Checks if a direct message ID has already been answered."""
        if not message_id:
            return False
        ctx = self.get_recent_context()
        return message_id in ctx.get("replied_dm_message_ids", [])

    @serialized("recent_context_file")
    def mark_dm_handled(self, message_id: str) -> None:
        """Records a direct message ID as handled to prevent duplicate replies."""
        if not message_id:
            return
        ctx = self.get_recent_context()
        _keep_latest(ctx, "replied_dm_message_ids", message_id)
        write_json(self.recent_context_file, ctx)

    @serialized("recent_context_file")
    def record_offered_candidates(self, uris) -> None:
        """Remember feed posts she was already shown, so the same posts are not offered at every wakeup."""
        uris = [u for u in uris if u]
        if not uris:
            return
        ctx = self.get_recent_context()
        now = dt.datetime.now(dt.timezone.utc)
        offered = ctx.get("offered_candidates", {})
        for uri in uris:
            offered[uri] = now.isoformat()
        cutoff = (now - dt.timedelta(hours=24)).isoformat()
        ctx["offered_candidates"] = {u: t for u, t in offered.items() if t >= cutoff}
        write_json(self.recent_context_file, ctx)

    def recently_offered(self, hours: float = 6.0) -> set:
        cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)).isoformat()
        return {u for u, t in self.get_recent_context().get("offered_candidates", {}).items() if t >= cutoff}

    @serialized("recent_context_file")
    def record_notification_attempt(self, uri: str) -> int:
        """Tracks transient generation/delivery attempts for a direct notification."""
        if not uri:
            return 0
        ctx = self.get_recent_context()
        attempts = dict(ctx.get("notification_attempts", {}))
        count = int(attempts.pop(uri, 0)) + 1
        attempts[uri] = count
        if len(attempts) > 200:
            attempts = dict(list(attempts.items())[-200:])
        ctx["notification_attempts"] = attempts
        write_json(self.recent_context_file, ctx)
        return count

    @serialized("recent_context_file")
    def clear_notification_attempt(self, uri: str) -> None:
        if not uri:
            return
        ctx = self.get_recent_context()
        attempts = ctx.get("notification_attempts", {})
        if uri in attempts:
            attempts = dict(attempts)
            attempts.pop(uri, None)
            ctx["notification_attempts"] = attempts
            write_json(self.recent_context_file, ctx)

    def recently_inspected_followers(self, days: float = 7.0) -> Set[str]:
        cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat()
        inspected = self.get_recent_context().get("inspected_followers", {})
        return {d for d, ts in inspected.items() if isinstance(ts, str) and ts >= cutoff}

    @serialized("recent_context_file")
    def record_inspected_followers(self, dids) -> None:
        clean = [d for d in (dids or []) if isinstance(d, str) and d]
        if not clean:
            return
        ctx = self.get_recent_context()
        now = dt.datetime.now(dt.timezone.utc)
        inspected = dict(ctx.get("inspected_followers", {}))
        for did in clean:
            inspected[did] = now.isoformat()
        cutoff = (now - dt.timedelta(days=7)).isoformat()
        filtered = {d: ts for d, ts in inspected.items() if isinstance(ts, str) and ts >= cutoff}
        if len(filtered) > 200:
            filtered = dict(list(filtered.items())[-200:])
        ctx["inspected_followers"] = filtered
        write_json(self.recent_context_file, ctx)

    @serialized("recent_context_file")
    def record_recent_post(self, text: str, topic: str, post_id: str = "", has_image: bool = False, is_selfie: bool = False) -> None:
        ctx = self.get_recent_context()
        posts = ctx.get("posts", [])
        if post_id and any(p.get("post_id") == post_id for p in posts):
            return
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        posts.insert(0, {
            "post_id": post_id,
            "text": text,
            "topic": topic,
            "created_at": now_iso,
            "has_image": has_image,
            "is_selfie": is_selfie,
        })
        # Keep last 25 posts
        ctx["posts"] = posts[:25]
        write_json(self.recent_context_file, ctx)

    @serialized("recent_context_file")
    def mark_deleted(self, uri: str) -> None:
        """She took a post or reply down. It still counts as made, so pace and limits stay true."""
        ctx = self.get_recent_context()
        for row in [*ctx.get("posts", []), *ctx.get("replies", [])]:
            if uri and uri in (row.get("post_id"), row.get("uri")):
                row["deleted"] = True
        write_json(self.recent_context_file, ctx)

    @serialized("recent_context_file")
    def record_recent_dm(self, message_id, created_at=None):
        """Count confirmed deliveries without storing private content."""
        if not message_id:
            return
        ctx = self.get_recent_context()
        rows = ctx.get("dms", [])
        if any(row.get("message_id") == message_id for row in rows):
            return
        rows.insert(0, {"message_id": message_id, "created_at": created_at or dt.datetime.now(dt.timezone.utc).isoformat()})
        ctx["dms"] = rows[:200]
        write_json(self.recent_context_file, ctx)

    @serialized("recent_context_file")
    def record_recent_reply(
        self,
        target_handle: str,
        user_text: str,
        reply_text: str,
        uri: str = "",
        target_uri: str = "",
        root_uri: str = "",
        notification_uri: str = "",
    ) -> None:
        ctx = self.get_recent_context()
        replies = ctx.get("replies", [])
        if uri and any(r.get("uri") == uri for r in replies):
            return
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        replies.insert(0, {
            "target_handle": target_handle,
            "user_text": user_text,
            "reply_text": reply_text,
            "uri": uri,
            "target_uri": target_uri,
            "root_uri": root_uri,
            "notification_uri": notification_uri,
            "created_at": now_iso
        })
        ctx["replies"] = replies[:30]

        _keep_latest(ctx, "replied_notification_uris", notification_uri, target_uri)
        _keep_latest(ctx, "replied_post_uris", target_uri, uri)

        write_json(self.recent_context_file, ctx)

    @serialized("recent_context_file")
    def record_recent_like(self, post_uri: str, target_handle: str = "") -> None:
        """Records a post like in recent context for cadence and quota tracking."""
        ctx = self.get_recent_context()
        likes = ctx.get("likes", [])
        if any(r.get("post_uri") == post_uri for r in likes):
            return
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        likes.insert(0, {
            "post_uri": post_uri,
            "target_handle": target_handle,
            "created_at": now_iso,
        })
        ctx["likes"] = likes[:50]
        write_json(self.recent_context_file, ctx)

    def get_hours_since_last_post(self) -> float:
        ctx = self.get_recent_context()
        posts = ctx.get("posts", [])
        if not posts:
            return 24.0
        from .context_engine import parse_utc
        last_ts = parse_utc(posts[0].get("created_at"))
        if last_ts is None:
            return 8.0
        now_utc = dt.datetime.now(dt.timezone.utc)
        return max(0.0, (now_utc - last_ts).total_seconds() / 3600.0)

    def get_hours_since_last_action(self) -> float:
        ctx = self.get_recent_context()
        from .context_engine import parse_utc
        all_times: List[dt.datetime] = []
        for cat in ("posts", "replies", "dms", "likes"):
            for item in ctx.get(cat, []):
                parsed = parse_utc(item.get("created_at"))
                if parsed is not None:
                    all_times.append(parsed)
        if not all_times:
            return 6.0
        now_utc = dt.datetime.now(dt.timezone.utc)
        latest = max(all_times)
        return max(0.0, (now_utc - latest).total_seconds() / 3600.0)

    def get_activity_counts_today(self) -> Tuple[int, int, int, int]:
        """Returns (posts_today, replies_today, dms_today, likes_today) by the date at her home."""
        ctx = self.get_recent_context()
        from .context_engine import home_timezone, parse_utc
        today_home = dt.datetime.now(dt.timezone.utc).astimezone(home_timezone()).date()

        def count_today(items: List[Dict[str, Any]]) -> int:
            cnt = 0
            for it in items:
                p_dt = parse_utc(it.get("created_at"))
                if p_dt is not None and p_dt.astimezone(home_timezone()).date() == today_home:
                    cnt += 1
            return cnt

        # Posts her human ordered on Telegram do not use up her own daily allowance.
        own_posts = [p for p in ctx.get("posts", []) if not str(p.get("topic") or "").startswith("operator_ordered")]
        return (
            count_today(own_posts),
            count_today(ctx.get("replies", [])),
            count_today(ctx.get("dms", [])),
            count_today(ctx.get("likes", [])),
        )

    def get_last_daily_report_date(self) -> str:
        ctx = self.get_recent_context()
        return str(ctx.get("last_daily_report_date", ""))

    @serialized("recent_context_file")
    def set_last_daily_report_date(self, date_str: str) -> None:
        ctx = self.get_recent_context()
        ctx["last_daily_report_date"] = date_str
        try:
            write_json(self.recent_context_file, ctx)
        except Exception as exc:
            print(f"[Memory] Daily report date not saved: {type(exc).__name__}")

    def get_telegram_last_update_id(self) -> int:
        ctx = self.get_recent_context()
        return int(ctx.get("telegram_last_update_id", 0))

    @serialized("recent_context_file")
    def set_telegram_last_update_id(self, update_id: int) -> None:
        ctx = self.get_recent_context()
        ctx["telegram_last_update_id"] = update_id
        try:
            write_json(self.recent_context_file, ctx)
        except Exception as exc:
            print(f"[Memory] Telegram position not saved: {type(exc).__name__}")

    def get_daily_activity_summary(self, target_date: Optional[dt.date] = None) -> Dict[str, Any]:
        """
        Aggregates everything the persona did on the given date:
        posts, replies, likes, DMs, quiet ticks, and spend.
        """
        from .context_engine import home_timezone, parse_utc
        date_obj = target_date or dt.datetime.now(home_timezone()).date()
        date_str = date_obj.strftime("%Y-%m-%d")

        posts: List[Dict[str, Any]] = []
        replies: List[Dict[str, Any]] = []
        likes: List[Dict[str, Any]] = []
        dms: List[Dict[str, Any]] = []
        quiet_ticks = 0
        spend_usd = 0.0

        # 1. Read from tick_history.jsonl if available
        tick_file = self.memory_dir.parent / "logs" / "tick_history.jsonl"
        if tick_file.exists():
            try:
                for line in tick_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    ts_str = entry.get("ts", "")
                    if not ts_str:
                        continue
                    parsed = parse_utc(ts_str)
                    if parsed is None:
                        continue
                    entry_dt = parsed.astimezone(home_timezone())
                    if entry_dt.date() != date_obj or not entry.get("executed"):
                        continue

                    action = entry.get("action")
                    details = entry.get("details", {})
                    budget_info = entry.get("budget", {})
                    if budget_info.get("daily_spend_usd"):
                        spend_usd = max(spend_usd, float(budget_info["daily_spend_usd"]))

                    if action in ("PUBLISH_TEXT_POST", "PUBLISH_IMAGE_POST", "QUOTE_POST"):
                        raw_text = details.get("text", "")
                        from .validator import validator
                        _, clean_text, _ = validator.validate_outgoing_text(raw_text, content_type="post", check_repetition=False)
                        posts.append({
                            "text": clean_text or raw_text,
                            "has_image": action == "PUBLISH_IMAGE_POST",
                            "uri": details.get("uri", ""),
                            "model": details.get("model", ""),
                        })
                    elif action in ("REPLY_COMMENT", "BROWSE_AND_REPLY", "ANSWER_MENTION"):
                        replies.append({
                            "reply_text": details.get("reply_text", ""),
                            "target_uri": details.get("reply_uri", ""),
                            "reason": entry.get("reason", ""),
                        })
                    elif action == "BROWSE_AND_LIKE":
                        likes.append({
                            "post_uri": details.get("liked_post", ""),
                            "reason": entry.get("reason", ""),
                        })
                    elif action == "ANSWER_DM":
                        dms.append({
                            "recipient": details.get("to", ""),
                            "char_count": details.get("char_count", len(details.get("text", ""))),
                        })
                    elif action == "NO_ACTION":
                        quiet_ticks += 1
            except Exception as e:
                print(f"[MemoryStore] Error reading tick history for daily summary: {e}")

        # 2. Cross-reference with recent_context.json
        tz = home_timezone()
        from .validator import validator
        ctx = self.get_recent_context()
        for p in ctx.get("posts", []):
            p_ts = p.get("created_at")
            if p_ts:
                try:
                    parsed_p = parse_utc(p_ts)
                    if parsed_p is None:
                        continue
                    p_dt = parsed_p.astimezone(tz)
                    if p_dt.date() == date_obj:
                        raw_p_text = p.get("text", "")
                        post_id = p.get("post_id", "")
                        _, clean_p_text, _ = validator.validate_outgoing_text(raw_p_text, content_type="post", check_repetition=False)
                        p_text = clean_p_text or raw_p_text
                        if p_text and not any(x.get("text") == p_text or (post_id and x.get("uri") == post_id) for x in posts):
                            posts.append({
                                "text": p_text,
                                "has_image": bool(p.get("has_image")),
                                "uri": post_id,
                            })
                except Exception as error:
                    hidden("memory", error)

        for r in ctx.get("replies", []):
            r_ts = r.get("created_at")
            if r_ts:
                try:
                    parsed_r = parse_utc(r_ts)
                    if parsed_r is None:
                        continue
                    r_dt = parsed_r.astimezone(tz)
                    if r_dt.date() == date_obj:
                        raw_r_text = r.get("reply_text", "")
                        r_uri = r.get("uri", "")
                        _, clean_r_text, _ = validator.validate_outgoing_text(raw_r_text, content_type="reply", check_repetition=False)
                        r_text = clean_r_text or raw_r_text
                        if r_text and not any(x.get("reply_text") == r_text or (r_uri and x.get("target_uri") == r_uri) for x in replies):
                            replies.append({
                                "reply_text": r_text,
                                "target_handle": r.get("target_handle", ""),
                                "user_text": r.get("user_text", ""),
                            })
                except Exception as error:
                    hidden("memory", error)

        return {
            "date": date_str,
            "posts_count": len(posts),
            "posts": posts,
            "replies_count": len(replies),
            "replies": replies,
            "likes_count": len(likes),
            "likes": likes,
            "dms_count": len(dms),
            "dms": dms,
            "quiet_ticks": quiet_ticks,
            "spend_usd": spend_usd,
        }


memory_store = MemoryStore()
