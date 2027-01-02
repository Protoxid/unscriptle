"""Durable action outbox. Ambiguous DM delivery is held for reconciliation."""
from __future__ import annotations

import hashlib
import os
import secrets
import threading
import time

from .storage import file_lock, read_json, write_json

_tid_lock = threading.Lock()
_tid_last = 0
_tid_clock = secrets.randbits(10)


def new_record_key():
    """AT Protocol TID; the outbox freezes this separately from its action hash."""
    global _tid_last
    with _tid_lock:
        micros = max(time.time_ns() // 1000, _tid_last + 1)
        if not 0 <= micros < 2**53:
            raise ValueError("Record timestamp outside TID range")
        _tid_last = micros
        value = (micros << 10) | _tid_clock
    alphabet = "234567abcdefghijklmnopqrstuvwxyz"
    return "".join(alphabet[(value >> shift) & 31] for shift in range(60, -1, -5))


def checkpoint():
    from .vault import vault
    vault.save_vault()
    if os.environ.get("PERSONA_GIT_CHECKPOINT") != "1":
        return
    from .config import PROJECT_ROOT
    from .git_checkpoint import publish_state
    # All runtime state (vault, memory, logs, ledger) is inside the encrypted bundle.
    # Never send if the durable checkpoint cannot reach the remote state branch.
    publish_state(PROJECT_ROOT)


# A transport returns this when the message certainly never left (no connection, or the other side refused it).
NOT_SENT = {"not_sent": True}
_CLOSED = {"delivered", "abandoned", "not_sent"}


class Outbox:
    def __init__(self, path=None, persist=None):
        from .vault import vault
        self.path = path or vault.vault_dir / "outbox.json"
        self.persist = persist or checkpoint

    def prepare(self, key, endpoint, payload):
        with file_lock(self.path):
            data = read_json(self.path, {})
            if key not in data:
                # Freeze the payload before sending; retries cannot change its text/time.
                data[key] = {"endpoint": endpoint, "payload": payload,
                             "status": "prepared", "receipt": None, "accounted": False}
                write_json(self.path, data)
                try:
                    self.persist()
                except Exception:
                    data.pop(key, None)
                    write_json(self.path, data)
                    raise
            return data[key]

    def read_status(self, key):
        return (read_json(self.path, {}).get(key) or {}).get("status", "")

    def update(self, key, **changes):
        with file_lock(self.path):
            data = read_json(self.path, {})
            data[key].update(changes)
            write_json(self.path, data)
            self.persist()

    def send(self, key, endpoint, payload, transport, lookup=None, *, idempotent=False):
        item = self.prepare(key, endpoint, payload)
        if item["status"] == "abandoned":
            return {}
        if item["status"] == "delivered":
            return item["receipt"]
        if item["status"] == "uncertain":
            receipt = lookup(item["payload"]) if lookup else None
            if receipt:
                self.update(key, status="delivered", receipt=receipt)
                return receipt
            if not idempotent:
                return {}  # A timed-out DM is not automatically sent twice.
        self.update(key, status="uncertain")
        result = transport(endpoint, item["payload"])
        if result and (result.get("uri") or result.get("id")):
            self.update(key, status="delivered", receipt=result)
            return result
        if result and result.get("not_sent"):
            self.update(key, status="not_sent")  # nothing to review: the same send may simply be made again
            return {}
        receipt = lookup(item["payload"]) if lookup else None
        if receipt:
            self.update(key, status="delivered", receipt=receipt)
            return receipt
        return {}

    def abandoned(self, key):
        """Whether the operator closed this delivery for good: it is never sent again, so nothing may wait for it."""
        return read_json(self.path, {}).get(key, {}).get("status") == "abandoned"

    def scrub_telegram_payloads(self) -> int:
        """Redact delivered Telegram message text while keeping dedup keys/receipts, and prune old not_sent entries."""
        scrubbed = 0
        with file_lock(self.path):
            data = read_json(self.path, {})
            changed = False
            for k in list(data.keys()):
                item = data[k]
                if not isinstance(item, dict):
                    continue
                if item.get("status") == "not_sent":
                    del data[k]
                    changed = True
                    continue
                if item.get("endpoint") == "telegram.sendMessage" and item.get("status") in ("delivered", "abandoned"):
                    payload = item.get("payload")
                    if isinstance(payload, dict) and payload.get("text"):
                        payload["text"] = ""
                        scrubbed += 1
                        changed = True
            if changed:
                write_json(self.path, data)
                self.persist()
        return scrubbed

    def pending(self):
        return {k:v for k,v in read_json(self.path, {}).items() if v["status"] not in _CLOSED}


def action_key(endpoint, identity):
    return hashlib.sha256((endpoint + ":" + identity).encode()).hexdigest()[:32]


def forget_follow(did):
    """She unfollowed someone: a later follow is a new action, not a repeat of the old one."""
    path = Outbox().path
    with file_lock(path):
        data = read_json(path, {})
        kept = {key: item for key, item in data.items()
                if not (item["status"] == "delivered" and item["payload"].get("collection") == "app.bsky.graph.follow"
                        and item["payload"].get("record", {}).get("subject") == did)}
        if len(kept) != len(data):
            write_json(path, kept)


def recover_delivery(*, include_bluesky: bool = True):
    """Reconcile interrupted records; ambiguous non-idempotent sends remain held."""
    from .bsky_client import bsky_client as client
    from .config import config
    from .memory_store import memory_store as memory
    outbox = Outbox()
    clear = True
    for key, item in read_json(outbox.path, {}).items():
        if item["status"] in {"abandoned", "not_sent"}:
            continue
        endpoint, payload = item["endpoint"], item["payload"]
        if (not include_bluesky or not config.uses_bluesky) and endpoint.startswith(("com.atproto.", "chat.bsky.")):
            continue  # deferred or from an account that is gone: kept as it is, never sent
        receipt = item.get("receipt") or {}
        if endpoint == "com.atproto.repo.createRecord":
            if item["status"] != "delivered":
                receipt = outbox.send(key, endpoint, payload, client._xrpc_post_raw, client.lookup_record, idempotent=True)
            if receipt.get("uri") and not item.get("accounted"):
                record = payload["record"]
                if payload["collection"] == "app.bsky.feed.post":
                    parent = record.get("reply", {}).get("parent", {}).get("uri", "")
                    if parent:
                        memory.record_recent_reply("", "", record.get("text", ""), uri=receipt["uri"], target_uri=parent)
                    else:
                        memory.record_recent_post(record.get("text", ""), "recovered", receipt["uri"], bool(record.get("embed", {}).get("images")))
                elif payload["collection"] == "app.bsky.feed.like":
                    memory.record_recent_like(record["subject"]["uri"])
                outbox.update(key, accounted=True)
        elif endpoint == "chat.bsky.convo.sendMessage" and item["status"] != "delivered":
            from datetime import timedelta

            from .context_engine import parse_utc
            prepared_dt = parse_utc(payload.get("_prepared_at"))
            cutoff = prepared_dt - timedelta(seconds=60) if prepared_dt is not None else None
            for message in client.get_convo_messages(payload["convoId"], limit=50):
                if message.get("sender", {}).get("did") != client.did or message.get("text") != payload["message"]["text"]:
                    continue
                sent_dt = parse_utc(message.get("sentAt"))
                if cutoff is None or (sent_dt is not None and sent_dt >= cutoff):
                    receipt = {"id": message["id"]}
                    outbox.update(key, status="delivered", receipt=receipt)
                    break
        if endpoint == "chat.bsky.convo.sendMessage" and receipt.get("id") and not item.get("accounted"):
            memory.mark_dm_handled(payload.get("_incoming_id", ""))
            memory.record_recent_dm(receipt["id"], payload.get("_prepared_at"))
            outbox.update(key, accounted=True)
        if not receipt:
            clear = False
    return clear


def completed_social_actions(*, include_abandoned=False):
    """Return confirmed targets, optionally including explicitly closed attempts.

    Abandonment forbids retry; it must never be reported as successful delivery.
    Pending/uncertain attempts remain the responsibility of delivery recovery.
    """
    statuses = {"delivered", "abandoned"} if include_abandoned else {"delivered"}
    result={"app.bsky.feed.like":set(), "app.bsky.feed.repost":set(), "app.bsky.graph.follow":set()}
    for row in read_json(Outbox().path, {}).values():
        payload=row.get("payload",{})
        collection=payload.get("collection")
        if row.get("status") not in statuses or collection not in result:
            continue
        subject=payload.get("record",{}).get("subject")
        target=subject.get("uri") if isinstance(subject,dict) else subject
        if isinstance(target,str):
            result[collection].add(target)
    return result


def exclude_completed_candidates(candidates, recent_likes=()):
    """Exclude delivered or abandoned operations, preserving other choices."""
    from .candidates import ActionType
    completed=completed_social_actions(include_abandoned=True)
    completed["app.bsky.feed.like"].update(uri for uri in recent_likes if isinstance(uri, str) and uri)
    retained=[]
    for candidate in candidates:
        post=(candidate.target_data or {}).get("post") or {}
        viewer=post.get("viewer") or {}
        author=post.get("author") or {}
        uri=post.get("uri")
        if candidate.action==ActionType.BROWSE_AND_LIKE and (viewer.get("like") or uri in completed["app.bsky.feed.like"]):
            continue
        if candidate.action==ActionType.REPOST and (viewer.get("repost") or uri in completed["app.bsky.feed.repost"]):
            continue
        if candidate.action==ActionType.FOLLOW and ((author.get("viewer") or {}).get("following") or author.get("did") in completed["app.bsky.graph.follow"]):
            continue
        retained.append(candidate)
    return retained
