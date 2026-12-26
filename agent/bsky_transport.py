"""Signing in to Bluesky and calling its XRPC endpoints, private messages included."""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from .persona import worded
from .config import config


def _jwt_expiry(token: Optional[str]) -> float:
    """Decode the ``exp`` claim of a JWT without signature verification; returns 0.0 when unavailable."""
    if not token or not isinstance(token, str):
        return 0.0
    parts = token.split(".")
    if len(parts) < 2:
        return 0.0
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        exp = payload.get("exp")
        return float(exp) if isinstance(exp, (int, float)) else 0.0
    except Exception:
        return 0.0


class BskyTransport:
    """Session and raw XRPC calls."""

    def __init__(
        self,
        handle: Optional[str] = None,
        app_password: Optional[str] = None,
        dry_run: Optional[bool] = None,
    ):
        self.handle = handle or config.bsky_handle
        self.app_password = app_password or config.bsky_app_password
        self.dry_run = dry_run if dry_run is not None else config.dry_run

        if self.handle and "." not in self.handle:
            self.handle = f"{self.handle}.bsky.social"

        self.jwt: Optional[str] = None
        self.refresh_jwt: Optional[str] = None
        self._jwt_exp: float = 0.0
        self._session_handle: str = ""
        self.did: Optional[str] = None
        self.dm_available: bool = True  # Track if app password has DM permission
        self._did_cache: Dict[str, Optional[str]] = {}
        self._saved_feed_uris: Optional[List[str]] = None
        self.held_back: str = ""  # why the last text was not sent: see agent/privacy_guard.py

    def _session_valid(self, margin: float = 120.0) -> bool:
        return bool(
            self.jwt and self.did
            and (not self._session_handle or self._session_handle == self.handle)
            and (self._jwt_exp == 0.0 or time.time() + margin < self._jwt_exp)
        )

    def refresh_session(self) -> bool:
        """Renew the AT Protocol session using ``refreshJwt``."""
        if not self.refresh_jwt:
            return False
        url = f"{config.bsky_xrpc_base}/com.atproto.server.refreshSession"
        req = urllib.request.Request(
            url,
            data=b"",
            headers={"Authorization": f"Bearer {self.refresh_jwt}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                access = res.get("accessJwt")
                if not access:
                    raise ValueError("Missing accessJwt")
                self.jwt = access
                self.refresh_jwt = res.get("refreshJwt") or self.refresh_jwt
                self.did = res.get("did") or self.did
                self._jwt_exp = _jwt_expiry(self.jwt)
                self._session_handle = self.handle
                return True
        except Exception as e:
            print(f"[BlueskyClient] Session refresh failed: {type(e).__name__}")
            self.refresh_jwt = None
            self.jwt = None
            self._jwt_exp = 0.0
            return False

    def authenticate(self, *, force: bool = False) -> bool:
        """Establishes or reuses an AT Protocol session."""
        if not self.handle or not self.app_password:
            return False
        if not force and self._session_valid():
            return True
        if not force and self.refresh_jwt and self.refresh_session():
            return True

        url = f"{config.bsky_xrpc_base}/com.atproto.server.createSession"
        data = json.dumps({"identifier": self.handle, "password": self.app_password}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                jwt = res.get("accessJwt")
                did = res.get("did")
                if not jwt or not did:
                    print("[BlueskyClient] Authentication response missing accessJwt or did.")
                    return False
                self.jwt = jwt
                self.refresh_jwt = res.get("refreshJwt")
                self.did = did
                self._jwt_exp = _jwt_expiry(self.jwt)
                self._session_handle = self.handle
                self.dm_available = True
                return True
        except Exception as e:
            print(f"[BlueskyClient] Authentication failed: {type(e).__name__}")
            return False

    @staticmethod
    def _is_expired_token(exc: urllib.error.HTTPError, body: str = "") -> bool:
        return exc.code == 401 or (exc.code == 400 and "ExpiredToken" in body)

    @staticmethod
    def _is_pre_connect(exc: BaseException) -> bool:
        import errno, socket
        reason = getattr(exc, "reason", exc)
        return isinstance(reason, (socket.gaierror, ConnectionRefusedError)) or (
            isinstance(reason, OSError) and reason.errno in {errno.ENETUNREACH, errno.EHOSTUNREACH}
        )

    def ensure_session(self) -> bool:
        if self.dry_run:
            if not self.did:
                self.did = "did:plc:simulated"
            return True
        if self._session_valid():
            return True
        return self.authenticate()

    # --- XRPC Helpers ---
    def xrpc_get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.ensure_session():
            return {}
        qs = urllib.parse.urlencode(params or {}, doseq=True)
        url = f"{config.bsky_xrpc_base}/{endpoint}"
        if qs:
            url = f"{url}?{qs}"
        for attempt in range(2):
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.jwt}"})
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                if attempt == 0 and self._is_expired_token(e, body) and (self.refresh_session() or self.authenticate()):
                    continue
                print(f"[BlueskyClient XRPC GET] {endpoint} HTTPError {e.code}")
                return {}
            except Exception as e:
                print(f"[BlueskyClient XRPC GET] {endpoint} error: {type(e).__name__}")
                return {}
        return {}

    def _hold_back(self, texts, *, direct: bool = False, counterpart: str = "") -> bool:
        """The fixed private-detail check. It stands before the outbox, so a held-back text is never frozen or retried."""
        from .privacy_guard import screen
        ordered = str(getattr(self, "action_identity", "") or "").startswith("operator:")
        self.held_back = screen("\n".join(t for t in texts if isinstance(t, str)), direct=direct, ordered=ordered, counterpart=counterpart)
        if not self.held_back:
            self._note_canon(texts)
        return bool(self.held_back)

    @staticmethod
    def _note_canon(texts) -> None:
        """Another name or birthday than hers is noted and counted; the text goes out all the same."""
        try:
            from . import diagnostics
            from .context_engine import home_now
            from .validator import canon_conflict
            conflict = canon_conflict("\n".join(t for t in texts if isinstance(t, str)), home_now().date())
            if conflict:
                print(worded(f"[Canon] This text seems to state another ⟦{conflict[6:]}⟧ than hers."))
                diagnostics.count(conflict)
        except Exception as error:
            print(f"[Canon] Not checked: {type(error).__name__}")

    def lookup_record(self, saved: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Look up a previously prepared ATProto record by its frozen repo/collection/rkey."""
        found = self.xrpc_get("com.atproto.repo.getRecord", {k: saved[k] for k in ("repo", "collection", "rkey")})
        return found if found.get("uri") else None

    def xrpc_post(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        from .runtime import may_publish
        if self.dry_run or not may_publish():
            return {"simulated": True}
        written = payload.get("record") or {}
        if payload.get("collection") in ("app.bsky.feed.post", "app.bsky.actor.profile") and written:
            images = (written.get("embed") or {}).get("images") or []
            if self._hold_back([written.get("text"), written.get("displayName"), written.get("description"), *(i.get("alt") for i in images)]):
                return {}
        if endpoint == "com.atproto.repo.createRecord":
            from .delivery import Outbox, action_key, new_record_key
            record = payload.get("record", {})
            subject = record.get("subject", {})
            identity = (getattr(self, "action_identity", "") or json.dumps(record, sort_keys=True))
            if payload.get("collection") in {"app.bsky.feed.like", "app.bsky.feed.repost", "app.bsky.graph.follow"}:
                identity = json.dumps(subject, sort_keys=True)
            key = action_key(payload.get("collection", endpoint), identity)
            # Internal deduplication hashes are not valid Bluesky TIDs. The
            # outbox preserves the first timestamp key across retries/restarts.
            payload = dict(payload, rkey=payload.get("rkey") or new_record_key())
            return Outbox().send(key, endpoint, payload, self._xrpc_post_raw, self.lookup_record, idempotent=True)
        return self._xrpc_post_raw(endpoint, payload)

    def _xrpc_post_raw(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        from .delivery import NOT_SENT
        if not self.ensure_session():
            return NOT_SENT
        url = f"{config.bsky_xrpc_base}/{endpoint}"
        data = json.dumps(payload).encode("utf-8")
        for attempt in range(2):
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.jwt}"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {"success": True}
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                if attempt == 0 and self._is_expired_token(e, body) and (self.refresh_session() or self.authenticate()):
                    continue
                print(f"[BlueskyClient XRPC POST] {endpoint} HTTPError {e.code}")
                if e.code in (400, 401, 403, 404, 429):
                    return NOT_SENT
                return {}
            except Exception as e:
                print(f"[BlueskyClient XRPC POST] {endpoint} error: {type(e).__name__}")
                return NOT_SENT if self._is_pre_connect(e) else {}
        return NOT_SENT

    # --- Direct Messages (Chat) Helpers ---
    def chat_xrpc(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        payload: Optional[Dict[str, Any]] = None,
        method: str = "GET",
    ) -> Dict[str, Any]:
        """Routes chat.bsky.convo.* requests with the required atproto-proxy header."""
        from .delivery import NOT_SENT
        from .runtime import may_publish
        if method == "POST" and (self.dry_run or not may_publish()):
            return {"simulated": True}
        if not self.dm_available:
            return NOT_SENT if method == "POST" else {}
        if not self.ensure_session():
            return NOT_SENT if method == "POST" else {}

        url = f"{config.bsky_chat_base}/{endpoint}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params, doseq=True)}"

        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")

        for attempt in range(2):
            headers = {
                "Authorization": f"Bearer {self.jwt}",
                "atproto-proxy": "did:web:api.bsky.chat#bsky_chat",
            }
            if data is not None:
                headers["Content-Type"] = "application/json"
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                if attempt == 0 and self._is_expired_token(e, err_body) and (self.refresh_session() or self.authenticate()):
                    continue
                if e.code in (400, 401, 403) and (
                    "Token is not authorized" in err_body or "missing required scope" in err_body.lower()
                ):
                    print("[BlueskyClient] DM scope not enabled on this app password. Skipping DMs.")
                    self.dm_available = False
                    return NOT_SENT if method == "POST" else {}
                print(f"[BlueskyClient Chat] {endpoint} HTTPError {e.code}")
                if method == "POST" and e.code in (400, 401, 403, 404, 429):
                    return NOT_SENT
                return {}
            except Exception as e:
                print(f"[BlueskyClient Chat] {endpoint} error: {type(e).__name__}")
                if method == "POST" and self._is_pre_connect(e):
                    return NOT_SENT
                return {}
        return NOT_SENT if method == "POST" else {}
