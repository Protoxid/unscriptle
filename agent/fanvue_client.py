"""Official Fanvue OAuth 2.0 (PKCE + rotating refresh tokens) and REST API client.

Stdlib-only client supporting multipart media upload and post creation.
Never logs or prints tokens, secrets, or signed S3 URLs.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import pathlib
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple

from . import places, sealed
from .config import config
from .storage import file_lock

VALID_AUDIENCES = frozenset({"subscribers", "followers-and-subscribers", "followers-only"})
LIVE_CACHE_TTL = 300.0
OAUTH_SCOPES = "openid offline_access offline read:self write:post write:media read:media read:post read:insights"
_MEDIA_TYPE_BY_EXT = {
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".mp4": "video",
    ".mov": "video",
    ".mp3": "audio",
    ".wav": "audio",
}


def generate_pkce() -> Tuple[str, str]:
    """Generate a URL-safe PKCE code_verifier and S256 code_challenge."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_authorize_url(
    client_id: str,
    redirect_uri: str,
    code_challenge: str,
    state: str,
    *,
    authorize_url: Optional[str] = None,
    scopes: str = OAUTH_SCOPES,
) -> str:
    """Build the Fanvue OAuth 2.0 authorization URL with PKCE."""
    base = authorize_url or config.fanvue_authorize_url
    params = urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": scopes,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    })
    return f"{base}?{params}"


def _default_env_path() -> pathlib.Path:
    return places.home() / ".env"


def _persist_refresh_token(new_token: str, env_path: Optional[pathlib.Path] = None) -> None:
    """Atomically store the rotated Fanvue refresh token sealed in ``.env``."""
    if not new_token:
        return
    target = pathlib.Path(env_path) if env_path is not None else _default_env_path()
    sealed_val = sealed.seal_value(new_token)
    target.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(target):
        lines: List[str] = []
        replaced = False
        if target.exists():
            for line in target.read_text(encoding="utf-8").splitlines():
                name = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
                if name == "FANVUE_REFRESH_TOKEN":
                    lines.append(f"FANVUE_REFRESH_TOKEN={sealed_val}")
                    replaced = True
                else:
                    lines.append(line)
        if not replaced:
            lines.append(f"FANVUE_REFRESH_TOKEN={sealed_val}")
        tmp = target.with_name(target.name + ".new")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            sealed.only_me(tmp)
        except Exception:
            pass
        os.replace(tmp, target)


def _basic_auth_header(client_id: str, client_secret: str) -> str:
    raw = f"{client_id}:{client_secret}".encode("utf-8")
    return "Basic " + base64.b64encode(raw).decode("ascii")


def _extract_etag(headers) -> str:
    if not headers:
        return ""
    for key in ("ETag", "etag", "Etag"):
        val = headers.get(key) if hasattr(headers, "get") else None
        if val:
            return str(val).strip()
    return ""


class FanvueClient:
    """Official Fanvue API client with rotating OAuth 2.0 refresh tokens."""

    def __init__(
        self,
        *,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        refresh_token: Optional[str] = None,
        api_base: Optional[str] = None,
        auth_url: Optional[str] = None,
        api_version: Optional[str] = None,
        live_cache_ttl: float = LIVE_CACHE_TTL,
    ):
        self._client_id = client_id
        self._client_secret = client_secret
        self._refresh_token = refresh_token
        self._api_base = api_base
        self._auth_url = auth_url
        self._api_version = api_version
        self._access_token: str = ""
        self._expires_at: float = 0.0
        self._live_cache_ttl: float = max(0.0, float(live_cache_ttl))
        self._live_cache: Dict[str, object] = {"at": 0.0, "data": None, "post_limit": None}
        self.last_outcome: str = "not_sent"
        self.last_error: str = ""

    @property
    def client_id(self) -> str:
        return config.fanvue_client_id if self._client_id is None else self._client_id

    @property
    def client_secret(self) -> str:
        return config.fanvue_client_secret if self._client_secret is None else self._client_secret

    @property
    def refresh_token(self) -> str:
        return config.fanvue_refresh_token if self._refresh_token is None else self._refresh_token

    @property
    def api_base(self) -> str:
        return (self._api_base or config.fanvue_api_base).rstrip("/")

    @property
    def auth_url(self) -> str:
        return self._auth_url or config.fanvue_auth_url

    @property
    def api_version(self) -> str:
        return self._api_version or config.fanvue_api_version

    def _api_headers(self, token: str, *, content_type: Optional[str] = None) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {token}",
            "X-Fanvue-API-Version": self.api_version,
            "User-Agent": "Unscriptle/1.0",
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def exchange_code(
        self,
        code: str,
        code_verifier: str,
        *,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        redirect_uri: Optional[str] = None,
        env_path: Optional[pathlib.Path] = None,
    ) -> Dict[str, object]:
        """Exchange an OAuth authorization code + PKCE verifier for access & rotating refresh tokens."""
        cid = cid_val = self.client_id if client_id is None else client_id
        csec = self.client_secret if client_secret is None else client_secret
        ruri = redirect_uri or config.fanvue_redirect_uri
        body = urllib.parse.urlencode({
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": ruri,
            "code_verifier": code_verifier,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.auth_url,
            data=body,
            headers={
                "Authorization": _basic_auth_header(cid_val, csec),
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "Unscriptle/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        access = str(data.get("access_token") or "")
        refresh = str(data.get("refresh_token") or "")
        expires_in = float(data.get("expires_in") or 3600)
        if not access:
            raise ValueError("Fanvue token exchange returned no access_token.")
        self._client_id = cid
        self._client_secret = csec
        self._access_token = access
        self._expires_at = time.time() + max(60.0, expires_in)
        if refresh:
            self._refresh_token = refresh
            config.fanvue_refresh_token = refresh
            _persist_refresh_token(refresh, env_path=env_path)
        return data

    def refresh_access_token(self, *, env_path: Optional[pathlib.Path] = None) -> Optional[str]:
        """Rotate the single-use refresh token and cache a fresh access token; fails closed on errors."""
        if not (self.client_id and self.client_secret and self.refresh_token):
            self.last_error = "missing_oauth_config"
            return None
        body = urllib.parse.urlencode({
            "grant_type": "refresh_token",
            "refresh_token": self.refresh_token,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.auth_url,
            data=body,
            headers={
                "Authorization": _basic_auth_header(self.client_id, self.client_secret),
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "Unscriptle/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            self.last_error = type(exc).__name__
            print(f"[Fanvue] Token refresh failed: {type(exc).__name__}.")
            return None
        access = str(data.get("access_token") or "").strip()
        if not access:
            self.last_error = "missing_access_token"
            return None
        expires_in = float(data.get("expires_in") or 3600)
        self._access_token = access
        self._expires_at = time.time() + max(60.0, expires_in)
        new_refresh = str(data.get("refresh_token") or "").strip()
        if new_refresh:
            self._refresh_token = new_refresh
            config.fanvue_refresh_token = new_refresh
            try:
                _persist_refresh_token(new_refresh, env_path=env_path)
            except Exception as exc:
                print(f"[Fanvue] Could not persist rotated refresh token: {type(exc).__name__}.")
        self.last_error = ""
        return access

    def ensure_access_token(self, *, env_path: Optional[pathlib.Path] = None) -> Optional[str]:
        if self._access_token and time.time() < self._expires_at - 60.0:
            return self._access_token
        return self.refresh_access_token(env_path=env_path)

    def _fetch_part_urls(self, token: str, upload_id: str, total_parts: int) -> Optional[List[Tuple[int, str]]]:
        """Fetch presigned S3 PUT URLs for all parts; falls back to per-part URL endpoint on 404."""
        encoded_id = urllib.parse.quote(upload_id, safe="")
        bulk_url = f"{self.api_base}/media/uploads/{encoded_id}/parts/urls?from=1&to={total_parts}"
        req = urllib.request.Request(bulk_url, headers=self._api_headers(token), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_urls = (data.get("parts") or data.get("urls") or data.get("data")) if isinstance(data, dict) else data
            if isinstance(raw_urls, list) and raw_urls:
                parsed: List[Tuple[int, str]] = []
                for idx, item in enumerate(raw_urls, start=1):
                    if isinstance(item, dict) and item.get("url"):
                        parsed.append((int(item.get("partNumber") or idx), str(item["url"])))
                    elif isinstance(item, str) and item.startswith(("http://", "https://")):
                        parsed.append((idx, item))
                if len(parsed) >= total_parts:
                    return sorted(parsed, key=lambda pair: pair[0])
            self.last_error = "part_urls_empty"
            print("[Fanvue] Media part URLs response had no usable part URLs.")
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                self.last_error = f"part_urls_http_{exc.code}"
                print(f"[Fanvue] Media part URLs request failed: HTTP {exc.code}.")
                return None
        except Exception as exc:
            self.last_error = type(exc).__name__
            print(f"[Fanvue] Media part URLs request failed: {type(exc).__name__}.")
            return None

        # Per-part fallback (may return a raw presigned URL string or JSON {"url": "..."})
        singles: List[Tuple[int, str]] = []
        for part_num in range(1, total_parts + 1):
            single_url = f"{self.api_base}/media/uploads/{encoded_id}/parts/{part_num}/url"
            sreq = urllib.request.Request(single_url, headers=self._api_headers(token), method="GET")
            try:
                with urllib.request.urlopen(sreq, timeout=30) as resp:
                    raw_body = resp.read().decode("utf-8", errors="replace").strip()
                if raw_body.startswith(("http://", "https://")):
                    signed = raw_body
                else:
                    sdata = json.loads(raw_body)
                    if isinstance(sdata, str) and sdata.startswith(("http://", "https://")):
                        signed = sdata
                    elif isinstance(sdata, dict) and sdata.get("url"):
                        signed = str(sdata["url"])
                    else:
                        signed = ""
                if not signed:
                    self.last_error = "single_part_url_empty"
                    print(f"[Fanvue] Single part URL empty for part {part_num}.")
                    return None
                singles.append((part_num, signed))
            except urllib.error.HTTPError as exc:
                self.last_error = f"single_part_http_{exc.code}"
                print(f"[Fanvue] Single part URL failed for part {part_num}: HTTP {exc.code}.")
                return None
            except Exception as exc:
                self.last_error = type(exc).__name__
                print(f"[Fanvue] Single part URL failed for part {part_num}: {type(exc).__name__}.")
                return None
        return singles

    def upload_media(
        self,
        image_bytes: bytes,
        filename: str,
        *,
        name: str = "",
        media_type: str = "",
        poll_timeout: float = 90.0,
        poll_interval: float = 2.0,
    ) -> Optional[str]:
        """Upload media via Fanvue's multipart session API and wait until status is ``ready``."""
        if not image_bytes:
            self.last_error = "empty_media"
            return None
        token = self.ensure_access_token()
        if not token:
            return None
        ext = pathlib.Path(filename).suffix.lower()
        resolved_type = media_type or _MEDIA_TYPE_BY_EXT.get(ext, "image")
        init_payload = {
            "name": name or pathlib.Path(filename).stem,
            "filename": pathlib.Path(filename).name,
            "mediaType": resolved_type,
            "sizeBytes": len(image_bytes),
        }
        init_req = urllib.request.Request(
            f"{self.api_base}/media/uploads",
            data=json.dumps(init_payload).encode("utf-8"),
            headers=self._api_headers(token, content_type="application/json"),
            method="POST",
        )
        try:
            with urllib.request.urlopen(init_req, timeout=30) as resp:
                session = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            self.last_error = type(exc).__name__
            print(f"[Fanvue] Media upload init failed: {type(exc).__name__}.")
            return None

        media_uuid = str(session.get("mediaUuid") or "").strip()
        upload_id = str(session.get("uploadId") or "").strip()
        part_size = int(session.get("partSize") or len(image_bytes))
        if part_size <= 0:
            part_size = len(image_bytes)
        total_parts = int(session.get("totalParts") or math.ceil(len(image_bytes) / part_size))
        if not (media_uuid and upload_id and total_parts >= 1):
            self.last_error = "invalid_upload_session"
            return None

        part_urls = self._fetch_part_urls(token, upload_id, total_parts)
        if not part_urls:
            print(f"[Fanvue] Media upload parts unavailable ({self.last_error or 'unknown'}).")
            return None

        completed_parts: List[Dict[str, object]] = []
        for part_num, signed_url in part_urls:
            start = (part_num - 1) * part_size
            chunk = image_bytes[start:start + part_size]
            # Never forward Fanvue Authorization or API-Version headers to presigned S3 URLs.
            put_req = urllib.request.Request(signed_url, data=chunk, method="PUT")
            try:
                with urllib.request.urlopen(put_req, timeout=60) as resp:
                    etag = _extract_etag(getattr(resp, "headers", None))
            except Exception as exc:
                self.last_error = type(exc).__name__
                print(f"[Fanvue] Media part upload failed: {type(exc).__name__}.")
                return None
            completed_parts.append({"PartNumber": part_num, "ETag": etag})

        encoded_id = urllib.parse.quote(upload_id, safe="")
        complete_req = urllib.request.Request(
            f"{self.api_base}/media/uploads/{encoded_id}",
            data=json.dumps({"parts": completed_parts}).encode("utf-8"),
            headers=self._api_headers(token, content_type="application/json"),
            method="PATCH",
        )
        try:
            with urllib.request.urlopen(complete_req, timeout=30) as resp:
                resp.read()
        except Exception as exc:
            self.last_error = type(exc).__name__
            print(f"[Fanvue] Media upload complete failed: {type(exc).__name__}.")
            return None

        encoded_media = urllib.parse.quote(media_uuid, safe="")
        deadline = time.monotonic() + max(1.0, float(poll_timeout))
        while time.monotonic() <= deadline:
            poll_req = urllib.request.Request(
                f"{self.api_base}/media/{encoded_media}",
                headers=self._api_headers(token),
                method="GET",
            )
            try:
                with urllib.request.urlopen(poll_req, timeout=20) as resp:
                    status_data = json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                self.last_error = type(exc).__name__
                return None
            status = str((status_data or {}).get("status") or "").lower()
            if status in ("ready", "finalised", "finalized", "completed"):
                self.last_error = ""
                return media_uuid
            if status in ("failed", "error", "rejected"):
                self.last_error = f"media_status_{status}"
                print(f"[Fanvue] Media status failed ({status}).")
                return None
            time.sleep(poll_interval)
        self.last_error = "media_poll_timeout"
        print("[Fanvue] Media poll timed out.")
        return None

    def create_post(
        self,
        text: str,
        media_uuids: Optional[List[str]] = None,
        *,
        audience: Optional[str] = None,
        price_cents: Optional[int] = None,
        publish_at: Optional[str] = None,
        media_preview_uuid: Optional[str] = None,
    ) -> Optional[dict]:
        """Create a Fanvue post via ``POST /posts``. Never retries on uncertain outcome."""
        self.last_outcome = "not_sent"
        self.last_error = ""
        chosen_audience = (audience or config.fanvue_audience or "subscribers").strip()
        if chosen_audience not in VALID_AUDIENCES:
            self.last_outcome = "rejected"
            self.last_error = "invalid_audience"
            return None
        uuids = [str(u).strip() for u in (media_uuids or []) if str(u).strip()]
        if price_cents is not None:
            if not uuids:
                self.last_outcome = "rejected"
                self.last_error = "price_requires_media"
                return None
            if int(price_cents) < 300:
                self.last_outcome = "rejected"
                self.last_error = "price_below_minimum"
                return None

        token = self.ensure_access_token()
        if not token:
            self.last_outcome = "rejected"
            return None

        payload: Dict[str, object] = {"audience": chosen_audience}
        if (text or "").strip():
            payload["text"] = text.strip()[:5000]
        if uuids:
            payload["mediaUuids"] = uuids
        if price_cents is not None:
            payload["price"] = int(price_cents)
        if publish_at:
            payload["publishAt"] = str(publish_at).strip()
        if media_preview_uuid:
            payload["mediaPreviewUuid"] = str(media_preview_uuid).strip()

        req = urllib.request.Request(
            f"{self.api_base}/posts",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._api_headers(token, content_type="application/json"),
            method="POST",
        )
        self.last_outcome = "uncertain"
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.last_outcome = "completed"
            self.invalidate_live_cache()
            return data if isinstance(data, dict) else {"raw": data}
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                self.last_outcome = "rejected"
                self.last_error = f"http_{exc.code}"
            else:
                self.last_outcome = "uncertain"
                self.last_error = f"http_{exc.code}"
            print(f"[Fanvue] Create post failed: HTTP {exc.code}.")
            return None
        except Exception as exc:
            # POST /posts is not idempotent: treat timeout/network failures as uncertain and never retry.
            self.last_outcome = "uncertain"
            self.last_error = type(exc).__name__
            print(f"[Fanvue] Create post outcome uncertain: {type(exc).__name__}.")
            return None

    def _api_get(self, path: str, params: Optional[Dict[str, object]] = None) -> Optional[dict]:
        """Perform an authenticated GET request against Fanvue's REST API."""
        token = self.ensure_access_token()
        if not token:
            return None
        query = {k: str(v) for k, v in (params or {}).items() if v is not None}
        url = f"{self.api_base}/{path.lstrip('/')}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        req = urllib.request.Request(url, headers=self._api_headers(token), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.last_error = ""
            return data if isinstance(data, dict) else {"data": data}
        except urllib.error.HTTPError as exc:
            self.last_error = f"http_{exc.code}"
            if exc.code != 403:
                print(f"[Fanvue] GET {path} failed: HTTP {exc.code}.")
            return None
        except Exception as exc:
            self.last_error = type(exc).__name__
            print(f"[Fanvue] GET {path} failed: {type(exc).__name__}.")
            return None

    def get_me(self) -> Optional[dict]:
        """Fetch the authenticated creator profile (requires ``read:self``)."""
        return self._api_get("/users/me")

    def list_posts(
        self,
        *,
        size: int = 10,
        cursor: Optional[str] = None,
        include_unpublished: bool = False,
    ) -> Optional[dict]:
        """List creator posts (requires ``read:post``)."""
        return self._api_get("/posts", {
            "size": max(1, min(int(size), 50)),
            "cursor": cursor,
            "includeUnpublished": "true" if include_unpublished else None,
        })

    def get_earnings_summary(
        self,
        *,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[dict]:
        """Fetch earnings summary in USD cents (requires ``read:insights``)."""
        return self._api_get("/insights/earnings/summary", {
            "startDate": start_date,
            "endDate": end_date,
        })

    def list_notifications(self, *, limit: int = 15, cursor: Optional[str] = None) -> Optional[dict]:
        """Fetch recent account notifications (requires ``read:self``)."""
        return self._api_get("/notifications", {"limit": max(1, min(int(limit), 50)), "cursor": cursor})

    def live_page_overview(self, *, post_limit: int = 5) -> Dict[str, object]:
        """Build a sanitized live snapshot of the creator's Fanvue page.

        Omits private account fields (such as email and KYC status) and degrades
        gracefully when optional read scopes (``read:post``, ``read:insights``)
        are not yet granted.
        """
        me = self.get_me()
        if not isinstance(me, dict):
            return {}
        fan_counts = me.get("fanCounts") if isinstance(me.get("fanCounts"), dict) else {}
        content_counts = me.get("contentCounts") if isinstance(me.get("contentCounts"), dict) else {}
        overview: Dict[str, object] = {
            "live_profile": {
                "handle": str(me.get("handle") or ""),
                "display_name": str(me.get("displayName") or ""),
                "bio": str(me.get("bio") or "")[:400],
                "is_discoverable": bool(me.get("isDiscoverable")) if me.get("isDiscoverable") is not None else None,
                "likes_count": me.get("likesCount"),
                "followers_count": fan_counts.get("followersCount"),
                "subscribers_count": fan_counts.get("subscribersCount"),
                "content_counts": {
                    "post_count": content_counts.get("postCount"),
                    "image_count": content_counts.get("imageCount"),
                    "video_count": content_counts.get("videoCount"),
                    "audio_count": content_counts.get("audioCount"),
                    "pay_to_view_post_count": content_counts.get("payToViewPostCount"),
                },
            }
        }

        posts = self.list_posts(size=max(1, min(int(post_limit), 20)))
        if isinstance(posts, dict) and isinstance(posts.get("data"), list):
            overview["live_posts"] = [
                {
                    "uuid": str(p.get("uuid") or ""),
                    "text": str(p.get("text") or "")[:160],
                    "audience": p.get("audience"),
                    "price": p.get("price"),
                    "likes_count": p.get("likesCount"),
                    "comments_count": p.get("commentsCount"),
                    "is_pinned": bool(p.get("isPinned")),
                    "published_at": p.get("publishedAt"),
                    "media_count": len(p.get("mediaUuids") or []),
                }
                for p in posts["data"]
                if isinstance(p, dict)
            ]

        earnings = self.get_earnings_summary()
        totals = earnings.get("totals") if isinstance(earnings, dict) else None
        if isinstance(totals, dict):
            compact_totals: Dict[str, object] = {}
            for key_src, key_dst in (("allTime", "all_time"), ("thisMonth", "this_month")):
                bucket = totals.get(key_src)
                if isinstance(bucket, dict):
                    compact_totals[key_dst] = {
                        "gross": bucket.get("gross"),
                        "net": bucket.get("net"),
                    }
            if compact_totals:
                overview["earnings_summary"] = compact_totals

        notifs = self.list_notifications(limit=8)
        if isinstance(notifs, dict) and isinstance(notifs.get("data"), list):
            items: List[Dict[str, object]] = []
            for n in notifs["data"][:8]:
                if not isinstance(n, dict):
                    continue
                row: Dict[str, object] = {
                    "event_type": n.get("eventType"),
                    "created_at": n.get("createdAt"),
                    "is_read": bool(n.get("isRead")),
                }
                originator = n.get("originator")
                if isinstance(originator, dict) and originator.get("handle"):
                    row["from_handle"] = str(originator["handle"])
                items.append(row)
            overview["recent_notifications"] = items

        return overview

    def invalidate_live_cache(self) -> None:
        """Clear this client instance's cached live page overview."""
        self._live_cache = {"at": 0.0, "data": None, "post_limit": None}

    def cached_live_page_overview(
        self,
        *,
        post_limit: int = 5,
        ttl: Optional[float] = None,
    ) -> Dict[str, object]:
        """Return an instance-cached sanitized live page overview; never caches empty failures."""
        max_age = self._live_cache_ttl if ttl is None else max(0.0, float(ttl))
        limit = max(1, min(int(post_limit), 20))
        now = time.monotonic()
        cached_data = self._live_cache.get("data")
        cached_at = float(self._live_cache.get("at") or 0.0)
        if (
            isinstance(cached_data, dict)
            and cached_data
            and self._live_cache.get("post_limit") == limit
            and (now - cached_at) < max_age
        ):
            return dict(cached_data)
        live_data = self.live_page_overview(post_limit=limit)
        if isinstance(live_data, dict) and live_data:
            self._live_cache = {
                "at": time.monotonic(),
                "data": dict(live_data),
                "post_limit": limit,
            }
            return dict(live_data)
        return live_data if isinstance(live_data, dict) else {}


fanvue_client = FanvueClient()
