"""The Telegram Bot API: messages, bubbles, photos and updates, sent through the durable outbox.

Dry runs only record to data/logs/telegram_outbox.jsonl.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

from .persona import worded
from . import shutdown
from .config import config, LOGS_DIR
from .context_engine import home_now
from .storage import file_lock


_MAX_PHOTO_BYTES = 10 * 1024 * 1024


def _photo_file_id(msg: Dict[str, Any]) -> Optional[str]:
    """The file id of a photo (or image file) in a Telegram message: the largest size up to 1600 px."""
    sizes = [p for p in (msg.get("photo") or []) if isinstance(p, dict) and p.get("file_id")]
    if sizes:
        fitting = [p for p in sizes if max(p.get("width", 0), p.get("height", 0)) <= 1600] or sizes[:1]
        return max(fitting, key=lambda p: p.get("width", 0) * p.get("height", 0))["file_id"]
    doc = msg.get("document") or {}
    if str(doc.get("mime_type", "")).startswith("image/") and int(doc.get("file_size") or 0) <= _MAX_PHOTO_BYTES:
        return doc.get("file_id")
    return None


def _voice_file_info(msg: Dict[str, Any]) -> tuple[Optional[str], int, str]:
    """Return ``(file_id, duration_seconds, suffix)`` for an eligible voice/audio message, else ``(None, 0, '')``."""
    voice = msg.get("voice")
    if isinstance(voice, dict) and voice.get("file_id"):
        size = int(voice.get("file_size") or 0)
        duration = int(voice.get("duration") or 0)
        if size <= _MAX_PHOTO_BYTES and duration <= 300:
            return str(voice["file_id"]), duration, ".ogg"
    audio = msg.get("audio")
    if isinstance(audio, dict) and audio.get("file_id"):
        size = int(audio.get("file_size") or 0)
        duration = int(audio.get("duration") or 0)
        if size <= _MAX_PHOTO_BYTES and duration <= 300:
            mime = str(audio.get("mime_type") or "").lower()
            name = str(audio.get("file_name") or "").lower()
            suffix = ".mp3"
            for ext, token in ((".ogg", "ogg"), (".wav", "wav"), (".m4a", "m4a"), (".m4a", "mp4"), (".flac", "flac"), (".opus", "opus"), (".webm", "webm")):
                if token in mime or name.endswith(ext):
                    suffix = ext
                    break
            return str(audio["file_id"]), duration, suffix
    return None, 0, ""


TELEGRAM_OUTBOX_FILE = LOGS_DIR / "telegram_outbox.jsonl"


def _failure_reason(err: str) -> str:
    """Short, single-line failure reason for the operator; never empty."""
    text = " ".join(str(err or "").split()).rstrip(".")
    return (text[:200] + "...") if len(text) > 200 else (text or "no reason was reported")


TYPING_EVERY_SECONDS = 4.0  # Telegram drops the sign after about five
MAX_BUBBLES = 6  # each bubble is its own delivery, so there is an upper limit
RETRY_WAITS = (2.0, 6.0)  # seconds before a message that certainly did not leave is tried again
MAX_RETRY_WAIT = 60.0  # when Telegram asks for a longer pause, the next wakeup sends it

# What he can send besides words and pictures, by its name in the Bot API. She knows it came, not what is in it.
_OTHER_CONTENT = {
    "voice": "a voice message", "audio": "an audio file", "video": "a video", "video_note": "a round video message",
    "animation": "a GIF", "sticker": "a sticker", "location": "a location", "contact": "a contact", "poll": "a poll",
    "dice": "a dice roll", "document": "a file",
}


def _other_content(msg: Dict[str, Any]) -> str:
    """A note about anything he sent that she cannot open, or "" (words, pictures and Telegram's own notices)."""
    for kind, name in _OTHER_CONTENT.items():
        sent = msg.get(kind)
        if not isinstance(sent, dict) or (kind == "document" and "animation" in msg):
            continue
        about = [str(sent["emoji"])] if sent.get("emoji") else []
        if sent.get("duration"):
            about.append(f"{int(sent['duration'])} seconds")
        detail = f" ({', '.join(about)})" if about else ""
        return worded(f"[He sent you ⟦{name}⟧⟦{detail}⟧") + ("]" if kind in {"sticker", "dice"} else ", which you can't open here.]")
    return ""


def _reply_context(msg: Dict[str, Any]) -> str:
    """Short context note when a Telegram message swipe-replies to an earlier message.

    Used strictly as conversational context (``heard``), never for directive authorization.
    """
    ref = msg.get("reply_to_message")
    if not isinstance(ref, dict):
        return ""
    snippet = " ".join(str(ref.get("text") or ref.get("caption") or "").split())
    if not snippet:
        if _photo_file_id(ref):
            snippet = "a photo"
        else:
            other = _other_content(ref)
            snippet = other.strip("[]") if other else ""
    if not snippet:
        return ""
    if len(snippet) > 240:
        snippet = snippet[:237].rstrip() + "..."
    is_bot = bool((ref.get("from") or {}).get("is_bot"))
    label = "your earlier message" if is_bot else "his earlier message"
    return worded(f"[Replying to {label}: ⟦{snippet}⟧]")


def _edit_queued(queue: Dict[str, Any], message_id, text: str) -> bool:
    """He changed a message that still waits for her answer: it is answered as it reads now. Had she read it already, she knows what it first said."""
    changed = False
    for item in queue.values():
        if item.get("message_id") != message_id or item.get("text") == text:
            continue
        before = str(item.get("text") or "")
        if item.get("heard"):
            first = item.setdefault("first_text", before)
            plain = str(item.get("heard_plain") or item["heard"])
            plain = plain.replace(before, text, 1) if before and before in plain else f"{text}\n{plain}"
            item["heard_plain"] = plain
            item["heard"] = plain + worded(f"\n[He edited this after you first read it. It first said: ⟦{first}⟧]")
        item["text"] = text
        changed = True
    return changed


def _never_left(exc: BaseException) -> bool:
    """True only when no connection was made at all, so nothing can have arrived. A timeout may have."""
    import errno
    import socket
    import requests
    from urllib3.exceptions import NameResolutionError, NewConnectionError
    if isinstance(exc, requests.exceptions.ConnectionError) and exc.args:
        reason = getattr(exc.args[0], "reason", exc.args[0])
        return isinstance(reason, (NewConnectionError, NameResolutionError))
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, (socket.gaierror, ConnectionRefusedError)) or (
        isinstance(reason, OSError) and reason.errno in {errno.ENETUNREACH, errno.EHOSTUNREACH})


def _refusal(status: int, body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What Telegram's own error answer means: refused and never delivered, or None when that is not certain (5xx)."""
    if not 400 <= status < 500:
        return None
    after = (body.get("parameters") or {}).get("retry_after") if isinstance(body, dict) else None
    return {"refused": status == 400, "retry_after": float(after or RETRY_WAITS[-1]) if status == 429 else None}


def _error_kind(exc: BaseException) -> str:
    """Which error stopped a send, by type only (e.g. ``URLError(gaierror)``, ``TimeoutError``): never its text."""
    reason = getattr(exc, "reason", None)
    return type(exc).__name__ + (f"({type(reason).__name__})" if isinstance(reason, BaseException) else "")

class TelegramTransport:
    """Sending and receiving over the Telegram Bot API."""

    TELEGRAM_MAX_CHARS = 3900
    last_abandoned = False  # the last message was not sent because the operator had closed its delivery for good
    last_refused = False  # Telegram does not accept the last message itself, so sending it again is no use

    def __init__(self):
        self.bot_token = config.telegram_bot_token
        self.chat_id = config.telegram_chat_id
        self.operator_handle = config.operator_telegram_handle

    def _log_to_outbox(self, entry: Dict[str, Any]) -> None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with file_lock(TELEGRAM_OUTBOX_FILE):
            with open(TELEGRAM_OUTBOX_FILE, "a", encoding="utf-8") as f:
                safe = {k:v for k,v in entry.items() if k != "text"}
                safe["text"] = "[private message to my human]"
                f.write(json.dumps(safe, ensure_ascii=False) + "\n")

    def send_telegram_message(
        self,
        text: str,
        dry_run: Optional[bool] = None,
    ) -> bool:
        """
        Sends an outbound text message to the human creator on Telegram.
        Falls back cleanly to local outbox logging in dry-run or if the bot token is unset.
        """
        from .runtime import may_publish
        is_dry = (dry_run if dry_run is not None else config.dry_run) or not may_publish()
        self.last_abandoned = self.last_refused = False
        if not text.strip():
            return False
        chunks = self._chunk_telegram_text(text)
        if len(chunks) > 1:
            base = getattr(self, "action_identity", "")
            try:
                for idx, chunk in enumerate(chunks, start=1):
                    if base:
                        self.action_identity = f"{base}:p{idx}"
                    if not self.send_telegram_message(chunk, dry_run=dry_run):
                        return False
            finally:
                self.action_identity = base
            return True
        now_home = home_now().strftime("%Y-%m-%d %H:%M:%S %Z")

        outbox_entry = {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "local_time": now_home,
            "recipient": "operator",
            "text": text,
            "dry_run": is_dry,
            "status": "pending",
        }

        if is_dry:
            print("\n[DRY-RUN Telegram -> operator]")
            print("  [private message redacted]")
            outbox_entry["status"] = "simulated_dry_run"
            self._log_to_outbox(outbox_entry)
            return True

        token = config.telegram_bot_token or self.bot_token
        chat_id = config.telegram_chat_id or self.chat_id

        if not token or not chat_id:
            print("\n[Telegram Notice] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not configured yet in environment.")
            print("[Telegram] Private message retained; credentials unavailable.")
            outbox_entry["status"] = "token_missing_saved_to_outbox"
            self._log_to_outbox(outbox_entry)
            return False

        payload = {
            "chat_id": chat_id,
            "text": text,
        }

        from .delivery import Outbox, action_key
        identity = getattr(self, "action_identity", "") or (home_now().date().isoformat() + ":" + text)
        key = action_key("telegram.sendMessage", identity + ":" + text)

        receipt = Outbox().send(key, "telegram.sendMessage", payload, lambda _, body: self._deliver("sendMessage", body))
        self.last_abandoned = not receipt.get("id") and Outbox().abandoned(key)
        outbox_entry["status"] = "delivered" if receipt.get("id") else "not delivered or uncertain"
        self._log_to_outbox(outbox_entry)
        return bool(receipt.get("id"))

    def _post(self, method: str, body: Dict[str, Any]):
        """One request: (receipt, seconds until another try); the wait is None when there is no point or no certainty."""
        from .delivery import NOT_SENT
        token = config.telegram_bot_token or self.bot_token
        try:
            req = urllib.request.Request(f"{config.telegram_api}/bot{token}/{method}", data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=12) as response:
                answer = json.loads(response.read().decode("utf-8"))
            if answer.get("ok"):
                result = answer.get("result")
                return {"id": result.get("message_id") if isinstance(result, dict) else "done"}, None
        except urllib.error.HTTPError as exc:
            try:
                refusal = _refusal(exc.code, json.loads(exc.read().decode("utf-8")))
            except ValueError:
                refusal = _refusal(exc.code, {})
            if refusal:
                print(f"[Telegram] Not accepted (HTTP {exc.code}); private details redacted.")
                self.last_refused = refusal["refused"]
                return NOT_SENT, refusal["retry_after"]
            print(f"[Telegram] Delivery uncertain (HTTP {exc.code}); private details redacted.")
        except Exception as exc:
            if _never_left(exc):
                print(f"[Telegram] Not sent, no connection ({_error_kind(exc)}).")
                return NOT_SENT, 0.0
            print(f"[Telegram] Delivery uncertain ({_error_kind(exc)}); private details redacted.")
        return {}, None

    def _deliver(self, method: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """The receipt, trying again only while it is certain that nothing arrived."""
        receipt: Dict[str, Any] = {}
        for wait in (*RETRY_WAITS, None):
            receipt, asked = self._post(method, body)
            if asked is None or wait is None or asked > MAX_RETRY_WAIT or shutdown.requested():
                break
            shutdown.interruptible(lambda: time.sleep(asked or wait))
            if shutdown.requested():
                break
        return receipt

    def _react(self, message_id, emoji: str, dry_run: Optional[bool] = None) -> bool:
        """Put her emoji on his message. Setting the same one again changes nothing, so an uncertain one is simply repeated."""
        from .runtime import may_publish
        self.last_abandoned = self.last_refused = False
        if (dry_run if dry_run is not None else config.dry_run) or not may_publish():
            print("[DRY-RUN Telegram] reaction [redacted]")
            return True
        chat_id = config.telegram_chat_id or self.chat_id
        if not (config.telegram_bot_token or self.bot_token) or not chat_id:
            return False
        if message_id is None:
            self.last_refused = True
            return False
        body = {"chat_id": chat_id, "message_id": message_id, "reaction": [{"type": "emoji", "emoji": emoji}]}
        return bool(self._deliver("setMessageReaction", body).get("id"))

    @staticmethod
    def _chunk_telegram_text(text: str, limit: int = TELEGRAM_MAX_CHARS) -> list[str]:
        """Split oversized Telegram messages below Bot API limits without dropping content."""
        if len(text) <= limit:
            return [text]
        chunks = []
        remaining = text
        while len(remaining) > limit:
            window = remaining[: limit + 1]
            cut = -1
            for sep in ("\n\n", "\n", " "):
                pos = window.rfind(sep)
                if pos > 0:
                    cut = pos
                    break
            if cut <= 0:
                part = remaining[:limit]
                remaining = remaining[limit:]
            else:
                part = remaining[:cut].rstrip()
                remaining = remaining[cut:].lstrip()
                if not part:
                    part = remaining[:limit]
                    remaining = remaining[limit:]
            if part:
                chunks.append(part)
        if remaining.strip():
            chunks.append(remaining.strip() if chunks else remaining)
        return chunks or [text[:limit]]

    @staticmethod
    def _split_bubbles(text: str) -> list[str]:
        """Split mobile chat bubbles on || lines or blank lines (past MAX_BUBBLES the rest stays in the last one)."""
        raw = str(text or "").strip()
        if not raw:
            return []
        parts = [
            p.strip()
            for p in re.split(r"(?m)^[ \t]*\|{2,}[ \t]*|\n[ \t]*\n+", raw)
            if p.strip()
        ]
        if len(parts) > MAX_BUBBLES:
            return parts[:MAX_BUBBLES - 1] + ["\n".join(parts[MAX_BUBBLES - 1:])]
        return parts or [raw]

    @staticmethod
    def _bubble_delay_seconds(bubble: str) -> float:
        """Short physical typing pause proportional to the next bubble's length."""
        return min(max(0.8 + len(str(bubble or "")) * 0.03, 1.0), 4.0)

    def _send_typing_action(self, token: str, chat_id: str) -> None:
        """Best-effort Telegram typing indicator between bubbles; never blocks delivery."""
        if not token or not chat_id:
            return
        try:
            url = f"{config.telegram_api}/bot{token}/sendChatAction"
            body = json.dumps({"chat_id": chat_id, "action": "typing"}).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=3):
                pass
        except Exception:
            pass

    @contextlib.contextmanager
    def typing(self, is_dry: bool):
        """Show him that she is writing for as long as the block runs. Never delays or breaks what happens in it."""
        from .runtime import may_publish
        token = config.telegram_bot_token or self.bot_token
        chat_id = config.telegram_chat_id or self.chat_id
        if is_dry or not may_publish() or not token or not chat_id:
            yield
            return
        over = threading.Event()

        def show():
            while not over.is_set():
                self._send_typing_action(token, chat_id)
                over.wait(TYPING_EVERY_SECONDS)

        sign = threading.Thread(target=show, name="telegram-typing", daemon=True)
        sign.start()
        try:
            yield
        finally:
            over.set()
            sign.join(timeout=1)  # so that no late sign follows her message

    def send_telegram_bubbles(self, text: str, dry_run: Optional[bool] = None, sleep=None) -> bool:
        """Send one Telegram message, or several short consecutive bubbles split on || with natural typing pauses.

        Every bubble, the first too, is typed first: he sees her typing only once there is something to send.
        """
        from .runtime import may_publish
        sleep = sleep or time.sleep
        bubbles = self._split_bubbles(text) or [text]
        is_dry = (dry_run if dry_run is not None else config.dry_run) or not may_publish()
        token = config.telegram_bot_token or self.bot_token
        chat_id = config.telegram_chat_id or self.chat_id
        base = getattr(self, "action_identity", "")
        all_sent = True
        try:
            for idx, bubble in enumerate(bubbles, start=1):
                if base and len(bubbles) > 1:  # a single message keeps its own delivery identity, as before
                    self.action_identity = f"{base}:b{idx}"
                if not is_dry and token and chat_id and not shutdown.requested():
                    from .delivery import Outbox, action_key
                    bkey = action_key("telegram.sendMessage", f"{self.action_identity or ''}:{bubble}")
                    if not (base and Outbox().read_status(bkey) == "delivered"):
                        self._send_typing_action(token, chat_id)
                        sleep(self._bubble_delay_seconds(bubble))
                ok = self.send_telegram_message(bubble, dry_run=dry_run)
                if not ok:
                    all_sent = False
                    break
        finally:
            self.action_identity = base
        return all_sent

    @staticmethod
    def _prepare_jpeg_for_telegram(image_bytes: bytes, max_bytes: int = _MAX_PHOTO_BYTES) -> Optional[bytes]:
        import io
        from PIL import Image
        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                im = opened.convert("RGB")
        except Exception:
            return None
        def _enc(img, quality: int) -> bytes:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            return buf.getvalue()
        quality = 92
        data = _enc(im, quality)
        while len(data) > max_bytes and quality > 55:
            quality -= 5
            data = _enc(im, quality)
        while len(data) > max_bytes and min(im.size) > 480:
            im = im.resize((max(480, int(im.width * 0.85)), max(480, int(im.height * 0.85))), Image.Resampling.LANCZOS)
            data = _enc(im, quality)
        return data if len(data) <= max_bytes else None

    def send_telegram_photo(
        self,
        image_bytes: bytes,
        caption: str = "",
        dry_run: Optional[bool] = None,
    ) -> bool:
        """
        Sends an outbound private photo to the human creator on Telegram via sendPhoto.
        Never publishes to Bluesky; logs only redacted metadata to telegram_outbox.jsonl.
        """
        import hashlib
        import requests
        from .runtime import may_publish

        is_dry = (dry_run if dry_run is not None else config.dry_run) or not may_publish()
        if not image_bytes:
            return False
        now_home = home_now().strftime("%Y-%m-%d %H:%M:%S %Z")
        digest = hashlib.sha256(image_bytes).hexdigest()[:16]
        outbox_entry = {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "local_time": now_home,
            "recipient": "operator",
            "action": "sendPhoto",
            "image_sha256": digest,
            "bytes": len(image_bytes),
            "dry_run": is_dry,
            "status": "pending",
        }

        if is_dry:
            print("\n[DRY-RUN Telegram Photo -> operator]")
            print(f"  [private image redacted: {len(image_bytes)} bytes]")
            outbox_entry["status"] = "simulated_dry_run"
            self._log_to_outbox(outbox_entry)
            return True

        token = config.telegram_bot_token or self.bot_token
        chat_id = config.telegram_chat_id or self.chat_id
        if not token or not chat_id:
            print("\n[Telegram Notice] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not configured yet in environment.")
            print("[Telegram] Private photo retained; credentials unavailable.")
            outbox_entry["status"] = "token_missing_saved_to_outbox"
            self._log_to_outbox(outbox_entry)
            return False

        upload_bytes = self._prepare_jpeg_for_telegram(image_bytes)
        if not upload_bytes:
            print("[Telegram] Photo could not be prepared as JPEG under size limit.")
            return False

        telegram_url = f"{config.telegram_api}/bot{token}/sendPhoto"
        from .delivery import NOT_SENT, Outbox, action_key
        identity = getattr(self, "action_identity", "") or (home_now().date().isoformat() + ":" + digest)
        key = action_key("telegram.sendPhoto", f"{identity}:{digest}")
        frozen_body = {"chat_id": chat_id, "image_sha256": digest, "bytes": len(upload_bytes)}

        def transport(endpoint, body):
            try:
                form = {"chat_id": chat_id}
                if caption and caption.strip():
                    form["caption"] = caption.strip()[:900]
                resp = requests.post(
                    telegram_url,
                    data=form,
                    files={"photo": ("photo.jpg", upload_bytes, "image/jpeg")},
                    timeout=25,
                )
                try:
                    result = resp.json() if resp.status_code == 200 else {}
                    if result.get("ok"):
                        return {"id": result.get("result", {}).get("message_id")}
                    if _refusal(resp.status_code, {}):
                        print(f"[Telegram] Photo not accepted (HTTP {resp.status_code}).")
                        return NOT_SENT
                finally:
                    close = getattr(resp, "close", None)
                    if callable(close):
                        close()
            except Exception as exc:
                if _never_left(exc):
                    print(f"[Telegram] Photo not sent, no connection ({_error_kind(exc)}).")
                    return NOT_SENT
                print(f"[Telegram] Photo delivery uncertain ({_error_kind(exc)}); private details redacted.")
            return {}

        receipt = Outbox().send(key, "telegram.sendPhoto", frozen_body, transport)
        outbox_entry["status"] = "delivered" if receipt.get("id") else "uncertain"
        self._log_to_outbox(outbox_entry)
        return bool(receipt.get("id"))

    def wait_for_updates(self, seconds: int) -> str:
        """Wait up to ``seconds`` for anything new: "message", "quiet", "conflict" (another reader) or "failed".

        It confirms, reads and keeps nothing, so it can be broken off at any time; ``get_operator_messages`` does the fetching.
        """
        from .memory_store import memory_store
        from .runtime import may_publish
        token = config.telegram_bot_token or self.bot_token
        if not token or not may_publish():
            return "failed"
        params = {"timeout": int(seconds), "limit": 1}
        last_update_id = memory_store.get_telegram_last_update_id()
        if last_update_id > 0:
            params["offset"] = last_update_id + 1
        request = urllib.request.Request(f"{config.telegram_api}/bot{token}/getUpdates?{urllib.parse.urlencode(params)}",
                                         headers={"User-Agent": "PersonaBase/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=seconds + 10) as resp:
                return "message" if json.loads(resp.read().decode("utf-8")).get("result") else "quiet"
        except urllib.error.HTTPError as error:
            return "conflict" if error.code == 409 else "failed"
        except Exception:
            return "failed"

    def get_operator_messages(self, dry_run: Optional[bool] = None) -> list[Dict[str, Any]]:
        """
        Polls the Telegram Bot API for incoming messages sent by my human.
        Only processes messages matching the operator's chat ID.
        """
        from .runtime import may_publish
        is_dry = (dry_run if dry_run is not None else config.dry_run) or not may_publish()
        if is_dry:
            return []

        token = config.telegram_bot_token or self.bot_token
        if not token:
            return []

        from .memory_store import memory_store
        last_update_id = memory_store.get_telegram_last_update_id()

        params = {"timeout": 3}
        if last_update_id > 0:
            params["offset"] = last_update_id + 1

        query = urllib.parse.urlencode(params)
        url = f"{config.telegram_api}/bot{token}/getUpdates?{query}"

        operator_chat_id = str(config.telegram_chat_id or self.chat_id or "").strip()

        messages: list[Dict[str, Any]] = []
        edits: list[tuple] = []
        highest_seen = 0
        ignored = 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PersonaBase/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for update in data.get("result", []):
                    up_id = update.get("update_id")
                    if isinstance(up_id, int):
                        highest_seen = max(highest_seen, up_id)
                    changed = update.get("edited_message")
                    msg = changed or update.get("message", {})
                    sender = msg.get("from", {})
                    sender_username = (sender.get("username") or "").lower().lstrip("@")
                    sender_id = str(sender.get("id", "")).strip()
                    chat_id = str(msg.get("chat", {}).get("id", "")).strip()
                    text = (msg.get("text") or msg.get("caption") or "").strip()
                    photo_id = _photo_file_id(msg)
                    voice_id, voice_dur, voice_suffix = (None, 0, "") if photo_id else _voice_file_info(msg)
                    other = "" if photo_id else _other_content(msg)
                    reply_to = _reply_context(msg)

                    if not text and not photo_id and not other:
                        continue

                    # Authenticate: sender must be my human (handle or chat_id)
                    is_operator = (
                        bool(operator_chat_id) and sender_id == operator_chat_id and chat_id == operator_chat_id
                    )

                    if is_operator and changed:
                        if text:
                            edits.append((msg.get("message_id"), text))
                    elif is_operator:
                        messages.append({
                            "update_id": up_id,
                            "message_id": msg.get("message_id"),
                            "from": sender_username or sender_id,
                            "chat_id": chat_id,
                            "text": text,
                            "date": msg.get("date"),
                            **({"photo_file_id": photo_id} if photo_id else {}),
                            **({"voice_file_id": voice_id, "voice_duration": voice_dur, "voice_suffix": voice_suffix} if voice_id else {}),
                            **({"sent_you": other} if other else {}),
                            **({"reply_to": reply_to} if reply_to else {}),
                        })
                    else:
                        ignored += 1
        except Exception as e:
            print("[OperatorNotifier] Polling failed; details redacted.")
        if ignored:
            # Counts only: workflow logs of a public repository are public.
            print(f"[Telegram Notice] Ignored {ignored} message(s) from unauthorized senders.")

        # Queue encrypted messages durably before acknowledging Telegram updates.
        from .vault import vault
        from .storage import read_json, write_json
        from .delivery import checkpoint
        queue_file = vault.vault_dir / "telegram_inbox.json"
        queue = read_json(queue_file, {})
        for item in messages:
            queue.setdefault(str(item["update_id"]), item)
        requeued = [_edit_queued(queue, message_id, text) for message_id, text in edits]
        if messages or any(requeued):
            write_json(queue_file, queue)
            checkpoint()
        if edits:
            from .operator_channel import OperatorChannel
            for message_id, text in edits:
                OperatorChannel().edited(message_id, text)
        # Acknowledge every fetched update (operator messages are durably queued above), so ignored
        # updates from other senders are not fetched again on every wakeup.
        if highest_seen > last_update_id:
            memory_store.set_telegram_last_update_id(highest_seen)
            self._confirm_telegram_updates(token, highest_seen)
        return list(queue.values())

    def _with_photo(self, text: str, file_id: Optional[str], is_dry: bool) -> str:
        """His message as she takes it in: the words, plus what she sees in a photo he sent."""
        if not file_id:
            return text
        seen = ""
        if not is_dry:
            from .generator import generator
            image = self._download_telegram_file(file_id)
            seen = generator.describe_operator_photo(image, text) if image else ""
            print(f"[Telegram] Photo from my human {'viewed' if seen else 'could not be viewed'}; details redacted.")
        note = (worded(f"[He sent you a photo. What you see in it: ⟦{seen}⟧]") if seen
                else worded("[He sent you a photo, but it would not open for you.]"))
        return f"{text}\n{note}" if text else note

    def _with_voice(self, text: str, file_id: Optional[str], duration: int = 0, suffix: str = ".ogg", is_dry: bool = False) -> tuple[str, bool]:
        """Transcribe a voice/audio message locally when ``VOICE_STT`` is enabled. Returns ``(updated_text, ok)``."""
        if not file_id or not config.voice_stt or is_dry:
            return text, False
        from . import voice_stt
        raw = self._download_telegram_file(file_id)
        if not raw:
            return text, False
        transcript = voice_stt.transcribe_audio_bytes(raw, suffix=suffix)
        if not transcript:
            return text, False
        print(f"[Telegram] Voice message from my human transcribed ({len(transcript)} chars); details redacted.")
        dur_note = f" ({duration} seconds)" if duration else ""
        note = worded(f"[He sent you a voice message⟦{dur_note}⟧. What he said: ⟦{transcript}⟧]")
        return (f"{text}\n{note}" if text else note), True

    def _download_telegram_file(self, file_id: str) -> Optional[bytes]:
        """Bytes of a file he sent (up to 10 MB), or None."""
        import requests
        token = config.telegram_bot_token or self.bot_token
        if not token or not file_id:
            return None
        try:
            meta_resp = requests.get(
                f"{config.telegram_api}/bot{token}/getFile",
                params={"file_id": file_id},
                timeout=15,
                allow_redirects=False,
            )
            try:
                if meta_resp.status_code != 200:
                    return None
                info = meta_resp.json()
            finally:
                close_meta = getattr(meta_resp, "close", None)
                if callable(close_meta):
                    close_meta()
            path = (info.get("result") or {}).get("file_path")
            if not info.get("ok") or not path:
                return None
            resp = requests.get(
                f"{config.telegram_api}/file/bot{token}/{path}",
                timeout=30,
                stream=True,
                allow_redirects=False,
            )
            try:
                if resp.status_code != 200:
                    return None
                buf = bytearray()
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > _MAX_PHOTO_BYTES:
                        return None
                return bytes(buf)
            finally:
                close_resp = getattr(resp, "close", None)
                if callable(close_resp):
                    close_resp()
        except Exception:
            print("[Telegram] Photo download failed; details redacted.")
            return None

    @staticmethod
    def _confirm_telegram_updates(token: str, highest_seen: int) -> None:
        """Tell Telegram the fetched updates are handled, so they stop showing as waiting.

        Telegram only drops updates when getUpdates is called with a higher offset; without this the
        last message would keep showing as unread to anything else that looks.
        Best effort: the stored offset already prevents processing anything twice.
        """
        query = urllib.parse.urlencode({"offset": highest_seen + 1, "limit": 1, "timeout": 0})
        try:
            req = urllib.request.Request(f"{config.telegram_api}/bot{token}/getUpdates?{query}",
                                         headers={"User-Agent": "PersonaBase/1.0"})
            with urllib.request.urlopen(req, timeout=8):
                pass
        except Exception:
            print("[OperatorNotifier] Update confirmation failed; it is retried on the next fetch.")
