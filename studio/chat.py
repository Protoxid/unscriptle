"""A chat like the one on Telegram, on Studio's own page, to try a character out before or beside the real thing.

The character runs its usual program (``agent_runner.py --daemon``); only the address of Telegram is another one. ``Room`` is that
address: a small stand-in on this computer that answers what the program asks Telegram, so typing, several messages, reactions,
answering later, edits and photos come from the same code as on Telegram. A test has a memory of its own in ``data/test_chat``,
which is deleted when it ends, and no Bluesky and no backups. The models are the real ones, and so is what they cost.
"""
import hmac
import io
import json
import os
import secrets
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from agent.places import ROOT, TEST_CHAT

from . import running
from .store import MEMORY_KEY, PICTURE_BYTES, PICTURE_PIXELS, Refused, Store

YOU = "1"  # your Telegram ID in the test
BOT = {"id": 2, "is_bot": True}
LONGEST = 4096  # what Telegram takes in one message
TYPING_SECONDS = 5  # how long Telegram shows the sign for one call
PHOTO_SIDE = 1280
# The emoji a bot may put on a message; Telegram refuses any other one.
REACTIONS = frozenset(
    ["👍", "👎", "❤", "🔥", "🥰", "👏", "😁", "🤔", "🤯", "😱", "🤬", "😢", "🎉", "🤩", "🤮", "💩", "🙏", "👌", "🕊", "🤡", "🥱", "🥴", "😍", "🐳", "❤\u200d🔥", "🌚", "🌭", "💯", "🤣", "⚡", "🍌", "🏆", "💔", "🤨", "😐", "🍓", "🍾", "💋", "🖕", "😈", "😴", "😭", "🤓", "👻", "👨\u200d💻", "👀", "🎃", "🙈", "😇", "😨", "🤝", "✍", "🤗", "🫡", "🎅", "🎄", "☃", "💅", "🤪", "🗿", "🆒", "💘", "🙉", "🦄", "😘", "💊", "🙊", "😎", "👾", "🤷\u200d♂", "🤷", "🤷\u200d♀", "😡"])


class _Refusal(Exception):
    """Answered like Telegram answers what it does not accept."""


def _jpeg(data: bytes) -> tuple:
    """(picture as Telegram would pass it on, width, height): smaller, and without what a camera wrote into it."""
    from PIL import Image, ImageOps
    if not data or len(data) > PICTURE_BYTES:
        raise Refused(f"A picture of at most {PICTURE_BYTES // 1_000_000} MB is needed.")
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as opened:
            if opened.width * opened.height > PICTURE_PIXELS:
                raise Refused("This picture has too many pixels.")
            seen = ImageOps.exif_transpose(opened).convert("RGB")
    except Refused:
        raise
    except Exception:
        raise Refused("This is not a PNG, JPEG or WebP picture.") from None
    seen.thumbnail((PHOTO_SIDE, PHOTO_SIDE))
    bare = Image.new("RGB", seen.size)
    bare.paste(seen)
    out = io.BytesIO()
    bare.save(out, "JPEG", quality=88)
    return out.getvalue(), *bare.size


def _form(body: bytes, kind: str) -> tuple:
    """({field: text}, {field: file}) of an uploaded form."""
    fields, files = {}, {}
    mark = kind.partition("boundary=")[2].strip().strip('"').encode()
    for part in body.split(b"--" + mark)[1:-1] if mark else ():
        head, _, content = part.removeprefix(b"\r\n").partition(b"\r\n\r\n")
        content = content.removesuffix(b"\r\n")
        said = head.decode("utf-8", "replace")
        name = said.partition(' name="')[2].partition('"')[0]
        if "filename=" in said:
            files[name] = content
        else:
            fields[name] = content.decode("utf-8", "replace")
    return fields, files


class _Bot(BaseHTTPRequestHandler):
    """The part of Telegram's Bot API that the program uses."""
    server_version, sys_version = "TestChat", ""

    def log_message(self, *args):
        pass

    def _answer(self, status, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _asked(self, body=b""):
        where, room = urlsplit(self.path), self.server.room
        parts = where.path.strip("/").split("/")
        file = parts[0] == "file"
        given, what = (parts[1:] if file else parts) if len(parts) == 2 + file else ("", "")
        if not hmac.compare_digest(given.encode(), f"bot{room.token}".encode()):
            return self._answer(404, {"ok": False, "error_code": 404, "description": "Not Found"})
        if file:
            found = room.photo(what)
            return self._answer(200 if found else 404, found or b"", "image/jpeg")
        kind = self.headers.get("Content-Type") or ""
        fields, files = _form(body, kind) if kind.startswith("multipart/") else (json.loads(body) if body else {k: v[0] for k, v in parse_qs(where.query).items()}, {})
        do = getattr(room, "bot_" + what, None)
        if do is None:
            return self._answer(404, {"ok": False, "error_code": 404, "description": "Not Found"})
        try:
            self._answer(200, {"ok": True, "result": do(fields, files)})
        except (_Refusal, Refused) as error:
            self._answer(400, {"ok": False, "error_code": 400, "description": f"Bad Request: {error}"})

    def do_GET(self):
        self._asked()

    def do_POST(self):
        self._asked(self.rfile.read(int(self.headers.get("Content-Length") or 0)))


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # the program may stop in the middle of a question
        pass


class Room:
    """One chat between you and a character, kept only while Studio is open."""

    def __init__(self):
        self.token = "2:" + secrets.token_urlsafe(24)
        self._news = threading.Condition()
        self._messages, self._photos, self._updates = [], {}, []
        # Above any real one: a copied memory remembers which of Telegram's numbers it has seen.
        self._next_update, self._next_message = 10 ** 12, 10 ** 9
        self._typing, self._version, self._open = 0.0, 0, True
        self._http = _Server(("127.0.0.1", 0), _Bot)
        self._http.room = self
        self.address = f"http://127.0.0.1:{self._http.server_address[1]}"
        threading.Thread(target=self._http.serve_forever, name="test-chat", daemon=True).start()

    def close(self) -> None:
        """Nobody can ask any more; what was said can still be read."""
        with self._news:
            if not self._open:
                return
            self._open, self._typing = False, 0.0
            self._news.notify_all()
        self._http.shutdown()
        self._http.server_close()

    # --- You ---

    def view(self) -> dict:
        with self._news:
            return {"version": self._version, "typing": time.monotonic() < self._typing, "messages": [dict(m) for m in self._messages]}

    def photo(self, message_id) -> bytes:
        with self._news:
            return self._photos.get(str(message_id), (b"",))[0]

    @staticmethod
    def _words(text, needed=True) -> str:
        text = text.strip() if isinstance(text, str) else ""
        if needed and not text:
            raise Refused("There is nothing to send.")
        if len(text) > LONGEST:
            raise Refused(f"A message can have at most {LONGEST} characters.")
        return text

    def say(self, text, reply_to=None, photo=None) -> None:
        text, picture = self._words(text, needed=photo is None), _jpeg(photo) if photo is not None else None
        with self._news:
            self._came("message", self._add(True, text, picture, self._find(reply_to)))

    def edit(self, message_id, text) -> None:
        with self._news:
            message = self._find(message_id)
            if not message or not message["mine"]:
                raise Refused("Only your own messages can be edited.")
            message.update(text=self._words(text, needed=not message["photo"]), edited=True)
            self._came("edited_message", message)

    def _find(self, message_id):
        return next((m for m in self._messages if str(m["id"]) == str(message_id)), None)

    def _add(self, mine, text, picture=None, reply_to=None) -> dict:
        self._next_message += 1
        message = {"id": self._next_message, "mine": mine, "text": text, "photo": bool(picture), "at": int(time.time()), "read": False,
                   "edited": False, "reaction": "", "reply_to": reply_to["id"] if reply_to else None}
        if picture:
            self._photos[str(message["id"])] = picture
        self._messages.append(message)
        self._version += 1
        return message

    def _came(self, kind, message) -> None:
        self._next_update += 1
        self._updates.append((message["id"], {"update_id": self._next_update, kind: self._as_telegram(message)}))
        self._version += 1
        self._news.notify_all()

    def _as_telegram(self, message, whole=True) -> dict:
        who = {"id": int(YOU), "is_bot": False, "first_name": "You"} if message["mine"] else BOT
        said = {"message_id": message["id"], "from": who, "chat": {"id": int(YOU), "type": "private"}, "date": message["at"]}
        if message["text"]:
            said["caption" if message["photo"] else "text"] = message["text"]
        if message["photo"]:
            data, width, height = self._photos[str(message["id"])]
            said["photo"] = [{"file_id": str(message["id"]), "width": width, "height": height, "file_size": len(data)}]
        answered = whole and self._find(message["reply_to"])
        if answered:
            said["reply_to_message"] = self._as_telegram(answered, whole=False)
        return said

    # --- The character's program, by the names of Telegram's own methods ---

    def bot_getUpdates(self, asked, _):
        offset, until = int(asked.get("offset") or 0), time.monotonic() + min(50, int(asked.get("timeout") or 0))
        with self._news:
            taken = {message_id for message_id, update in self._updates if update["update_id"] < offset}
            if taken:
                self._updates = [(m, u) for m, u in self._updates if u["update_id"] >= offset]
                for message in self._messages:
                    message["read"] = message["read"] or message["id"] in taken
                self._version += 1
            while not self._updates and self._open and (left := until - time.monotonic()) > 0:
                self._news.wait(left)
            return [update for _, update in self._updates[:int(asked.get("limit") or 100)]]

    def _hers(self, text, picture=None) -> dict:
        with self._news:
            self._typing = 0.0
            return self._as_telegram(self._add(False, text, picture))

    def bot_sendMessage(self, asked, _):
        text = str(asked.get("text") or "").strip()
        if not text or len(text) > LONGEST:
            raise _Refusal("message is too long" if text else "message text is empty")
        return self._hers(text)

    def bot_sendPhoto(self, asked, files):
        return self._hers(str(asked.get("caption") or "").strip(), _jpeg(files.get("photo", b"")))

    def bot_sendChatAction(self, asked, _):
        with self._news:
            self._typing = time.monotonic() + TYPING_SECONDS
        return True

    def bot_setMessageReaction(self, asked, _):
        emoji = "".join(str(r.get("emoji") or "") for r in asked.get("reaction") or []).replace("\ufe0f", "")
        with self._news:
            message = self._find(asked.get("message_id"))
            if emoji and emoji not in REACTIONS or not message:
                raise _Refusal("REACTION_INVALID" if message else "message to react not found")
            message["reaction"] = emoji
            self._version += 1
        return True

    def bot_getFile(self, asked, _):
        if not self.photo(asked.get("file_id")):
            raise _Refusal("invalid file_id")
        return {"file_id": asked["file_id"], "file_path": asked["file_id"]}

    def bot_getMe(self, asked, _):
        return {**BOT, "username": "test_chat"}

    def bot_getChat(self, asked, _):
        return {"id": int(YOU), "type": "private"}


class TestChats:
    """The test chats of this Studio, at most one for each character."""
    __test__ = False
    NEEDED = ("persona", "character", "openrouter")

    def __init__(self, runs: running.Running, command=None):
        self.runs, self.command = runs, command or [sys.executable, "-u", str(ROOT / "agent_runner.py"), "--daemon"]
        self._rooms, self._why, self._lock = {}, {}, threading.RLock()  # _why: what stopped the last test, if it did not end by itself

    @staticmethod
    def _apart(store) -> Store:
        """The same character with the test's own data folder."""
        return Store(store.home, store.env_file, store.data / "test_chat", f"{store.name or 'The character'} (test chat)")

    def _missing(self, store) -> list:
        return [row["label"] for row in store.state()["ready"] if row["id"] in self.NEEDED and row["needed"] and not row["done"]]

    def _clear(self, apart) -> None:
        """Nothing of a test stays: its memory, its log and the address it wrote to."""
        room = self._rooms.get(apart.data)
        if room:
            room.close()
        shutil.rmtree(apart.data, ignore_errors=True)

    def while_off(self, store, do):
        """Do something to the character's folder that nobody may be using: no test, and not the character itself."""
        apart = self._apart(store)
        with self._lock:
            if self.runs.state(apart)["now"] != "off":
                raise Refused("End the test chat first.")
            if self.runs.state(store)["now"] not in ("off", "moved"):
                raise Refused("Stop the character first.")
            self._clear(apart)
            return do()

    def view(self, store) -> dict:
        """Everything the page shows; also clears up after a test that has ended."""
        apart = self._apart(store)
        with self._lock:
            state, room = self.runs.state(apart), self._rooms.get(apart.data)
            if state["now"] == "off":
                if apart.data.exists():
                    self._why[apart.data] = state["said"]  # read from the log, which goes too
                    self._clear(apart)
                state["said"] = self._why.get(apart.data, "")
        return {**state, **(room.view() if room else {"version": 0, "typing": False, "messages": []}),
                "missing": self._missing(store), "can_copy": self._can_copy(store)}

    @staticmethod
    def _can_copy(store) -> bool:
        return (store.data / "vault.enc").is_file() and bool(store.env().get(MEMORY_KEY))

    def start(self, store, memory) -> None:
        """``memory``: "fresh", with an empty one, or "copy", with what the character knows now."""
        apart = self._apart(store)
        with self._lock:
            if self.runs.state(apart)["now"] != "off":
                raise Refused("This test chat is open already.")
            missing = self._missing(store)
            if missing:
                raise Refused("Still open: " + ", ".join(missing) + ".")
            if memory not in ("fresh", "copy") or memory == "copy" and not self._can_copy(store):
                raise Refused("There is no memory yet that the test could know.")
            self._clear(apart)
            self._why.pop(apart.data, None)
            store._close(store.data)
            apart._close(apart.data)
            if memory == "copy":
                key = store.env()[MEMORY_KEY]
                (apart.data / "vault.enc").write_bytes((store.data / "vault.enc").read_bytes())
                (apart.data / ".state_base").write_text("")  # this copy has no backup, and gets none
            else:
                key = secrets.token_urlsafe(48)  # known to nobody, and gone with the test
                wrong = apart._new_life(apart.data, key)
                if wrong:
                    raise Refused(wrong)
            room = self._rooms[apart.data] = Room()
            here = ",".join(filter(None, (os.environ.get("NO_PROXY") or os.environ.get("no_proxy"), "127.0.0.1")))
            self.runs.launch(apart, self.command, {
                **running.surroundings(store), **({"PERSONA_HOME": str(store.home.parent)} if store.name else {}), "PERSONA_DIR": str(store.home),
                "PERSONA_DATA_DIR": str(apart.data), TEST_CHAT: room.address, "TELEGRAM_BOT_TOKEN": room.token, "TELEGRAM_CHAT_ID": YOU, MEMORY_KEY: key,
                "PERSONA_BACKUP_MINUTES": "", "PERSONA_GIT_CHECKPOINT": "0", "NO_PROXY": here, "no_proxy": here})

    def stop(self, store) -> None:
        self.runs.stop(self._apart(store))

    def _room(self, store) -> Room:
        apart = self._apart(store)
        if self.runs.state(apart)["now"] not in ("starting", "on"):
            raise Refused("The test chat is not running.")
        return self._rooms[apart.data]

    def say(self, store, text, reply_to=None, photo=None) -> None:
        self._room(store).say(text, reply_to, photo)

    def edit(self, store, message_id, text) -> None:
        self._room(store).edit(message_id, text)

    def photo(self, store, message_id) -> bytes:
        room = self._rooms.get(self._apart(store).data)
        found = room.photo(message_id) if room else b""
        if not found:
            raise Refused("There is no such picture.")
        return found

    def end(self) -> None:
        """Studio closes: every character has stopped by now."""
        with self._lock:
            for data, room in self._rooms.items():
                room.close()
                shutil.rmtree(data, ignore_errors=True)
