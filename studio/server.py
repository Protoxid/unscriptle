"""Studio's web server: this computer only, and only for its own page.

Another website open in the same browser must not be able to read or change anything, so every request has to name this
address as its host, and everything but the page itself needs the pass that only the page carries.
"""
import base64
import binascii
import contextlib
import hmac
import json
import pathlib
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from agent import comfy_engine, diagnostics, places, version

from . import accounts, cards, chat, presets, running, updates
from .store import BUNDLE_BYTES, Refused

PAGE = pathlib.Path(__file__).resolve().parent / "page"
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/style.css": ("style.css", "text/css; charset=utf-8"), "/logo.svg": ("logo.svg", "image/svg+xml")}
POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; "
          "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Handler(BaseHTTPRequestHandler):
    server_version, sys_version = "PersonaStudio", ""

    def log_message(self, *args):  # what is typed into Studio is nobody's business, not even the console's
        pass

    def _answer(self, status, body=b"", kind="application/json", **headers):
        body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        for name, value in {"Content-Type": kind, "Content-Length": str(len(body)), "Content-Security-Policy": POLICY, "Cache-Control": "no-store",
                            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Connection": "close", **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _own_page(self) -> bool:
        here = [f"{name}:{self.server.server_address[1]}" for name in ("127.0.0.1", "localhost")]
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in here and (origin is None or origin in [f"http://{h}" for h in here])

    def _may(self) -> bool:
        return self._own_page() and self._is_pass(self.headers.get("X-Studio-Token"))

    def _is_pass(self, given) -> bool:
        return hmac.compare_digest((given or "").encode(), self.server.token.encode())

    def do_GET(self):
        where = urlsplit(self.path)
        if where.path.startswith("/api/"):
            return self._api(where, None)
        if not self._own_page():
            return self._answer(403, {"error": "Not from here."})
        if where.path not in FILES:
            return self._answer(404, {"error": "There is no such page."})
        name, kind = FILES[where.path]
        # Any program or account on this computer can ask for the page, and the page carries the pass: only the printed address opens it.
        if name == "index.html" and not self._is_pass(parse_qs(where.query).get("open", [""])[0]):
            return self._answer(403, b"Open the address shown in the Studio window: it changes each time Studio starts.", "text/plain; charset=utf-8")
        self._answer(200, self.server.page[name], kind)

    def do_POST(self):
        if not self._may():
            return self._answer(403, {"error": "This page is from before. Open the address shown in the Studio window."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= BUNDLE_BYTES:
            return self._answer(413, {"error": "This is too large."})
        body = self.rfile.read(length)
        self._api(urlsplit(self.path), body)

    def _api(self, where, body):
        if not self._may():
            return self._answer(403, {"error": "This page is from before. Open the address shown in the Studio window."})
        found = getattr(self, f"{'get' if body is None else 'post'}_{where.path.removeprefix('/api/').replace('-', '_')}", None)
        if not where.path.removeprefix("/api/").replace("-", "").isalpha() or found is None:
            return self._answer(404, {"error": "There is no such thing to do."})
        query = {k: v[0] for k, v in parse_qs(where.query).items()}
        unlocked = where.path in ("/api/update", "/api/check", "/api/telegram-people", "/api/begin", "/api/local-models", "/api/comfyui", "/api/rename", "/api/diagnostics", "/api/presets") or where.path.startswith("/api/test")
        try:
            # Slow network/subprocess endpoints do not hold the global server lock; the test chats have one of their own.
            with contextlib.nullcontext() if unlocked else self.server.lock:
                result = found(query) if body is None else found(query, body)
        except Refused as error:
            return self._answer(400, {"error": str(error)})
        except Exception as error:
            print(f"[Studio] {where.path} failed: {type(error).__name__}")
            return self._answer(500, {"error": "That did not work. The Studio window names the kind of error."})
        if isinstance(result, bytes):
            return self._answer(200, result, "image/png" if result[:4] == b"\x89PNG" else "image/jpeg" if result[:2] == b"\xff\xd8" else "application/zip")
        self._answer(200, result)

    @staticmethod
    def _object(body) -> dict:
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise Refused("The page sent something unreadable. Reload it.")
        return data

    @property
    def store(self):
        """The character the page named with this request: two open pages can show two of them."""
        return self.server.characters.open(unquote(self.headers.get("X-Studio-Character") or ""))

    def get_update(self, query):
        return updates.look()

    def get_diagnostics(self, query):
        def _int(name, default):
            try:
                return int(query.get(name, default))
            except (TypeError, ValueError):
                return default
        store = self.store
        return diagnostics.summarize(store.data, days=_int("days", 7), tick_limit=_int("limit", 20))

    def get_presets(self, query):
        validate = str(query.get("validate") or "").strip().lower() in ("1", "true", "yes")
        base_url = ""
        if validate:
            with contextlib.suppress(Exception):
                base_url = str(self.store.env().get("OPENROUTER_BASE_URL") or "").strip()
        return presets.load(validate=validate, openrouter_base_url=base_url)

    def get_characters(self, query):
        return {"characters": self.server.characters.list(), "start": self.server.characters.start(), "folder": str(places.shelf())}

    def post_new(self, query, body):
        return {"id": self.server.characters.create(self._object(body).get("name"))}

    def post_rename(self, query, body):
        store, name = self.store, self._object(body).get("name")
        return {"id": self.server.chats.while_off(store, lambda: self.server.characters.rename(store.name, name))}

    def _saved(self, errors=None):
        return {"errors": errors or {}, "state": self.store.state()}

    def get_state(self, query):
        return self.store.state()

    def get_picture(self, query):
        return self.store.picture(query.get("kind"), query.get("name"))

    def get_export(self, query):
        return self.store.export()

    def post_persona(self, query, body):
        data = self._object(body)
        self.server.characters.keep_apart(self.store, handle=str(data.get("handle") or ""))
        return self._saved(self.store.save_persona(data))

    def post_prompts(self, query, body):
        return self._saved(self.store.save_prompts(self._object(body)))

    def post_keys(self, query, body):
        typed = self.store.typed_keys(self._object(body))
        self.server.characters.keep_apart(self.store, bot=typed.get("TELEGRAM_BOT_TOKEN", ""), handle=self.store.handle() if typed.get("BSKY_APP_PASSWORD") else "")
        return self._saved(self.store.save_keys(typed))

    def post_remove_key(self, query, body):
        return self._saved(self.store.remove_key(self._object(body).get("name")))

    def post_settings(self, query, body):
        return self._saved(self.store.save_settings(self._object(body)))

    def post_picture(self, query, body):
        self.store.save_picture(query.get("kind"), query.get("name"), body)
        return self._saved()

    def post_delete_picture(self, query, body):
        self.store.delete_picture(query.get("kind"), query.get("name"))
        return self._saved()

    def post_import(self, query, body):
        return self._saved(self.store.bring_in(body))

    def post_card(self, query, body):
        return cards.read(body)

    def post_begin(self, query, body):
        return {"says": self.store.begin_life(), "state": self.store.state()}

    def get_running(self, query):
        return {**self.server.running.state(self.store), "window": running.WINDOWS}

    def post_start(self, query, body):
        self.server.running.start(self.store)
        return self.get_running(query)

    def post_stop(self, query, body):
        self.server.running.stop(self.store)
        return self.get_running(query)

    def get_test(self, query):
        return self.server.chats.view(self.store)

    def get_test_photo(self, query):
        return self.server.chats.photo(self.store, query.get("id"))

    def post_test_start(self, query, body):
        self.server.chats.start(self.store, self._object(body).get("memory"))
        return self.get_test(query)

    def post_test_stop(self, query, body):
        self.server.chats.stop(self.store)
        return self.get_test(query)

    def post_test_say(self, query, body):
        said = self._object(body)
        try:
            photo = base64.b64decode(said["photo"], validate=True) if said.get("photo") else None
        except (binascii.Error, TypeError, ValueError):
            raise Refused("This is not a picture.") from None
        self.server.chats.say(self.store, said.get("text"), said.get("reply_to"), photo)
        return self.get_test(query)

    def post_test_edit(self, query, body):
        said = self._object(body)
        self.server.chats.edit(self.store, said.get("id"), said.get("text"))
        return self.get_test(query)

    def post_show_key(self, query, body):
        running.show_memory_key(self.store)
        return {}

    def post_check(self, query, body):
        return accounts.check(self.store, self._object(body))

    def post_local_models(self, query, body):
        return {"found": accounts.find_local(self._object(body).get("url"))}

    def post_comfyui(self, query, body):
        typed = self._object(body)
        said = [typed[k].strip() if isinstance(typed.get(k), str) else "" for k in ("url", "workflow", "lora")]
        return {"rows": comfy_engine.check(said[0].rstrip("/"), *said[1:], home=self.store.home.parent)}

    def post_telegram_people(self, query, body):
        return {"people": accounts.telegram_people(self.store)}


class Alone(ThreadingHTTPServer):
    """The only one at its address. Windows would let a second Studio listen there too, and the first would refuse the link of the second."""
    allow_reuse_address, allow_reuse_port = not running.WINDOWS, False  # elsewhere reuse only means: open again right after closing

    def server_bind(self):
        if running.WINDOWS:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make(characters, port: int) -> ThreadingHTTPServer:
    """OSError when something listens at this port already."""
    http = Alone(("127.0.0.1", port), Handler)
    http.characters, http.token, http.lock = characters, secrets.token_urlsafe(32), threading.Lock()
    http.running = running.Running()
    http.chats = chat.TestChats(http.running)
    # Read once: after an update, a page from the disk would no longer fit the program that is still running.
    http.page = {name: (PAGE / name).read_bytes() for name, _ in FILES.values()}
    http.page["index.html"] = http.page["index.html"].replace(b"{{TOKEN}}", http.token.encode()).replace(b"{{VERSION}}", version.current().encode())
    return http
