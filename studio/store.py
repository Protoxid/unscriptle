"""What Studio reads and writes: the persona folder, ``.env`` and the first, empty memory. Nothing here goes online."""
import io
import json
import os
import pathlib
import re
import secrets
import subprocess
import sys
import zipfile
from importlib import resources

from agent import local_llm, places, sealed
from agent.languages import LANGUAGES
from agent.persona import DEFAULTS, HOME, OPERATOR, PRONOUNS, complete, problems
from agent.private_prompts import KEYS as PROMPTS

ROOT = pathlib.Path(__file__).resolve().parents[1]
SETTINGS = json.loads((pathlib.Path(__file__).resolve().parent / "settings.json").read_text(encoding="utf-8"))
KEYS = ("BSKY_APP_PASSWORD", "OPENROUTER_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "KIE_API_KEY", "FANVUE_CLIENT_ID", "FANVUE_CLIENT_SECRET", "FANVUE_REFRESH_TOKEN")
MEMORY_KEY = "DATA_ENCRYPTION_KEY"
PORTRAITS = ("front", "body", "smile", "open_smile", "tilted_smile", "half_smile", "away", "left", "right")
NEEDED_PORTRAITS = ("front", "body")
PICTURE_BYTES, PICTURE_PIXELS, PICTURE_SIDE = 20_000_000, 50_000_000, 2048
BUNDLE_BYTES = 80_000_000
TEXT_LENGTH = 20_000
ROOM_PICTURES = 9  # the program reads <room>_01.png to <room>_09.png
_ROOM_FILE = re.compile(r"([a-z0-9]+(?:_[a-z0-9]+)*)_0[1-9]\.png")


class Refused(ValueError):
    """The request cannot be done; the text says why and may be shown."""


def _write(path: pathlib.Path, data: bytes, alone=False) -> None:
    """Replace a file in one step. ``alone``: its folder is open to others, so the file itself is closed to them before anything is in it."""
    import time
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".new")
    new.unlink(missing_ok=True)
    try:
        with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600), "wb") as out:
            if alone:
                sealed.only_me(new)
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        for attempt in range(5):
            try:
                os.replace(new, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 4:
                    raise
                time.sleep(.01 * (attempt + 1))
    finally:
        if new.exists():
            new.unlink(missing_ok=True)


def _json(data) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _known(data) -> dict:
    """Only the fields of a persona file, each of the right kind; the values are judged by ``problems``."""
    if not isinstance(data, dict):
        raise Refused("That is not a persona.")
    operator = data.get("operator") if isinstance(data.get("operator"), dict) else {}
    text = lambda value: value.strip() if isinstance(value, str) else ""
    spoken = data.get("languages") if isinstance(data.get("languages"), list) else []
    return {**{k: text(data.get(k)) for k in DEFAULTS if k != "languages"}, "languages": [text(c) for c in spoken],
            "operator": {k: text(operator.get(k)) for k in OPERATOR}}


def _clean_picture(data: bytes) -> bytes:
    """The pixels alone as a PNG: no camera data, place or comment stays in it."""
    from PIL import Image, ImageOps
    if not data or len(data) > PICTURE_BYTES:
        raise Refused(f"A picture of at most {PICTURE_BYTES // 1_000_000} MB is needed.")
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as opened:
            if opened.width * opened.height > PICTURE_PIXELS:
                raise Refused("This picture has too many pixels.")
            upright = ImageOps.exif_transpose(opened).convert("RGB")
    except Refused:
        raise
    except Exception:
        raise Refused("This is not a PNG, JPEG or WebP picture.") from None
    upright.thumbnail((PICTURE_SIDE, PICTURE_SIDE))
    bare = Image.new("RGB", upright.size)
    bare.paste(upright)
    out = io.BytesIO()
    bare.save(out, "PNG", optimize=True)
    return out.getvalue()


def _defaults() -> dict:
    """{setting: its value when nothing is set}, taken from the program itself."""
    from agent.config import AgentConfig
    kept = {s["name"]: os.environ.pop(s["name"]) for s in SETTINGS if s["name"] in os.environ}
    try:
        plain = AgentConfig()
        return {s["name"]: getattr(plain, s["field"]) for s in SETTINGS}
    finally:
        os.environ.update(kept)


class Store:
    def __init__(self, home: pathlib.Path, env_file: pathlib.Path, data: pathlib.Path, name: str = ""):
        self.home, self.env_file, self.data = home, env_file, data
        self.name = name  # as in --persona NAME; "" inside the program's folder
        self.pictures = home / "pictures"
        self.defaults = _defaults()
        self._closed = set()

    @classmethod
    def here(cls):
        """The persona this process was started for."""
        return cls(HOME, places.home() / ".env", pathlib.Path(os.environ.get("PERSONA_DATA_DIR") or places.home() / "data"), places.own())

    @classmethod
    def at(cls, folder: pathlib.Path):
        """One with a folder of its own."""
        return cls(folder / "persona", folder / ".env", folder / "data", folder.name)

    # --- How it lies on the disk: the keys encrypted, the persona readable, all of it closed to every other account ---

    def _close(self, folder: pathlib.Path) -> None:
        if folder not in self._closed:
            folder.mkdir(parents=True, exist_ok=True)
            sealed.only_me(folder)
            self._closed.add(folder)

    def _keep(self, path: pathlib.Path, data: bytes) -> None:
        """A file of the persona, readable so that it can be edited by hand too."""
        self._close(self.home)
        _write(path, data)

    def lock(self) -> None:
        """Seal keys that still lie there readable, such as those from another computer, and close the folders."""
        if self.env_file.exists():
            self._save_env({})
        for folder in (self.home, self.data):
            if folder.exists():
                self._close(folder)

    def unlock(self) -> int:
        """Make the files of a persona sealed by an older version readable; returns how many. Keys and memory stay as they are."""
        closed = [path for path in self._files().values() if sealed.is_sealed(path.read_bytes())]
        try:
            opened = [(path, sealed.read(path)) for path in closed]  # all of them, before the first is replaced
        except sealed.SealError as error:
            raise Refused(f"Nothing changed: {error}.") from None
        for path, data in opened:
            self._keep(path, data)
        return len(opened)

    def unlocked_copy(self, folder: pathlib.Path) -> None:
        """The persona and its keys in readable form, to take to another computer."""
        if folder.exists():
            raise Refused(f"{folder.name} exists already.")
        self.state()  # refuses when something cannot be opened here
        self._close(folder)
        for name, path in self._files().items():
            _write(folder / "persona" / name, sealed.read(path))
        rows = self.env()
        _write(folder / ".env", "".join(f"{name}={value}\n" for name, value in rows.items()).encode("utf-8"))

    # --- What there is ---

    def _read(self, name) -> dict:
        try:
            data = json.loads(sealed.read(self.home / name))
        except sealed.SealError as error:  # never taken for a new, empty persona
            raise Refused(f"{error}. How to move a persona: deploy/README_VPS.md, step 3.") from None
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def env(self) -> dict:
        """The settings in ``.env``, for use here only. Never send them to the page."""
        rows = {}
        for line in self.env_file.read_text(encoding="utf-8").splitlines() if self.env_file.exists() else ():
            if "=" in line and not line.lstrip().startswith("#"):
                name, value = line.split("=", 1)
                try:
                    rows[name.strip()] = sealed.unseal_value(value.strip().strip("'\""))
                except sealed.SealError as error:
                    raise Refused(f"{name.strip()} in .env {error}. Take that line out of the file, then enter the key again.") from None
        return rows

    def called(self) -> str:
        return _known(self._read("persona.json"))["full_name"]

    def handle(self) -> str:
        return _known(self._read("persona.json"))["handle"]

    def rooms(self) -> dict:
        folder = self.pictures / "rooms"
        found = {}
        for room in sorted(folder.iterdir()) if folder.is_dir() else ():
            files = sorted(p.name for p in room.glob("*.png") if self._room_of(p.name) == room.name)
            if files:
                found[room.name] = files
        return found

    @staticmethod
    def _room_of(filename) -> str:
        found = _ROOM_FILE.fullmatch(filename)
        return found.group(1) if found else ""

    def state(self) -> dict:
        """Everything the page shows. Of a key it only says whether there is one."""
        saved, env = self._read("persona.json"), self.env()
        persona = complete(_known(saved))
        portraits = {slot: (self.pictures / "portraits" / f"{slot}.png").is_file() for slot in PORTRAITS}
        everywhere = local_llm.bare(env.get("LOCAL_LLM_MODEL", ""))
        return {
            "name": self.name, "folder": str(self.home.parent),
            "persona": persona, "exists": bool(saved), "problems": problems(_known(saved)) if saved else {},
            "prompts": {k: v for k, v in self._read("prompts.json").items() if k in PROMPTS and isinstance(v, str)},
            "keys": {name: bool(env.get(name)) for name in (*KEYS, MEMORY_KEY)},
            "settings": [{**s, **({"placeholder": local_llm.LOCAL + everywhere} if everywhere and s["name"] in local_llm.ROLES else {}), "value": env.get(s["name"], ""), "default": self.defaults[s["name"]],
                          "kind": type(self.defaults[s["name"]]).__name__} for s in SETTINGS],
            "pictures": {"portraits": portraits, "needed": list(NEEDED_PORTRAITS), "rooms": self.rooms()},
            "ready": self.ready(saved, env, portraits),
            "options": {"pronouns": list(PRONOUNS), "languages": {code: row["name"] for code, row in LANGUAGES.items()}, "timezones": self.timezones()},
        }

    @staticmethod
    def timezones() -> list:
        """[time zone, "Country: City"] for each one in use, by country: the city someone lives in often names none."""
        def rows(name):
            table = (resources.files("tzdata") / "zoneinfo" / name).read_text(encoding="utf-8")
            return [line.split("\t") for line in table.splitlines() if line and not line.startswith("#")]
        countries = {code: country for code, country in rows("iso3166.tab")}
        zones = [[zone, f"{countries[code]}: {zone.rsplit('/', 1)[-1].replace('_', ' ')}"] for code, _, zone, *_ in rows("zone.tab")]
        return [["UTC", "UTC"], *sorted(zones, key=lambda row: row[1])]

    def ready(self, saved, env, portraits) -> list:
        prompts = self._read("prompts.json")
        bluesky = (bool(_known(saved)["handle"]), bool(env.get("BSKY_APP_PASSWORD")))  # optional, but not half of one
        comfy_primary_ready = (
            str(env.get("COMFYUI_PRIMARY") or "").strip().lower() == "true"
            and bool(env.get("COMFYUI_URL") and env.get("COMFYUI_WORKFLOW"))
        )
        rows = (
            ("persona", True, bool(saved) and not problems(_known(saved)), "Identity"),
            ("character", True, bool(prompts.get("personality") or prompts.get("public_personality")), "Character"),
            ("looks", False, all(portraits[slot] for slot in NEEDED_PORTRAITS) and (bool(env.get("KIE_API_KEY")) or comfy_primary_ready), "Appearance: pictures and an image backend"),
            ("telegram", True, bool(env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID")), "Private chat on Telegram"),
            ("bluesky", any(bluesky), all(bluesky), "Bluesky account: handle and app password"),
            ("openrouter", local_llm.needs_openrouter(env), bool(env.get("OPENROUTER_API_KEY")), "OpenRouter key"),
            ("memory", True, (self.data / "vault.enc").exists() and bool(env.get(MEMORY_KEY)), "Empty, encrypted memory"),
        )
        return [{"id": i, "needed": n, "done": d, "label": label} for i, n, d, label in rows]

    # --- Who they are ---

    def save_persona(self, data) -> dict:
        """Write persona.json; returns {field: what is wrong} and writes nothing when something is."""
        known = _known(data)
        wrong = problems(known)
        if not wrong:
            self._keep(self.home / "persona.json", _json(known))
        return wrong

    @staticmethod
    def _texts(data) -> dict:
        if not isinstance(data, dict):
            raise Refused("That is not a set of texts.")
        texts = {k: v.strip() for k, v in data.items() if k in PROMPTS and isinstance(v, str) and v.strip()}
        if any(len(v) > TEXT_LENGTH for v in texts.values()):
            raise Refused(f"A text can have at most {TEXT_LENGTH:,} characters.")
        return texts

    def save_prompts(self, data) -> None:
        self._keep(self.home / "prompts.json", _json(self._texts(data)))

    # --- Keys and settings ---

    def _save_env(self, changes: dict) -> None:
        """Set names in ``.env``, or drop them (None). Keys are sealed; everything else in the file stays as it is."""
        private = (*KEYS, MEMORY_KEY)
        said = self.env()
        changes = {**{name: said[name] for name in private if said.get(name)}, **changes}
        changes = {name: sealed.seal_value(value) if value and name in private else value for name, value in changes.items()}
        lines, left = [], dict(changes)
        for line in self.env_file.read_text(encoding="utf-8").splitlines() if self.env_file.exists() else ():
            name = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
            if name in changes:
                value = left.pop(name, None)
                if value is not None:
                    lines.append(f"{name}={value}")
            else:
                lines.append(line)
        lines += [f"{name}={value}" for name, value in left.items() if value is not None]
        _write(self.env_file, ("\n".join(lines) + "\n").encode("utf-8"), alone=True)

    @staticmethod
    def _one_line(value) -> str:
        if not isinstance(value, str) or len(value) > 500 or re.search(r"[\x00-\x1f\x7f\u2028\u2029]", value.strip()):
            raise Refused("A value has to be one line of at most 500 characters.")
        return value.strip()

    def typed_keys(self, data) -> dict:
        """The keys that were typed in, checked for their form. An empty field is not one."""
        if not isinstance(data, dict) or any(name not in (*KEYS, MEMORY_KEY) for name in data):
            raise Refused("Unknown key.")
        changes = {name: self._one_line(value) for name, value in data.items() if name != MEMORY_KEY}
        changes = {name: value for name, value in changes.items() if value}
        if not re.fullmatch(r"\d*", changes.get("TELEGRAM_CHAT_ID", ""), re.ASCII):
            raise Refused("Your Telegram ID has only digits. It is not your phone number or @name: press Find my ID.")
        return changes

    def save_keys(self, data) -> None:
        """Store the keys that were typed in; an empty field keeps what is there. Makes the memory key the first time."""
        changes = self.typed_keys(data)
        if not self.env().get(MEMORY_KEY) and not (self.data / "vault.enc").exists():  # a memory without its key: a new one could not open it
            changes[MEMORY_KEY] = secrets.token_urlsafe(48)
        if changes:
            self._save_env(changes)

    def remove_key(self, name) -> None:
        if name not in KEYS:
            raise Refused("This key cannot be removed here.")
        self._save_env({name: None})

    def save_settings(self, data) -> dict:
        """Returns {setting: what is wrong} and writes nothing when something is. Empty means the default."""
        import math
        if not isinstance(data, dict):
            raise Refused("Those are not settings.")
        kinds, wrong, changes = {name: type(value) for name, value in self.defaults.items()}, {}, {}
        for name, value in data.items():
            if name not in kinds:
                wrong[name] = "Unknown setting."
                continue
            value = self._one_line(value)
            if value and kinds[name] is bool and value not in ("true", "false"):
                wrong[name] = "true or false."
            elif value and kinds[name] in (int, float) and not re.fullmatch(r"\d{1,7}(\.\d{1,4})?" if kinds[name] is float else r"\d{1,7}", value):
                wrong[name] = "A number, 0 or more."
            elif value and name == "CHAT_EFFORT" and value not in ("none", "minimal", "low", "medium", "high"):
                wrong[name] = "One of: none, minimal, low, medium, high."
            elif value and name == "COMFYUI_URL" and not value.startswith(("http://", "https://")):
                wrong[name] = "Must start with http:// or https://."
            elif value and name == "FANVUE_AUDIENCE" and value not in ("subscribers", "followers-and-subscribers", "followers-only"):
                wrong[name] = "One of: subscribers, followers-and-subscribers, followers-only."
            elif value and name == "COMFYUI_LORA_STRENGTH":
                try:
                    parsed = float(value)
                    if not math.isfinite(parsed) or not (0.0 <= parsed <= 3.0):
                        wrong[name] = "A number between 0 and 3."
                except ValueError:
                    wrong[name] = "A number between 0 and 3."
            elif value and name == "LOCAL_LLM_URL":
                value = local_llm.address(value)
                if not value:
                    wrong[name] = "An address on this computer or in your own network, such as http://127.0.0.1:1234."
            changes[name] = value or None
        after = {**self.env(), **{name: value or "" for name, value in changes.items()}}
        if "LOCAL_LLM_URL" not in wrong and local_llm.used(after) and not local_llm.address(after.get("LOCAL_LLM_URL")):
            wrong["LOCAL_LLM_URL"] = "A local model is chosen, so its address is needed."
        if not wrong:
            self._save_env(changes)
        return wrong

    # --- Pictures ---

    def _place(self, kind, name) -> pathlib.Path:
        """Where a saved picture lies; only names the program itself uses are accepted."""
        if kind == "portrait" and name in PORTRAITS:
            return self.pictures / "portraits" / f"{name}.png"
        if kind == "room" and isinstance(name, str) and self._room_of(name):
            return self.pictures / "rooms" / self._room_of(name) / name
        raise Refused("There is no such picture.")

    def save_picture(self, kind, name, data: bytes) -> str:
        """Save an upload as ``front`` (a portrait) or for a room called ``name``; returns its name."""
        if kind == "room":
            room = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") if isinstance(name, str) and not re.search(r"[/\\.]", name) else ""
            if not room or len(room) > 40:
                raise Refused("A room needs a short name in plain letters.")
            taken = self.rooms().get(room, [])
            free = [f"{room}_0{n}.png" for n in range(1, ROOM_PICTURES + 1) if f"{room}_0{n}.png" not in taken]
            if not free:
                raise Refused(f"A room can have {ROOM_PICTURES} pictures.")
            name = free[0]
        path = self._place(kind, name)
        self._keep(path, _clean_picture(data))
        return name

    def picture(self, kind, name) -> bytes:
        try:
            return sealed.read(self._place(kind, name))
        except OSError:
            raise Refused("There is no such picture.") from None

    def delete_picture(self, kind, name) -> None:
        path = self._place(kind, name)
        path.unlink(missing_ok=True)
        path.with_suffix(path.suffix + ".url").unlink(missing_ok=True)
        if kind == "room" and path.parent.is_dir() and not any(path.parent.iterdir()):
            path.parent.rmdir()

    # --- Passing a persona on ---

    def _files(self) -> dict:
        """{name in the bundle: path} of what belongs to the persona: never a key, never a memory."""
        found = {name: self.home / name for name in ("persona.json", "prompts.json")}
        found.update({f"pictures/portraits/{slot}.png": self._place("portrait", slot) for slot in PORTRAITS})
        found.update({f"pictures/rooms/{room}/{name}": self._place("room", name) for room, names in self.rooms().items() for name in names})
        return {name: path for name, path in found.items() if path.is_file()}

    def export(self) -> bytes:
        if not (self.home / "persona.json").is_file():
            raise Refused("There is no persona to export yet.")
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, path in self._files().items():
                bundle.writestr(name, sealed.read(path))
        return out.getvalue()

    def bring_in(self, data: bytes) -> None:
        """Take over an exported persona. Everything is checked before the first file is written."""
        if (self.home / "persona.json").exists():
            raise Refused("There is a persona already. Export it, then move its folder away first.")
        pictures = {}
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                rows = bundle.infolist()
                if sum(row.file_size for row in rows) > BUNDLE_BYTES or len(rows) > 500:
                    raise Refused("This file is too large.")
                files = {row.filename: bundle.read(row) for row in rows}
        except Refused:
            raise
        except Exception:
            raise Refused("This is not a persona file.") from None
        try:
            persona = _known(json.loads(files.pop("persona.json")))
            prompts = self._texts(json.loads(files.pop("prompts.json", b"{}")))
        except (KeyError, ValueError) as error:
            raise error if isinstance(error, Refused) else Refused("This is not a persona file.") from None
        for name, content in files.items():
            parts = name.split("/")
            if parts[:2] == ["pictures", "portraits"] and len(parts) == 3 and parts[2].endswith(".png"):
                path = self._place("portrait", parts[2][:-4])
            elif parts[:2] == ["pictures", "rooms"] and len(parts) == 4 and self._room_of(parts[3]) == parts[2]:
                path = self._place("room", parts[3])
            else:
                raise Refused("This file holds something that does not belong to a persona.")
            pictures[path] = _clean_picture(content)
        wrong = problems(persona)
        if wrong:
            raise Refused("The persona in this file cannot be used: " + "; ".join(f"{k}: {v}" for k, v in wrong.items()))
        for path, content in pictures.items():
            self._keep(path, content)
        self.save_prompts(prompts)
        self._keep(self.home / "persona.json", _json(persona))

    # --- The first, empty memory ---

    def begin_life(self) -> str:
        """Make the empty encrypted memory with the program's own command; "" when done, else what it said."""
        saved = self._read("persona.json")
        if not saved or problems(_known(saved)):
            raise Refused("Fill in who the persona is first.")
        self.save_keys({})
        key = self.env().get(MEMORY_KEY)
        if not key:
            raise Refused(f"There is a memory already, but its key ({MEMORY_KEY}) is missing from .env. Only that key opens it.")
        self._close(self.data)
        return self._new_life(self.data, key)

    def _new_life(self, data: pathlib.Path, key: str) -> str:
        env = {**os.environ, "PERSONA_DIR": str(self.home), "PERSONA_DATA_DIR": str(data), MEMORY_KEY: key, "PERSONA_MODE": "offline",
               "PERSONA_GIT_CHECKPOINT": "0", "PYTHONUTF8": "1"}
        done = subprocess.run([sys.executable, str(ROOT / "scripts" / "maintain.py"), "new-life"], cwd=ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", timeout=60)
        if done.returncode == 0:
            return ""
        return (done.stdout.strip().splitlines() or ["The memory could not be made."])[-1]
