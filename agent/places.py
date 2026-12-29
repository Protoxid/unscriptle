"""Where a persona lives: a folder of its own, with its ``persona/``, its ``data/`` and its ``.env``.

Studio makes the folders in ``characters/``, which is never committed (UNSCRIPTLE_FOLDER names another place). A persona that lies loose
in the program's folder, as older versions made it, keeps working there. PERSONA_HOME says which folder this process uses. Imports nothing of the
program: the folder has to be settled before anything reads from it.
"""
import os
import pathlib
import re
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
DO_NOT_RESTART = 78  # tells the service that a restart cannot fix this (EX_CONFIG)
MOVED = "lives_elsewhere"  # a file with this name in a data folder: the persona moved to another computer, so this copy never starts
ENDS_WITH_STUDIO = "UNSCRIPTLE_ENDS_WITH_STUDIO"  # set by studio/running.py: the process ends when its standard input closes
TEST_CHAT = "UNSCRIPTLE_TEST_CHAT"  # set by studio/chat.py: the address on this computer that stands in for Telegram during a test
_WINDOWS_OWN = {"con", "prn", "aux", "nul", *(f"{port}{n}" for port in ("com", "lpt") for n in range(1, 10))}
_BY_HAND = ("PERSONA_DIR", "PERSONA_DATA_DIR")


def test_chat() -> str:
    """The stand-in for Telegram while Studio tries a character out, or "". Anything that is not on this computer stops the program."""
    address = os.environ.get(TEST_CHAT, "").strip()
    if address and not re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}", address):
        raise SystemExit(f"{TEST_CHAT} can only be an address on this computer.")
    return address


def shelf() -> pathlib.Path:
    """The folder with everyone's folders."""
    return pathlib.Path(os.environ.get("UNSCRIPTLE_FOLDER", "").strip() or ROOT / "characters")


def home() -> pathlib.Path:
    """The folder of the persona this process is for."""
    return pathlib.Path(os.environ.get("PERSONA_HOME", "").strip() or ROOT)


def own() -> str:
    """The name of that folder; "" for a persona loose in the program's folder."""
    return home().name if os.environ.get("PERSONA_HOME", "").strip() else ""


def folder_name(text) -> str:
    """What was typed as the name of a folder, safe everywhere; "" when nothing of it can be used."""
    name = re.sub(r"[^\w]+", "-", unicodedata.normalize("NFC", text).lower()).strip("-_") if isinstance(text, str) else ""
    return "" if len(name) > 40 or name in _WINDOWS_OWN else name


def names() -> list:
    there = shelf()
    return sorted(p.name for p in there.iterdir() if p.name == folder_name(p.name) and (p / "persona").is_dir()) if there.is_dir() else []


def inside() -> bool:
    """Whether a persona lies loose in the program's folder."""
    return (ROOT / "persona").is_dir() or (ROOT / ".env").is_file() or (ROOT / "data" / "vault.enc").is_file()


def _stop(why: str, there: list):
    print("\n".join([why, *(f"  --persona {name}" for name in there)]))
    raise SystemExit(DO_NOT_RESTART)


def choose() -> list:
    """Settle whose folder this process uses, from ``--persona NAME``; the rest of the command line is left and returned.

    Without a name it is the one loose in the program's folder, else the only one there is. It never guesses between several."""
    left, name = [], None
    words = iter(sys.argv[1:])
    for word in words:
        if word == "--persona" or word.startswith("--persona="):
            name = word.partition("=")[2] if "=" in word else next(words, "")
        else:
            left.append(word)
    sys.argv[1:] = left
    there = names()
    if name is not None:
        if folder_name(name) not in there or re.search(r"[/\\.]", name):
            _stop(f"There is no persona called {name!r} in {shelf()}." + (" There is:" if there else " Make one with: python studio.py"), there)
        for by_hand in _BY_HAND:
            os.environ.pop(by_hand, None)
        os.environ["PERSONA_HOME"] = str(shelf() / folder_name(name))
    elif not any(os.environ.get(key, "").strip() for key in ("PERSONA_HOME", *_BY_HAND)) and not inside():
        if len(there) > 1:
            _stop("There are several personas. Say which one:", there)
        if there:
            os.environ["PERSONA_HOME"] = str(shelf() / there[0])
    return left
