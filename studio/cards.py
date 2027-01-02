"""Read character cards, as SillyTavern and similar programs share them: a PNG with the words inside, a JSON file or a CHARX.

Nothing is saved here: Studio puts what it finds into its own form, and the owner decides. Who the character is comes over. Greetings,
example lines and instructions for the model do not: they are scripts, and a persona here speaks for itself. The scenario and the notes
about the world are only offered, because a persona chooses its own life. A card about a minor is refused.

The formats: github.com/malfoyslastname/character-card-spec-v2 and github.com/kwaroran/character-card-spec-v3.
"""
import base64
import io
import json
import random
import re
import struct
import zipfile

from agent.persona import ADULT

from .store import Refused

LARGEST = 5_000_000  # the words of a card, not its pictures
HUMAN = "your human"  # what the persona's own instructions call the operator
_NOT_A_CARD = "This is not a character card. Studio reads PNG, JSON and CHARX cards."
_YOUNG = {"thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17}
_YOUNG_WORDS = re.compile(r"(?i)\b(?:loli|shota|lolicon|shotacon)\b")
_YEARS = r"\s*-?\s*(?:years?[\s-]*olds?\b|y/?o\b|yrs?\b)"


def _in_picture(data: bytes) -> str:
    """The words in a PNG. ``ccv3`` is the newer form and wins over ``chara``."""
    found, at = {}, 8
    while at + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind == b"tEXt":
            name, _, words = data[at + 8:at + 8 + size].partition(b"\0")
            found.setdefault(name.lower(), words)
        at += size + 12
    words = found.get(b"ccv3") or found.get(b"chara")
    if not words:
        raise Refused("This picture has no character in it. Cards lose it when a website or chat app makes the picture smaller: get the original file.")
    return base64.b64decode(words, validate=False).decode("utf-8")


def _words_of(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return _in_picture(data)
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as box, box.open("card.json") as inside:
            data = inside.read(LARGEST + 1)
    if len(data) > LARGEST:
        raise Refused("This card is too large.")
    return data.decode("utf-8-sig")


def _text(value) -> str:
    return value.replace("\r\n", "\n").strip() if isinstance(value, str) else ""


def _plain(text: str, name: str) -> str:
    """The text without the signs that such programs replace while chatting."""
    text = re.sub(r"(?i)\{\{\s*(?:char|bot)\s*\}\}|<(?:char|bot)>", lambda _: name, text)
    text = re.sub(r"(?i)\{\{\s*user\s*\}\}|<user>", HUMAN, text)

    def worked_out(sign):
        what, _, rest = sign[1].partition(":")
        what, rest = what.strip().lower(), rest.lstrip(":")
        if what in ("random", "pick"):
            return random.choice(rest.split("::") if "::" in rest else re.split(r"(?<!\\),", rest)).replace("\\,", ",").strip()
        if what == "roll" and (most := re.fullmatch(r"\s*d?(\d{1,6})\s*", rest, re.I)):
            return str(random.randint(1, max(1, int(most[1]))))
        return rest[::-1].strip() if what == "reverse" else ""
    text = re.sub(r"\{\{([^{}]*)\}\}", worked_out, text)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[⟦⟧]", "", text)).strip()  # these two mark values in the program's own prompts


def _ages(text: str, *names) -> list:
    """How old the text says the character is, or looks."""
    text = re.sub(r"(?i)\b(?:" + "|".join(_YOUNG) + r")\b", lambda m: str(_YOUNG[m[0].lower()]), text)
    who = "|".join(["she", "he", "they", "you", *(re.escape(n) for n in names if n)])
    ends = rf"(?:{_YEARS}|\s*(?:[.,;!)\n]|$))"
    ways = (r"\bage\b[\"']?\s*[:=(]\s*[\"'\[(]*\s*(\d{1,5})",
            rf"\b(?:{who})(?:\s+(?:is|are)|['’](?:s|re))\s+(?:(?:an?|only|just|now|about|around|currently)\s+)*(\d{{1,5}})(?!\d){ends}",
            rf"(?:^|[.,;:!\n\[(])\s*(?:an?\s+)?(\d{{1,5}}){_YEARS}",
            rf"\b(?:looks?|appears?|seems?)\s+(?:(?:to|be|like|about|around|an?|only|as|if)\s+)*(\d{{1,2}})(?!\d){ends}")
    return [int(found[1]) for way in ways for found in re.finditer(way, text, re.I)]


def _ages_by_name(text: str, *names) -> list:
    """The same in parts that may be about others: only an age said right after the character's own name counts."""
    who = "|".join(re.escape(n) for n in names if n)
    text = re.sub(r"(?i)\b(?:" + "|".join(_YOUNG) + r")\b", lambda m: str(_YOUNG[m[0].lower()]), text)
    return [int(n) for n in re.findall(rf"(?i)\b(?:{who})(?:\s+is|['’]s|,)\s+(?:(?:an?|only|just|now|about)\s+)*(\d{{1,5}})(?!\d)(?:{_YEARS}|\s*(?:[.,;!)\n]|$))", text)] if who else []


def _pronouns(text: str) -> str:
    """The ones the text clearly uses, else "": the owner chooses in any case."""
    she, he = (len(re.findall(words, text, re.I)) for words in (r"\b(?:she|her|hers|herself)\b", r"\b(?:he|him|his|himself)\b"))
    return "she/her" if she > 2 * he else "he/him" if he > 2 * she else ""


def _notes(book, name: str) -> list:
    entries = book.get("entries") if isinstance(book, dict) else None
    found = []
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict) or entry.get("enabled") is False:
            continue
        said = _plain(re.sub(r"(?m)^@@.*\n?", "", _text(entry.get("content"))), name)
        keys = [k for k in entry.get("keys") or [] if isinstance(k, str)] if isinstance(entry.get("keys"), list) else []
        if said:
            found.append({"title": (_text(entry.get("name")) or _text(entry.get("comment")) or ", ".join(keys[:3]) or "Note")[:80], "text": said})
    return found


def read(data: bytes) -> dict:
    """{name, given_name, personality, age, pronouns, more: [{title, text}]}. ``more`` is in the card too, but not taken over."""
    try:
        card = json.loads(_words_of(data))
    except Refused:
        raise
    except Exception:  # whatever a broken file does, it is no card
        raise Refused(_NOT_A_CARD) from None
    inside = card.get("data") if isinstance(card, dict) and isinstance(card.get("data"), dict) else card
    if not isinstance(inside, dict):
        raise Refused(_NOT_A_CARD)
    one_line = lambda value: " ".join(re.sub(r"[⟦⟧]", "", _text(value)).split())[:80].strip()
    name, nickname = one_line(inside.get("name")), one_line(inside.get("nickname"))
    called = nickname or name
    texts = [_plain(_text(inside.get(field)), called) for field in ("description", "personality", "scenario")]
    if not any(texts[:2]):
        raise Refused("This card says nothing about who the character is.")
    tags = " ".join(t for t in inside.get("tags") if isinstance(t, str)) if isinstance(inside.get("tags"), list) else ""
    everything = "\n".join(texts)
    names = (name, nickname, name.split(" ")[0])
    ages, notes = _ages(everything, *names), _notes(inside.get("character_book"), called)
    beside = [_plain(_text(inside.get(field)), called) for field in ("first_mes", "mes_example", "creator_notes", "system_prompt")] + [note["text"] for note in notes]
    if any(age < ADULT for age in ages + _ages_by_name("\n".join(beside), *names)) or _YOUNG_WORDS.search(everything + " " + tags):
        raise Refused(f"This card describes someone under {ADULT}. Every character here is an adult, so it cannot be imported.")
    who, traits, scenario = texts
    return {"name": name, "given_name": nickname, "personality": "\n\n".join(t for t in (who, "" if traits in who else traits) if t),
            "age": ages[0] if ages else None, "pronouns": _pronouns(who + "\n" + traits),
            "more": ([{"title": "Scenario", "text": scenario}] if scenario else []) + notes}
