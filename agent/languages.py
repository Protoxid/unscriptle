"""The languages the persona reads and writes (``languages`` in persona.json). What is known of each is in languages.json."""
import json
import pathlib
import re

_DATA = json.loads((pathlib.Path(__file__).resolve().parent / "languages.json").read_text(encoding="utf-8"))
LANGUAGES, SCRIPTS = _DATA["languages"], _DATA["scripts"]


def _own(spoken=None) -> list:
    if spoken is None:
        from .persona import LANGUAGES_SPOKEN
        spoken = LANGUAGES_SPOKEN
    return [code for code in spoken if code in LANGUAGES] or ["en"]


def _letters(text: str, script: str) -> int:
    return len(re.findall(rf"[{SCRIPTS[script]}]" if script in SCRIPTS else r"[A-Za-zÀ-ɏ]", text or ""))


def _common(text: str, words) -> list:
    lower = text.lower()
    return [w for w in words if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", lower)]


def _latin(text: str, own: list) -> str:
    """Which of the persona's Latin-script languages a text is most likely in; "" when there is none."""
    latin = [code for code in own if LANGUAGES[code]["script"] == "latin"]
    return max(latin, key=lambda code: len(_common(text, LANGUAGES[code]["common"]))) if latin else ""


def named(spoken=None) -> str:
    """"English or Korean", for prompts."""
    names = [LANGUAGES[code]["name"] for code in _own(spoken)]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def of(text: str, spoken=None) -> str:
    """The one of the persona's languages that carries the text; the first of them when nothing tells."""
    own, text = _own(spoken), text or ""
    latin = _letters(text, "latin")
    for code in own:
        script = LANGUAGES[code]["script"]
        count = _letters(text, script) if script != "latin" else 0
        if count and count * 2 >= latin:  # one foreign word in a sentence does not make it that language
            return code
    return _latin(text, own) or own[0]


def write_in(text: str, spoken=None) -> str:
    """The instruction to answer in the language of ``text``."""
    return f"Write in {LANGUAGES[of(text, spoken)]['name']}."


def tags(text: str, spoken=None) -> list:
    """Language tags for an outgoing post, without calling a post in one language bilingual."""
    own = _own(spoken)
    plain = re.sub(r"https?://\S+|@[a-zA-Z0-9._-]+", " ", text if isinstance(text, str) else "")
    latin, found = _letters(plain, "latin"), []
    for code in own:
        script = LANGUAGES[code]["script"]
        if script != "latin" and (count := _letters(plain, script)) and (count >= 3 or not latin):
            found.append(code)
    if latin and (latin >= 15 or not found) and _latin(plain, own):
        found.append(_latin(plain, own))
    return found or own


def foreign(text: str, langs=None, spoken=None) -> str:
    """Why a post is in none of the persona's languages, or "" when it can be read."""
    own = _own(spoken)
    tagged = [{"kr": "ko"}.get(t, t) for t in (str(lang).lower().split("-")[0] for lang in langs or [] if isinstance(lang, str)) if t]
    if tagged and not any(t in own for t in tagged):
        return f"Non-target language in record langs: {langs}"
    read = {s for code in own for s in (LANGUAGES[code]["script"], *LANGUAGES[code].get("also", ()))}
    own_letters = any(_letters(text, s) for s in read if s != "latin")
    for script in SCRIPTS:
        # Chinese characters turn up in Korean and Japanese texts too, so next to the persona's own script they are fine.
        if script not in read and _letters(text, script) and not (script == "han" and own_letters):
            return f"Non-target language: {script} script detected"
    if not langs and not own_letters:
        if "latin" not in read:
            return "Non-target language: latin script" if _letters(text, "latin") >= 15 else ""
        mine = {w for code in own for w in LANGUAGES[code].get("common", ())}
        others = {w for data in LANGUAGES.values() for w in data.get("common", ())} - mine
        matches = _common(text, sorted(others))
        if len(matches) >= 2 and len(matches) > len(_common(text, mine)):
            return f"Non-target language detected (matches: {matches[:3]})"
    return ""
