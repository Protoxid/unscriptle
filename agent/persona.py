"""Who the persona is on paper: one folder with a ``persona.json``, its prompts and its pictures. The rest is lived (life.py).

``persona/`` lies in the persona's own folder (places.py) and is never committed; ``persona.example/`` stands in until it exists, and
nothing goes live with it. Studio (``python studio.py``) writes the folder; PERSONA_DIR points somewhere else, as the tests do.
"""
import datetime as dt
import json
import os
import pathlib
import re

from . import places, sealed

_ROOT = pathlib.Path(__file__).resolve().parent.parent
HOME = pathlib.Path(os.environ.get("PERSONA_DIR", "").strip() or places.home() / "persona")
EXISTS = (HOME / "persona.json").is_file()

PRONOUNS = {
    "she/her": {"she": "she", "her": "her", "his": "her", "hers": "hers", "herself": "herself", "woman": "woman"},
    "he/him": {"she": "he", "her": "him", "his": "his", "hers": "his", "herself": "himself", "woman": "man"},
    "they/them": None,  # said with a name instead: "Alex is", never "they is"
}
DEFAULTS = {"full_name": "", "given_name": "", "native_name": "", "pronouns": "they/them", "handle": "", "birthday": "",
            "languages": ["en"], "home_timezone": "UTC"}
OPERATOR = {"pronouns": "they/them", "language": "English", "timezone": ""}
ADULT = 18


def complete(data: dict) -> dict:
    """``data`` with every missing field at its neutral value."""
    kept = {k: v for k, v in data.items() if v not in (None, "", [])}
    full = {**DEFAULTS, **kept, "operator": {**OPERATOR, **{k: v for k, v in (data.get("operator") or {}).items() if v}}}
    full["given_name"] = full["given_name"] or str(full["full_name"]).split(" ")[0]
    return full


def read(folder: pathlib.Path) -> dict:
    return complete(json.loads(sealed.read(folder / "persona.json")))


def _timezone_known(name) -> bool:
    from zoneinfo import ZoneInfo
    try:
        ZoneInfo(str(name))
        return bool(name)
    except Exception:  # an unknown name, or no time zone data on this computer
        return False


def problems(data: dict, today: dt.date = None) -> dict:
    """{field: what is wrong with it} for a persona file; empty when it can be used."""
    from .languages import LANGUAGES
    found = {}
    data = {**DEFAULTS, **data}
    operator = {**OPERATOR, **(data.get("operator") or {})}
    for key in ("full_name", "given_name", "native_name"):
        value = data.get(key)
        if not isinstance(value, str) or len(value) > 80 or re.search(r"[\x00-\x1f⟦⟧]", value):
            found[key] = "One line of at most 80 characters."
    if not str(data.get("full_name") or "").strip():
        found["full_name"] = "A name is needed."
    today = today or dt.date.today()
    try:
        born = dt.date.fromisoformat(str(data.get("birthday")))
        age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        if age < ADULT:
            found["birthday"] = f"The persona has to be an adult ({ADULT} or older)."
    except ValueError:
        found["birthday"] = "A date like 1998-01-31 is needed."
    if data.get("pronouns") not in PRONOUNS:
        found["pronouns"] = "One of: " + ", ".join(PRONOUNS)
    if operator.get("pronouns") not in PRONOUNS:
        found["operator.pronouns"] = "One of: " + ", ".join(PRONOUNS)
    spoken = data.get("languages")
    if not isinstance(spoken, list) or not spoken or any(code not in LANGUAGES for code in spoken):
        found["languages"] = "At least one of the languages on the list."
    if data.get("handle") and not re.fullmatch(r"[a-zA-Z0-9-]+(\.[a-zA-Z0-9-]+)+", str(data["handle"])):
        odd = re.search(r"[^a-zA-Z0-9.-]", str(data["handle"]))
        found["handle"] = (f"Bluesky handles have only letters, digits, hyphens and dots, so “{odd.group()}” cannot be in one." if odd
                           else "A handle like name.bsky.social, without the @.")
    if not _timezone_known(data.get("home_timezone")):
        found["home_timezone"] = "A time zone like Europe/Lisbon is needed."
    if operator.get("timezone") and not _timezone_known(operator["timezone"]):
        found["operator.timezone"] = "A time zone like Europe/Lisbon, or empty."
    return found


try:
    PERSONA = read(HOME if EXISTS else _ROOT / "persona.example")
except sealed.SealError as error:
    raise SystemExit(f"{error}. How to move a persona: deploy/README_VPS.md, step 3.") from None
FULL_NAME, NAME, NATIVE_NAME = PERSONA["full_name"], PERSONA["given_name"], PERSONA["native_name"]
LANGUAGES_SPOKEN = list(PERSONA["languages"])
PICTURES = HOME / "pictures"

_WORD = re.compile(r"⟦.*?⟧|(?<![\w:|/.\-])(she|her|hers|herself|woman|he|him|his|himself|man)(?![\w=|])", re.I | re.S)
# After "her", these words mean a person ("tells her about it"); anything else is something of hers ("her day").
_PERSON_FOLLOWS = re.compile(
    r"\s*(?:$|[.,;:!?)\]}\"'\n…]|(?:and|or|but|to|for|in|on|at|with|by|from|into|when|while|if|as|that|so|about|after|before|now|"
    r"than|because|once|where|what|how|who|unless|until|again|too|there|here|then|yet|cold|is|was|would|feel|feels|think|want|wants|do|does|did|the|a|an|"
    r"something|anything|nothing|everything|out|up|down|off|back|through|like|more|this|these|not|no|never|along|away|any|even|"
    r"under|over|between|without|instead|exactly|directly|privately|personally|yourself|today|tonight)\b)", re.I)


def _said(word: str, after: str, pronouns: str, name: str, male_wording: bool) -> str:
    base = {"he": "she", "his": "his", "himself": "herself", "man": "woman", "him": "her"}.get(word, word) if male_wording else word
    if not male_wording and base == "her" and not _PERSON_FOLLOWS.match(after):
        base = "his"
    elif male_wording and word == "his" and _PERSON_FOLLOWS.match(after):
        base = "hers"
    forms = PRONOUNS[pronouns]
    if forms:
        return forms[base]
    return {"she": name, "her": name, "his": f"{name}'s", "hers": f"{name}'s", "herself": "themself", "woman": "person"}[base]


def worded(text: str, pronouns: str = None, operator: str = None, name: str = None) -> str:
    """A prompt in the persona's and the operator's own pronouns.

    The prompts here are written with "she" for the persona and "he" for the operator. ⟦...⟧ marks a value put into the
    text, such as a memory or a name: it is passed through unchanged.
    """
    pronouns, operator, name = pronouns or PERSONA["pronouns"], operator or PERSONA["operator"]["pronouns"], name or NAME

    def swap(found):
        whole = found.group(0)
        if whole[0] == "⟦":
            return whole[1:-1]
        word = whole.lower()
        about_operator = word in ("he", "him", "his", "himself", "man")
        said = _said(word, text[found.end():], operator if about_operator else pronouns, "the operator" if about_operator else name, about_operator)
        if len(whole) > 1 and whole.isupper():
            return said.upper()
        return said[0].upper() + said[1:] if whole[0].isupper() else said

    return _WORD.sub(swap, text)
