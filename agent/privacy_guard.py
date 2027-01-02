"""The last, fixed check before a text leaves for Bluesky: does it contain something only her private records know?

No model takes part. It compares the text with the private records themselves and looks for five things:

* ``name``: a name from a private detail, an open private plan, or the operator's own (he gave it, or ``who_he_is`` has it)
* ``phrase``: a longer run of the same words as in a private chat, diary, private chapter, note, or private prompt
* ``details``: most of the telling words of one short private record, in any order
* ``number`` / ``address``: a phone number or similar, or a mail address, from any private record

Whatever her public records also contain is not private. Single ordinary words never count, and neither does talking
about the same subject: the separate model review judges meaning, this only catches what was carried over.
When the private records cannot be read, the answer is ``unavailable`` and the text stays here as well.

Nothing here prints, stores or returns any of the compared text, only those category names.
"""
from __future__ import annotations

import functools
import json
import os
import pathlib
import re
import threading
import unicodedata
from dataclasses import dataclass, field

from .life import _COMMON
from .memory_index import _SMALL_WORDS
from .visual_identity import split_scene_scaffolding

RUN_WORDS, RUN_WORDS_KOREAN, RUN_TELLING = 7, 5, 5  # a shared run: at least this many words, and telling ones among them
ORDER_TURNS = 6  # what an order to post something may draw on

_STOP = _COMMON | _SMALL_WORDS
_WORD = re.compile(r"[가-힣]+|[^\W_가-힣]+")  # "Miso가" is a name and its particle
_SENTENCE = re.compile(r"[.!?;:\n]+")
_NAMED = re.compile(r"\b(?:[Nn]amed|[Cc]alled|[Nn]ame is|[Nn]ame's)\s+([^\W\d_]{3,})")
_MY_NAME = re.compile(r"\bmy name(?:'s| is)\s+([^\W\d_]{3,})(\s*(?:$|[.,!?\n]))?", re.I)
# "call me Flint": often an ordinary word too, so it counts only with the capital he gave it.
_CALL_ME = re.compile(r"\b(?i:call me|i go by|i(?:['’]m| am) called)\s+([^\W\d_]{3,})")
_NAMED_KOREAN = re.compile(r"이름은\s*([가-힣]{2,4}?)(?:이야|야|이에요|예요|입니다|이고|고)?(?=$|[\s.,!?])")
_MY_NAME_KOREAN = re.compile(r"(?:내|제)\s+" + _NAMED_KOREAN.pattern)
_HANDLE_RE = re.compile(r"^[a-z0-9_]{5,}$")
_DIGITS = re.compile(r"\+?\d[\d .()/-]{5,}\d")
_DATE = re.compile(r"(?:19|20)\d\d[-./ ]?[01]\d[-./ ]?[0-3]\d")
_MAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Written with a capital, but nobody's secret.
_ORDINARY = set(
    ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "christmas", "easter", "chuseok", "seollal", "seoul", "korea", "korean", "koreans", "english", "german", "germany", "japan", "japanese", "china", "chinese", "america", "american", "europe", "european", "france", "french", "spain", "spanish", "italy", "italian", "london", "paris", "berlin", "tokyo", "asia", "asian", "bluesky", "telegram", "instagram", "youtube", "netflix", "spotify", "kakao", "kakaotalk", "google", "internet", "single", "married", "dating", "divorced", "secret", "private", "none", "nothing", "nobody", "everything", "someone", "something", "always", "never", "sometimes", "happy", "lonely", "yes", "maybe", "home", "work", "money", "family", "friends", "mother", "father", "mom", "dad", "sister", "brother", "boyfriend", "girlfriend", "husband", "wife", "love", "life", "she", "her", "his", "him", "they", "this", "that", "there", "here", "when", "where", "what", "who", "how", "why", "with", "without", "not", "and", "but", "for", "from", "living", "lives"])


def _plain(text: str) -> str:
    text = "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")
    return re.sub(r"(?<=\w)['’](?=\w)", "", re.sub(r"(?<=\w)['’][sS]\b", "", text))


def _words(text: str) -> list:
    return _WORD.findall(_plain(text).lower())


def _telling(word: str) -> bool:
    return word not in _STOP and len(word) >= (2 if "가" <= word[0] <= "힣" else 3)


def _stems(words) -> set:
    return {w.rstrip("s") for w in words if _telling(w)}


def _is_name_word(word: str) -> bool:
    return len(word) >= 3 and word[0].isupper() and word[1:].islower() and word.isalpha()


def _names(text: str) -> set:
    """Words written like a name: capitals inside a sentence, or a short text that is nothing but capitals."""
    found = {m.group(1) for m in _NAMED.finditer(text) if _is_name_word(m.group(1))}
    for sentence in _SENTENCE.split(text):
        words = re.findall(r"[^\W\d_]+", sentence)
        like = [_is_name_word(w) for w in words]
        found.update(w for i, (w, yes) in enumerate(zip(words, like, strict=True)) if yes and (i or (all(like) and len(words) <= 3)))
    return ({w.lower() for w in found} | set(_NAMED_KOREAN.findall(text))) - _ORDINARY


def _numbers(text: str) -> set:
    out = set()
    for raw in _DIGITS.findall(text):
        digits = re.sub(r"\D", "", raw).lstrip("0")
        if len(digits) >= 7 and not digits.endswith("000") and not _DATE.match(raw):
            out.add(digits)
    return out


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def _dicts(value) -> list:
    return [v for v in (value.values() if isinstance(value, dict) else value if isinstance(value, list) else []) if isinstance(v, dict)]


@dataclass
class Records:
    """What is compared. ``short``: (text, how many telling words must come together)."""
    public: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    short: list = field(default_factory=list)
    names: set = field(default_factory=set)
    nicknames: set = field(default_factory=set)  # with their capital
    handles: set = field(default_factory=set)
    chat_ids: set = field(default_factory=set)

    def keep_names(self, his: set) -> None:
        self.nicknames |= {n for n in his if n[:1].isupper()}
        self.names |= {n for n in his if not n[:1].isupper()}


def _lines(path) -> list:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return [r for r in rows if isinstance(r, dict)]


def _his_name(text: str) -> set:
    found = {m.group(1).lower() for m in _MY_NAME.finditer(text) if m.group(1)[0].isupper() or m.group(2) is not None}
    return ({n for n in found if n not in _STOP} | set(_MY_NAME_KOREAN.findall(text))) - _ORDINARY


def his_names(text: str) -> set:
    """The names he gave himself: his own in small letters, and what he wants to be called with its capital."""
    return _his_name(text) | {m.group(1) for m in _CALL_ME.finditer(text) if m.group(1)[:1].isupper() and m.group(1).lower() not in _STOP | _ORDINARY}


@dataclass
class _Prepared:
    """Stat-cached Records paired with pre-tokenized matching structures."""
    records: Records
    public_text: str
    public_low: str
    public_words: set
    names: set
    korean_names: tuple
    handle_pats: tuple
    public_capitals: set
    chat_id_pats: tuple
    known_numbers: set
    known_addresses: set
    private_joined: str
    public_joined: str
    short_stems: tuple


_CACHE_LOCK = threading.Lock()
_COLLECT_CACHE: dict = {}
_COLLECT_CACHE_MAX = 32


def _clear_cache() -> None:
    with _CACHE_LOCK:
        _COLLECT_CACHE.clear()


def _stat_sig(path) -> tuple | None:
    if not isinstance(path, (str, pathlib.Path)) and not (
        isinstance(path, os.PathLike) and "Mock" not in type(path).__name__
    ):
        return None
    p = pathlib.Path(path)
    try:
        resolved = str(p.resolve())
        st = p.stat()
        return (resolved, st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        try:
            resolved = str(p.resolve())
        except OSError:
            resolved = str(path)
        return (resolved, None, None, None)


@functools.lru_cache(maxsize=128)
def _handle_pattern(handle: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z0-9_]){re.escape(handle)}(?![a-z0-9_])")


@functools.lru_cache(maxsize=128)
def _chat_id_pattern(chat_id: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\d){re.escape(chat_id)}(?!\d)")


def _prepare_records(r: Records) -> _Prepared:
    public_text, private_text = "\n".join(r.public), "\n".join(r.texts)
    public_low = _plain(public_text).lower()
    public_words = set(_words(public_text))
    names = r.names - public_words
    korean_names = tuple(n for n in names if n and "가" <= n[0] <= "힣")
    handle_pats = tuple(
        pat
        for h in r.handles
        for pat in (_handle_pattern(h),)
        if not pat.search(public_low)
    )
    public_capitals = set(re.findall(r"[^\W\d_]+", _plain(public_text)))
    chat_id_pats = tuple(
        pat
        for cid in r.chat_ids
        for pat in (_chat_id_pattern(cid),)
        if not pat.search(public_text)
    )
    known_numbers = _numbers(private_text) - _numbers(public_text)
    known_addresses = {m.lower() for m in _MAIL.findall(private_text)} - {m.lower() for m in _MAIL.findall(public_text)}
    public_stems = _stems(public_words)
    short_stems = tuple((_stems(_words(told)) - public_stems, least) for told, least in r.short)
    return _Prepared(
        records=r,
        public_text=public_text,
        public_low=public_low,
        public_words=public_words,
        names=names,
        korean_names=korean_names,
        handle_pats=handle_pats,
        public_capitals=public_capitals,
        chat_id_pats=chat_id_pats,
        known_numbers=known_numbers,
        known_addresses=known_addresses,
        private_joined=_joined(r.texts),
        public_joined=_joined(r.public),
        short_stems=short_stems,
    )


def _collect_prepared(direct: bool, ordered: bool, counterpart: str = "") -> _Prepared:
    from . import private_prompts as private_prompts_mod
    from .config import config
    from .continuity import ContinuityStore
    from .life import journal
    from .memory_store import memory_store
    from .mind_state import OPEN_STATUSES, mind_store
    from .operator_channel import OperatorChannel
    from .private_prompts import _load as private_prompts
    from .state_manager import state_manager
    from .vault import vault

    cp = str(counterpart or "").strip().lower().lstrip("@")
    her_life = journal()
    mind_st = mind_store()
    channel_st = OperatorChannel()
    continuity_st = ContinuityStore()
    journal_jsonl = vault.vault_dir / "private_journal.jsonl"
    dms_jsonl = vault.vault_dir / "private_dms.jsonl"
    prompts = private_prompts()
    emotions = state_manager.get_state().emotions
    emotions_sig = json.dumps(emotions, sort_keys=True, ensure_ascii=False, default=str)
    prompts_sig = tuple(sorted((str(k), str(v)) for k, v in prompts.items()))
    handle = str(config.operator_telegram_handle or "").lstrip("@").lower()
    chat_id = str(config.telegram_chat_id or "").strip()

    file_sigs = (
        _stat_sig(getattr(her_life, "path", None)),
        _stat_sig(getattr(her_life, "private_path", None)),
        _stat_sig(getattr(memory_store, "recent_context_file", None)),
        _stat_sig(getattr(mind_st, "path", None)),
        _stat_sig(getattr(channel_st, "path", None)),
        _stat_sig(getattr(continuity_st, "path", None)),
        _stat_sig(journal_jsonl),
        _stat_sig(dms_jsonl),
        _stat_sig(getattr(state_manager, "state_file", None)),
        _stat_sig(getattr(private_prompts_mod, "LOCAL_FILE", None)),
    )
    cacheable = all(sig is not None for sig in file_sigs)
    stat_key = (
        *file_sigs,
        os.environ.get("PRIVATE_PROMPTS", ""),
        prompts_sig,
        emotions_sig,
        handle,
        chat_id,
    )
    mode_key = (bool(direct), bool(ordered), cp)
    if cacheable:
        with _CACHE_LOCK:
            cached = _COLLECT_CACHE.get(mode_key)
            if cached is not None and cached[0] == stat_key:
                return cached[1]

    r = Records()

    recent = memory_store.get_recent_context()
    r.public += [*_strings(her_life.load()), *_strings(memory_store.get_identity()), *_strings([recent.get("posts"), recent.get("replies")])]
    hidden = her_life._load_private()
    for row in [*_dicts(hidden["details"]), *_dicts(hidden["changes"])]:
        # Earlier values too: what she no longer keeps secret she makes public, she does not just change it.
        for text in _strings([row.get(k) for k in ("value", "before", "now", "prev", "prev_before")]):
            r.names |= _names(text)
            r.short.append((text, 3))
            r.texts.append(text)

    mind = mind_st.load()
    r.public += _strings([c.get("summary") for c in _dicts(mind["public_chapters"])])
    r.public += _strings([h.get("what") for h in _dicts(mind["happened"])])
    for person in [*_dicts(mind["people"]), *_dicts(mind["old_people"])]:
        r.public += _strings([person.get(k) for k in ("name", "who", "between", "lately")] + [s.get("text") for s in _dicts(person.get("said") or [])])
    for place in [*_dicts(mind.get("places")), *_dicts(mind.get("old_places"))]:
        r.public += _strings([place.get(k) for k in ("name", "kind", "lately")])
    for ripple in _dicts(mind.get("ripples")):
        r.public += _strings([ripple.get("seed"), ripple.get("from_event")])
    r.texts += _strings(mind["operator_chapters"])
    for moment in [mind["right_now"], *_dicts(mind["recent_stream"])]:
        (r.texts if moment.get("private") else r.public).extend(_strings([moment.get("location"), moment.get("activity"), moment.get("in_short")]))
        r.texts += _strings(moment.get("inner_thought"))
    (r.texts if mind["wearing"].get("private") else r.public).extend(_strings(mind["wearing"].get("what")))
    for plan in _dicts(mind["active_plans"]):
        told = " ".join(_strings([plan.get("title"), plan.get("place"), [s.get("what") for s in _dicts(plan.get("public_steps"))]]))
        r.texts += _strings(plan.get("private_notes"))
        if plan.get("visibility") == "public_ok":
            r.public.append(told)
            continue
        r.texts.append(told)
        r.short.append((told, 4))
        if plan.get("status") in OPEN_STATUSES:
            r.names |= _names(str(plan.get("place") or "")) | _names(str(plan.get("title") or ""))

    channel = channel_st.load()
    turns = _dicts(channel["turns"])
    r.keep_names({str(n) for n in channel.get("his_names") or []})  # kept when their chat was forgotten
    for turn in turns:
        r.keep_names(his_names(str(turn.get("inbound") or "")))
    for turn in turns[:-ORDER_TURNS] if ordered else turns:
        res = turn.get("result") or {}
        r.texts += _strings([turn.get("inbound"), [e.get("first") for e in _dicts(turn.get("edits") or [])], turn.get("reply"), res.get("told")])
        for ps in _strings(res.get("photo_shows")):
            r.texts.extend(split_scene_scaffolding(ps))
    r.texts += _strings([channel.get("outreach"), channel.get("notes"), (channel.get("him_now") or {}).get("sense")])
    for coming in _dicts(channel.get("his_dates") or []):
        r.texts.append(str(coming.get("what") or ""))
        r.short.append((str(coming.get("what") or ""), 4))
    r.texts += [str(o.get("what") or "") for o in _dicts(channel.get("open_between") or [])]
    r.texts += _strings([[t.get("thoughts"), t.get("want")] for t in _dicts(channel.get("thoughts") or [])])

    for item in [i for name in ("memories", "commitments") for i in _dicts(continuity_st.load()[name])]:
        told, scope = " ".join(_strings([item.get("topic"), item.get("text")])), str(item.get("scope") or "")
        if scope == "public":
            r.public.append(told)
        elif scope == "operator" or not direct or (cp and scope != f"private:{cp}"):
            r.texts.append(told)
            r.short.append((told, 4))
            r.names |= {m.group(1).lower() for m in _NAMED.finditer(told) if _is_name_word(m.group(1))} - _ORDINARY if scope == "operator" else set()

    r.texts += _strings([e.get("entry") for e in _lines(journal_jsonl)])
    for e in _lines(dms_jsonl):
        if direct:
            eh = str(e.get("handle") or "").strip().lower().lstrip("@")
            ec = str(e.get("convo_id") or "").strip().lower()
            if not cp or cp in (eh, ec):
                continue
        r.texts += _strings([e.get("incoming"), e.get("outgoing")])
    r.texts += _strings([f.get("cause") for f in _dicts(emotions) if f.get("scope") == "private"])

    r.texts += [v for k, v in prompts.items() if k != "public_personality"]
    r.public += _strings(prompts.get("public_personality"))
    r.names |= _names(prompts.get("who_he_is", ""))
    if _HANDLE_RE.fullmatch(handle):
        if "_" in handle:
            r.handles.add(handle)
        else:
            r.names.add(handle)
    if chat_id:
        r.texts.append(chat_id)
        if len(chat_id) >= 5 and chat_id.isdigit():
            r.chat_ids.add(chat_id)

    prep = _prepare_records(r)
    if cacheable:
        with _CACHE_LOCK:
            if mode_key not in _COLLECT_CACHE and len(_COLLECT_CACHE) >= _COLLECT_CACHE_MAX:
                _COLLECT_CACHE.pop(next(iter(_COLLECT_CACHE)))
            _COLLECT_CACHE[mode_key] = (stat_key, prep)
    return prep


def _collect(direct: bool, ordered: bool, counterpart: str = "") -> Records:
    return _collect_prepared(direct, ordered, counterpart=counterpart).records


def _joined(texts) -> str:
    return "\n".join(f" {' '.join(_words(t))} " for t in texts)


def _shares_a_run(words: list, private: str, public: str) -> bool:
    korean = sum("가" <= w[0] <= "힣" for w in words) * 2 > len(words)
    least = RUN_WORDS_KOREAN if korean else RUN_WORDS
    for start in range(len(words) - least + 1):
        end = start + least
        if f" {' '.join(words[start:end])} " not in private:
            continue
        while end < len(words) and f" {' '.join(words[start:end + 1])} " in private:
            end += 1
        run = words[start:end]
        if sum(map(_telling, run)) < RUN_TELLING:
            continue
        # A word more or less at the edges does not make a public sentence private.
        if not any(f" {' '.join(run[a:len(run) - b])} " in public for a in range(3) for b in range(3 - a)):
            return True
    return False


def _compare_prepared(text: str, prep: _Prepared) -> str:
    r = prep.records
    plain_low = _plain(text).lower()
    words = _words(text)
    if prep.names & set(words) or any(w.startswith(n) for w in words for n in prep.korean_names):
        return "name"
    for pat in prep.handle_pats:
        if pat.search(plain_low):
            return "name"
    capitals = set(re.findall(r"[^\W\d_]+", _plain(text)))
    if r.nicknames & capitals - prep.public_capitals:
        return "name"
    for pat in prep.chat_id_pats:
        if pat.search(text):
            return "number"
    if any(a.endswith(b) or b.endswith(a) for a in _numbers(text) for b in prep.known_numbers):
        return "number"
    addresses = {m.lower() for m in _MAIL.findall(text)}
    if addresses & prep.known_addresses:
        return "address"
    if _shares_a_run(words, prep.private_joined, prep.public_joined):
        return "phrase"
    here = _stems(words)
    for only_here, least in prep.short_stems:
        together = len(only_here & here)
        if together >= least and together * 5 >= len(only_here) * 3:
            return "details"
    return ""


def _compare(text: str, r: Records) -> str:
    return _compare_prepared(text, _prepare_records(r))


def find(text: str, *, direct: bool = False, ordered: bool = False, counterpart: str = "") -> str:
    """"" when nothing private is in ``text``, else the kind of thing that was found.

    ``direct``: an answer inside a Bluesky conversation. ``ordered``: the operator asked for this text.
    """
    if not str(text or "").strip():
        return ""
    try:
        return _compare_prepared(str(text), _collect_prepared(direct, ordered, counterpart=counterpart))
    except Exception as error:
        print(f"[Privacy] The private records could not be compared: {type(error).__name__}")
        return "unavailable"


def screen(text: str, *, direct: bool = False, ordered: bool = False, dry_run: bool = False, counterpart: str = "") -> str:
    """``find``, and when something was found: say so in the log and to the operator, and count it."""
    found = find(text, direct=direct, ordered=ordered, counterpart=counterpart)
    if found:
        print(f"[Privacy] Text held back ({found}); it is not shown here.")
        if not dry_run:
            from . import diagnostics
            diagnostics.count("held_" + found)
            try:
                from .notifier import notifier
                notifier.operational_alert("private_detail_held")
            except Exception as error:  # it is held back either way
                print(f"[Privacy] Alert not sent: {type(error).__name__}")
    return found
