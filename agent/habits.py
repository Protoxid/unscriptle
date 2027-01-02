"""What she keeps doing in her latest texts, read from the texts themselves. Nothing here is a list of what she may not say.

A model writes on in the manner of what it wrote before, so a phrase used twice soon comes back every time. She is told
what has worn thin lately; whether and how she changes it is hers.
"""
from __future__ import annotations

import re
import statistics
from collections.abc import Iterable

TIMES = 3  # in how many of the texts something has to come back
WORDS = range(8, 2, -1)  # longest phrase first
SHOWN = 8
MUCH_LONGER = 3
LONG_TEXT = 20  # words; below this nobody minds the difference
SHORT_HIS = 4  # words; when his median is this brief, a shorter threshold applies
LONG_FOR_SHORT = 12  # words; hers compared with his <= SHORT_HIS
MONOLITH_WORDS = 12  # words; single-block threshold for bubble-streak mirror

_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_EMOJI = re.compile("[\U0001F1E6-\U0001FAFF\u2600-\u27BF\u2B50]")
_NOTE = re.compile(r"\[[^\]]*\]?")  # what the code noted about a photo, not her words
_TEMPERATURE = re.compile(r"(?<![\w.,])-\d{1,2}(?:\.\d+)?(?![\w:-])|(?<![\w.,])\d{1,2}(?:\.\d+)?\s?(?:°|degrees?\b|도(?![가-힣]))", re.I)
_BUBBLE_SPLIT = re.compile(r"(?:\r?\n[ \t]*\|{2,}[ \t]*(?:\r?\n)?|\r?\n[ \t]*\r?\n)")
_EM_DASH_RE = re.compile(r"\u2014|\s--\s")
_NOT_JUST_RE = re.compile(
    r"\b(?:not|isn't|wasn't|aren't|weren't|doesn't|don't|didn't)\s+[^.!?\n,;]{1,50}[,;]?\s+"
    r"(?:just|only|simply|rather|actually)\b|\bit's not\b.{1,40}\bit's\b",
    re.I,
)
_SUMMARY_CLOSING_RE = re.compile(
    r"(?:^|[.!?\n]\s*)(?:overall|all in all|in short|either way|at the end of the day|"
    r"so yeah|that said|long story short|anyway,?\s+(?:the point is|so yeah)|to sum up|in the end)\b"
    r"[^.!?\n]*[.!]?\s*$",
    re.I,
)


def _words(text: object) -> list[str]:
    return _WORD.findall(_NOTE.sub(" ", str(text or "")).replace("\u2019", "'").lower())


def worn_phrases(texts: Iterable[object], his: Iterable[object] = ()) -> list[str]:
    """Phrases and emoji that came back in several of ``texts``. What he says too belongs to both of them and is left out,
    and so is a three-word phrase built on two words of his."""
    rows = [_words(t) for t in texts]
    shared = " " + " | ".join(" ".join(_words(t)) for t in his) + " "
    found: list[tuple[int, str]] = []
    for size in WORDS:
        counts: dict[str, int] = {}
        for row in rows:
            for phrase in {" ".join(row[i:i + size]) for i in range(len(row) - size + 1)}:
                counts[phrase] = counts.get(phrase, 0) + 1
        for phrase, times in counts.items():
            words = phrase.split()
            parts = [phrase] if size > 3 else [" ".join(words[:2]), " ".join(words[1:])]
            if times >= TIMES and not any(f" {part} " in shared for part in parts) and not any(f" {phrase} " in f" {longer} " for _, longer in found):
                found.append((times, phrase))
    emoji: dict[str, int] = {}
    for text in texts:
        for sign in set(_EMOJI.findall(_NOTE.sub(" ", str(text or "")))):
            emoji[sign] = emoji.get(sign, 0) + 1
    found += [(times, sign) for sign, times in emoji.items() if times >= TIMES and not any(sign in str(t) for t in his)]
    return [phrase for _, phrase in sorted(found, key=lambda f: -f[0])[:SHOWN]]


def how_long(text: object) -> int:
    """Its words, without what the code noted about a photo."""
    return len(_words(text))


def lengths(hers: Iterable[object], his: Iterable[object], last: int = 5) -> tuple[int, int] | None:
    """(her usual words, his) when her latest texts are much longer than his, else None."""
    counts = [[len(_words(t)) for t in texts if _words(t)][-last:] for texts in (hers, his)]
    if not all(counts):
        return None
    mine, theirs = (round(statistics.median(c)) for c in counts)
    if theirs <= SHORT_HIS and mine >= LONG_FOR_SHORT:
        return (mine, theirs)
    return (mine, theirs) if mine > LONG_TEXT and mine >= MUCH_LONGER * theirs else None


def _clean_recent(texts: Iterable[object], last: int) -> list[str]:
    cleaned = [_NOTE.sub(" ", str(t or "")).strip() for t in texts]
    return [t for t in cleaned if t][-last:]


def _is_multi_bubble(text: str) -> bool:
    return len([p.strip() for p in _BUBBLE_SPLIT.split(text) if p.strip()]) >= 2


def monolithic_bubble_streak(hers: Iterable[object], his: Iterable[object] = (), last: int = 5) -> str:
    """Factual observation when her recent texts are all single blocks while his come in bursts or short lines."""
    mine = _clean_recent(hers, last)
    if len(mine) < 4 or any(_is_multi_bubble(t) for t in mine):
        return ""
    word_counts = [len(_words(t)) for t in mine]
    if not word_counts or statistics.median(word_counts) < MONOLITH_WORDS:
        return ""
    theirs = _clean_recent(his, last)
    if theirs:
        if sum(1 for t in theirs if _is_multi_bubble(t)) >= 2:
            return "sending every recent message as one single block while his came in split bubbles"
        his_words = [len(_words(t)) for t in theirs if _words(t)]
        if his_words and statistics.median(his_words) <= 6:
            return "sending every recent message as one single block while his were short lines"
    if sum(1 for c in word_counts if c >= MONOLITH_WORDS) >= 4:
        return "sending every recent message as one single block"
    return ""


def _has_latin_letters(text: str) -> bool:
    return any("a" <= ch.lower() <= "z" for ch in text)


def _starts_capitalized(text: str) -> bool:
    for ch in text:
        if ch.isalpha():
            return ch.isupper()
    return False


def _ends_with_formal_punct(text: str) -> bool:
    return bool(text) and text[-1] in ".?!" and not text.endswith("..")


def formality_asymmetry(hers: Iterable[object], his: Iterable[object], last: int = 6) -> str:
    """Factual observation when her recent Latin texts are formally capitalized/punctuated while his are loose/lowercase."""
    mine_latin = [t for t in _clean_recent(hers, last) if _has_latin_letters(t)]
    theirs_latin = [t for t in _clean_recent(his, last) if _has_latin_letters(t)]
    if len(mine_latin) < 4 or len(theirs_latin) < 2:
        return ""
    her_formal_caps = sum(1 for t in mine_latin if _starts_capitalized(t)) == len(mine_latin)
    his_loose_caps = 2 * sum(1 for t in theirs_latin if _starts_capitalized(t)) < len(theirs_latin)
    her_formal_punct = sum(1 for t in mine_latin if _ends_with_formal_punct(t)) * 4 >= len(mine_latin) * 3
    his_loose_punct = 2 * sum(1 for t in theirs_latin if _ends_with_formal_punct(t)) < len(theirs_latin)
    if her_formal_caps and his_loose_caps and her_formal_punct and his_loose_punct:
        return "capitalizing and punctuating every recent message while his are loose and lowercase"
    if her_formal_caps and his_loose_caps:
        return "capitalizing every recent message while his are mostly lowercase"
    if her_formal_punct and his_loose_punct:
        return "closing most recent messages with formal punctuation while his do not"
    return ""


def rlhf_crutches(texts: Iterable[object], *, last: int = 6) -> list[str]:
    """Factual observations for repeated assistant-style crutches (dashes, 'not X, just Y', neat summaries)."""
    recent = _clean_recent(texts, last)
    if len(recent) < TIMES:
        return []
    found: list[str] = []
    if sum(1 for t in recent if _EM_DASH_RE.search(t)) >= TIMES:
        found.append("using em-dash breaks repeatedly")
    if sum(1 for t in recent if _NOT_JUST_RE.search(t.replace("\u2019", "'"))) >= TIMES:
        found.append("repeating 'not X, just Y' contrast phrasing")
    if sum(1 for t in recent if _SUMMARY_CLOSING_RE.search(t.replace("\u2019", "'"))) >= TIMES:
        found.append("wrapping up messages with a neat summary line")
    return found


def only_hers_close_with_a_period(hers: Iterable[object], his: Iterable[object], last: int = 6) -> bool:
    """Whether her latest texts all close with a period while his mostly do not. Dots that trail off are something else."""
    def closes(text: str) -> bool:
        return text.endswith(".") and not text.endswith("..")

    mine, theirs = ([t for t in (_NOTE.sub(" ", str(t or "")).strip() for t in texts) if t][-last:] for texts in (hers, his))
    return len(mine) >= 4 and bool(theirs) and all(map(closes, mine)) and 2 * sum(map(closes, theirs)) < len(theirs)


def weather_already_told(texts: Iterable[object]) -> bool:
    """Whether one of ``texts`` already gave a temperature."""
    return any(_TEMPERATURE.search(str(t or "")) for t in texts)


_AGREEMENT_OPENERS = (
    "yes", "yeah", "yep", "yup", "totally", "definitely", "absolutely", "of course", "sure",
    "true", "right", "fair", "fair enough", "agreed", "i agree", "i hear you", "i get that",
    "you're right", "that makes sense", "맞아", "맞아요", "맞네", "그래", "응", "당연하지",
)
_AGREEMENT_RE = re.compile(
    r"^\s*(?:" + "|".join(re.escape(p) for p in sorted(_AGREEMENT_OPENERS, key=len, reverse=True)) + r")(?=$|[\s.,!?;:—–\-])",
    re.IGNORECASE,
)
_TRAILING_NON_QUESTION = re.compile(r"(?:[\s\"'”’)\]\ufe0f\u200d]+|" + _EMOJI.pattern + r"+)+$")


def cadence_habits(texts: Iterable[object], *, last: int = 6) -> list[str]:
    """Plain observations about structural ruts in recent texts (no bans, no rules)."""
    cleaned = [_NOTE.sub(" ", str(t or "")).strip() for t in texts]
    recent = [t for t in cleaned if t][-last:]
    if len(recent) < 4:
        return []
    found: list[str] = []
    q_count = 0
    for text in recent:
        trimmed = text
        while True:
            updated = _TRAILING_NON_QUESTION.sub("", trimmed) if trimmed else ""
            if updated == trimmed:
                break
            trimmed = updated
        if trimmed.endswith("?"):
            q_count += 1
    if q_count >= 4 and q_count * 4 >= len(recent) * 3:
        found.append("ending most messages with a question")

    agree_count = sum(1 for text in recent if _AGREEMENT_RE.search(text.replace("\u2019", "'")))
    if agree_count >= 4 and agree_count * 3 >= len(recent) * 2:
        found.append("starting most messages with agreement")

    opener_counts: dict[str, int] = {}
    for text in recent:
        words = _WORD.findall(text.replace("\u2019", "'").lower())
        if words and len(words[0]) >= 2:
            opener_counts[words[0]] = opener_counts.get(words[0], 0) + 1
    if opener_counts:
        top_word, top_count = max(opener_counts.items(), key=lambda item: item[1])
        if top_count >= 4 and (agree_count < 4 or top_word not in _AGREEMENT_OPENERS):
            found.append(f"opening messages with '{top_word}'")
    found.extend(rlhf_crutches(recent, last=last))
    return found
