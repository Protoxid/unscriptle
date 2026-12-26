"""What she keeps doing in her latest texts, read from the texts themselves. Nothing here is a list of what she may not say.

A model writes on in the manner of what it wrote before, so a phrase used twice soon comes back every time. She is told
what has worn thin lately; whether and how she changes it is hers.
"""
import re
import statistics

TIMES = 3  # in how many of the texts something has to come back
WORDS = range(8, 2, -1)  # longest phrase first
SHOWN = 8
MUCH_LONGER = 3
LONG_TEXT = 20  # words; below this nobody minds the difference

_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_EMOJI = re.compile("[\U0001F1E6-\U0001FAFF\u2600-\u27BF\u2B50]")
_NOTE = re.compile(r"\[[^\]]*\]?")  # what the code noted about a photo, not her words
_TEMPERATURE = re.compile(r"(?<![\w.,])-\d{1,2}(?:\.\d+)?(?![\w:-])|(?<![\w.,])\d{1,2}(?:\.\d+)?\s?(?:°|degrees?\b|도(?![가-힣]))", re.I)


def _words(text) -> list:
    return _WORD.findall(_NOTE.sub(" ", str(text or "")).replace("\u2019", "'").lower())


def worn_phrases(texts, his=()) -> list:
    """Phrases and emoji that came back in several of ``texts``. What he says too belongs to both of them and is left out,
    and so is a three-word phrase built on two words of his."""
    rows = [_words(t) for t in texts]
    shared = " " + " | ".join(" ".join(_words(t)) for t in his) + " "
    found = []
    for size in WORDS:
        counts = {}
        for row in rows:
            for phrase in {" ".join(row[i:i + size]) for i in range(len(row) - size + 1)}:
                counts[phrase] = counts.get(phrase, 0) + 1
        for phrase, times in counts.items():
            words = phrase.split()
            parts = [phrase] if size > 3 else [" ".join(words[:2]), " ".join(words[1:])]
            if times >= TIMES and not any(f" {part} " in shared for part in parts) and not any(f" {phrase} " in f" {longer} " for _, longer in found):
                found.append((times, phrase))
    emoji = {}
    for text in texts:
        for sign in set(_EMOJI.findall(_NOTE.sub(" ", str(text or "")))):
            emoji[sign] = emoji.get(sign, 0) + 1
    found += [(times, sign) for sign, times in emoji.items() if times >= TIMES and not any(sign in str(t) for t in his)]
    return [phrase for _, phrase in sorted(found, key=lambda f: -f[0])[:SHOWN]]


def how_long(text) -> int:
    """Its words, without what the code noted about a photo."""
    return len(_words(text))


def lengths(hers, his, last=5):
    """(her usual words, his) when her latest texts are much longer than his, else None."""
    counts = [[len(_words(t)) for t in texts if _words(t)][-last:] for texts in (hers, his)]
    if not all(counts):
        return None
    mine, theirs = (round(statistics.median(c)) for c in counts)
    return (mine, theirs) if mine > LONG_TEXT and mine >= MUCH_LONGER * theirs else None


def only_hers_close_with_a_period(hers, his, last=6) -> bool:
    """Whether her latest texts all close with a period while his mostly do not. Dots that trail off are something else."""
    def closes(text):
        return text.endswith(".") and not text.endswith("..")

    mine, theirs = ([t for t in (_NOTE.sub(" ", str(t or "")).strip() for t in texts) if t][-last:] for texts in (hers, his))
    return len(mine) >= 4 and bool(theirs) and all(map(closes, mine)) and 2 * sum(map(closes, theirs)) < len(theirs)


def weather_already_told(texts) -> bool:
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


def cadence_habits(texts, *, last: int = 6) -> list[str]:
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
    return found
