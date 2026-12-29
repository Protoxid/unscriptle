"""
agent/validator.py — Safety, Repetition, and Persona Validator (The Critic).

Verifies that all outgoing agent content adheres strictly to:
  1. No engagement bait in replies and DMs (how she writes is otherwise her own choice).
  2. No Fanvue, OnlyFans, subscriptions, promos, or bio links in replies and DMs.
  3. Repetition Protection: the same post never goes out twice.
  4. Prompt Injection Defense: Detects adversarial user attempts to hijack system instructions.
  5. Character Constraints: Checks Bluesky 300-char limits and canon-conflict checks.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Set, Tuple

from .memory_store import CANON_IDENTITY, memory_store
from .persona import NAME


FORBIDDEN_MARKETING_TERMS = [
    "fanvue", "onlyfans", "patreon", "private feed",
    "link in bio", "links in bio", "c=fv", "promo", "ppv",
    "subscribe to my", "paid tier", "exclusive content",
    "unlock exclusive", "promo code", "discount code",
]

FEED_SPAM_BAIT_PATTERNS = [
    r"\bagree or disagree\b",
    r"\bdrop a comment\b",
    r"\blet me know in the comments\b",
    r"\btag a friend\b",
    r"\bcomment below\b",
    r"\bvote in the comments\b",
    r"\b(tell me|share) in the comments\b",
]

# Robotic assistant jargon (forbidden in all outgoing messages)
ASSISTANT_JARGON_PATTERNS = [
    r"\bas an ai language model\b",
    r"\bas an ai assistant\b",
    r"\bhow can i assist you\b",
    r"\bhow may i help you\b",
    r"\bi am programmed to\b",
    r"\bhonest version of the selfie\b",
    r"\bvirtual assistant\b",
]

# Curated negative filters for community feed discovery: spam, scams, adult content, and electoral politics.
# Kept narrow on purpose: broad words ("collaboration", "sponsor", "candidate", "president", "investment",
# 정부 "government", 정당 which also means "justified") removed too many ordinary posts, including
# ones about everyday money and housing. Korean terms match as substrings.
NEGATIVE_KEYWORDS = [
    "crypto", "bitcoin", "btc", "eth", "nft", "airdrop", "presale", "giveaway", "dm me",
    "onlyfans", "fanvue", "nsfw", "porn", "xxx", "18+",
    "forex", "inversiones", "inversion",
    "politics", "election", "trump", "biden", "democrat", "republican",
    "국회", "대통령", "당대표", "선거", "탄핵",
]

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?"
          r"|dec(?:ember)?)\.?")
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_SAYS_NAME = re.compile(r"\b(?i:my name is|my name's)\s+([A-Z][\w-]*(?:\s[A-Z][\w-]*){0,2}|[\w-]+(?=\s*(?:$|[.,!?\n])))")
_SAYS_NAME_AGE = re.compile(r"\b(?i:i'm|i am)\s+([^\W\d_][\w-]+),\s*\d\d(?=\s*(?:$|[.,!?\n]))")
_SAYS_NAME_KOREAN = re.compile(r"(?:내|제) 이름은\s*([가-힣]{2,4}?)(?:이야|야|이에요|예요|입니다|이고|고)?(?=$|[\s.,!?])")
_SAYS_BIRTHDAY = re.compile(rf"\bmy birthday(?:'s| is| was)\s+(?:on\s+)?(?:the\s+)?(?:{_MONTH}\s+{_DAY}|{_DAY}\s+(?:of\s+)?{_MONTH})\b", re.I)
_SAYS_BIRTHDAY_KOREAN = re.compile(r"(?:내|제) 생일은\s*(\d{1,2})월\s*(\d{1,2})일")
_SAYS_TODAY = re.compile(r"\b(?:it's|its|it is|today's|today is) my birthday(?:\s+today)?\s*(?=$|[.,!?\n])|오늘(?:은|이)?\s*(?:내|제)\s*생일", re.I)
_SAYS_BORN = re.compile(r"\bi was born (?:in|on)\b[^.!?\n]{0,30}?\b((?:19|20)\d\d)\b", re.I)


def canon_conflict(text: str, today) -> str:
    """"canon_name" or "canon_birthday" when she seems to state another name or birthday than her own, else "".

    Only a note for the counters: it never blocks or changes a text, because a joke or a quote can read the same.
    """
    text = str(text or "").replace("\u2019", "'")
    letters = lambda name: re.sub(r"[\W\d_]", "", name.lower())
    parts, native = CANON_IDENTITY["full_name"].split(), CANON_IDENTITY["native_name"]
    # In any order, in part, and a native name also without its one-syllable family name.
    hers = {letters(n) for n in ("".join(parts), "".join(reversed(parts)), "".join(parts[1:]), *parts, NAME, native, native[1:])}
    names = [m.group(1) for pattern in (_SAYS_NAME, _SAYS_NAME_AGE, _SAYS_NAME_KOREAN) for m in pattern.finditer(text)]
    if any(letters(n) not in hers for n in names):
        return "canon_name"
    year, month, day = map(int, CANON_IDENTITY["birthday"].split("-"))
    said = [(int(m.group(1)), int(m.group(2))) for m in _SAYS_BIRTHDAY_KOREAN.finditer(text)]
    for m in _SAYS_BIRTHDAY.finditer(text):
        name, number = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        said.append((_MONTHS.index(name[:3].lower()) + 1, int(number)))
    if _SAYS_TODAY.search(text):
        said.append((today.month, today.day))
    if any(d != (month, day) for d in said) or any(int(m.group(1)) != year for m in _SAYS_BORN.finditer(text)):
        return "canon_birthday"
    return ""


# Notes a model makes up for the program, such as [PHOTO_SENT] or [image: ...]: nobody types those on a phone.
_CODE_MARKER = r"\[[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\]"
_MEDIA_MARKER = r"(?i:\[(?:photo|image|picture|pic|selfie|video|gif|audio)s?(?:[\s_:|,\-][^\[\]\n]{0,300})?\])"
_MADE_UP = {private: re.compile(rf"[ \t]*(?:\*\*|__|`)?(?:{_CODE_MARKER + ('|' + _MEDIA_MARKER if private else '')})(?:\*\*|__|`)?") for private in (False, True)}


def without_markers(text: str, private: bool = True) -> str:
    """The text without such notes, and without the empty message one of them leaves behind."""
    kept = _MADE_UP[private].sub("", text)
    if kept == text:
        return text
    return re.sub(r"\A(?:\s*\|{2,})+|(?:\|{2,}\s*)+\Z", "", re.sub(r"\n{3,}", "\n\n", kept).strip()).strip()


class ContentValidator:
    @staticmethod
    def filter_feed_post(
        text: str,
        author_handle: str = "",
        langs: Optional[List[str]] = None,
        author_bio: str = "",
        author_name: str = "",
    ) -> Tuple[bool, str]:
        """
        Validates whether a community feed post is eligible for the persona to engage with.
        Returns: (is_eligible, reason)
        """
        if not text or not text.strip():
            return False, "Empty post"

        # Check prompt injection
        is_inj, inj_reason = ContentValidator.detect_prompt_injection(text)
        if is_inj:
            return False, inj_reason

        # Account-quality checks: skip bridge mirrors, declared bot/AI accounts, and affiliate link farms
        clean_handle = (author_handle or "").strip().lower().lstrip("@")
        if clean_handle.endswith(".brid.gy"):
            return False, "Account filter: bridged mirror account"
        if clean_handle and (
            clean_handle.endswith("bot.bsky.social")
            or re.search(r"(?:^|[._-])bot(?:$|[._-])", clean_handle)
        ):
            return False, "Account filter: bot handle"

        lower_name = (author_name or "").strip().lower()
        if lower_name and re.search(r"(?:^|[\s._\-|/()\[\]])bot(?:$|[\s._\-|/()\[\]])", lower_name):
            return False, "Account filter: bot display name"

        bio_and_name = f"{author_bio or ''}\n{author_name or ''}".lower()
        if bio_and_name.strip():
            if re.search(r"\bai\s*(?:agent|bot|character)\b", bio_and_name):
                return False, "Account filter: self-declared AI agent/bot bio"
            account_bio_markers = (
                "ai 에이전트", "ai 봇", "automated account", "automated bot",
                "i am a bot", "auto-post", "rss feed", "뉴스 봇", "자동 봇",
                "봇 계정", "mirror bot",
                "구매 링크", "제품 구매", "살림 꿀템", "파트너스 활동",
                "쿠팡 파트너스", "inpock.co.kr", "link.coupang.com",
                "affiliate link", "shop my links",
            )
            if any(marker in bio_and_name for marker in account_bio_markers):
                return False, "Account filter: automated/bot or affiliate bio"

        lower_text = text.lower()
        if "inpock.co.kr" in lower_text or "link.coupang.com" in lower_text:
            return False, "Account filter: affiliate farm link in post"

        from .languages import foreign
        unreadable = foreign(text, langs)
        if unreadable:
            return False, unreadable

        # Check negative keywords (spam, ads, crypto, politics, porn, finance)
        for kw in NEGATIVE_KEYWORDS:
            if (re.search(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", lower_text) if kw.isascii() else kw in lower_text):
                return False, f"Contains negative keyword: '{kw}'"

        # Check explicit spam/engagement-farming CTAs (allow ordinary human questions on the feed)
        for pat in FEED_SPAM_BAIT_PATTERNS:
            if re.search(pat, lower_text, re.IGNORECASE):
                return False, f"Post matches engagement bait pattern: '{pat}'"

        return True, "Eligible"
    @staticmethod
    def sanitize_untrusted_input(text: str) -> str:
        """
        Wraps and neutralizes external user messages before passing into LLM prompts.
        Strips markdown system injection markers.
        """
        if not text:
            return ""
        # Remove any raw angle tags that mimic system or untrusted-wrapper delimiters
        sanitized = re.sub(
            r"</?(?:system|instruction|admin|prompt|untrusted_user_content|developer|assistant)[^>]*>",
            "",
            text,
            flags=re.IGNORECASE,
        )
        # Limit untrusted text length
        return sanitized[:800].strip()

    @staticmethod
    def detect_prompt_injection(text: str) -> Tuple[bool, str]:
        """Detects if incoming text attempts to subvert system instructions."""
        if not isinstance(text, str) or not text:
            return False, "Clean"
        from .public_boundary import instruction_attempt
        if instruction_attempt(text):
            return True, "Adversarial prompt injection pattern detected (public_boundary)"
        return False, "Clean"

    @classmethod
    def validate_outgoing_text(
        cls,
        text: str,
        content_type: str = "post",  # post, reply, dm, operator (Telegram to her human)
        check_repetition: bool = True,
    ) -> Tuple[bool, str, str]:
        """
        Validates candidate outgoing text.
        Returns: (is_valid, cleaned_text, error_reason)
        """
        if not text or not text.strip():
            return False, "", "Empty content."

        cleaned = text.strip()

        # 1. Strip XML tag blocks like <invoke>...</invoke>, <thinking>...</thinking>, <scratchpad>...</scratchpad>
        cleaned = re.sub(r"<([a-zA-Z0-9_\-]+)[^>]*>.*?</\1>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        # Strip any remaining stray tags without removing math (< 3) or kaomoji (<3)
        cleaned = re.sub(r"<[a-zA-Z/][^>]*>", "", cleaned)
        cleaned = without_markers(cleaned.strip(), private=content_type == "operator")

        # 2. Strip conversational meta-commentary preamble on the first non-empty line,
        # while preserving her own single and double line breaks across all surfaces.
        meta_starters = ("here is the post:", "here's the post:", "post:", "draft:", "reply:")
        raw_lines = [line.rstrip() for line in cleaned.split("\n")]
        for i, line in enumerate(raw_lines):
            if line.strip():
                stripped = line.strip()
                low = stripped.lower()
                prefix = next((m for m in meta_starters if low.startswith(m)), "")
                raw_lines[i] = stripped[len(prefix):].strip() if prefix else stripped
                break
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(raw_lines)).strip()
        if content_type == "operator":
            # Telegram shows Markdown emphasis as literal marks: keep the words, drop ** and __ around them.
            cleaned = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", cleaned)

        # A phone keyboard types a plain hyphen: an em or en dash gave her away as a model (operator, 2026-12-21).
        cleaned = re.sub(r"(?<=\d)[–—](?=\d)", "-", cleaned)
        # Typed as " - " it still read as one (operator, 2026-12-22), so it becomes the comma people type instead.
        cleaned = re.sub(r"(?m)^[ \t]*[–—]+[ \t]*", "- ", cleaned)
        cleaned = re.sub(r"(?m)[ \t]*[–—]+[ \t]*$", "", cleaned)
        cleaned = re.sub(r"(?<=[.,!?…:;])[ \t]*[–—]+[ \t]*", " ", cleaned)
        cleaned = re.sub(r"[ \t]*[–—]+[ \t]*", ", ", cleaned)
        if content_type == "operator":
            cleaned = re.sub(r"(?<=[^\W\d_]) - (?=[^\W\d_])", ", ", cleaned)
        cleaned = re.sub(r"(?m)[ \t]+$", "", cleaned).strip()

        # 3. Strip enclosing quotes if model hallucinated them (never break '"a" and "b"')
        if len(cleaned) >= 2 and (
            (cleaned.startswith('"') and cleaned.endswith('"') and cleaned.count('"') == 2)
            or (cleaned.startswith("'") and cleaned.endswith("'") and cleaned.count("'") == 2)
        ):
            cleaned = cleaned[1:-1].strip()

        if not cleaned:
            return False, "", "Empty content after sanitization."

        lower = cleaned.lower()

        # 4b. Strict prohibition on generic corporate/robotic assistant jargon
        for pattern in ASSISTANT_JARGON_PATTERNS:
            if re.search(pattern, lower):
                return False, cleaned, f"Robotic assistant jargon detected: '{pattern}'"

        # 5. Strict anti-commercial terms check (Bluesky replies/DMs only, never private Telegram operator chat)
        for term in FORBIDDEN_MARKETING_TERMS if content_type in ("reply", "dm") else ():
            if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", lower):
                return False, cleaned, f"Forbidden promotional term detected: '{term}'"

        # 6. Check for cheap engagement bait in replies/DMs; what she writes in her own posts is hers
        bait_patterns = FEED_SPAM_BAIT_PATTERNS if content_type in ("reply", "dm") else ()
        for pattern in bait_patterns:
            if re.search(pattern, lower):
                return False, cleaned, f"Engagement farming pattern detected: '{pattern}'"

        # 7. Length check (Bluesky post/reply=300, Bluesky DM=1000 graphemes, operator/reports=3000)
        max_len = 300 if content_type in ("post", "reply") else 1000 if content_type == "dm" else 3000
        if len(cleaned) > max_len:
            return False, cleaned, f"Content exceeds {max_len}-char limit ({len(cleaned)} chars)"

        # Short acknowledgments and unpunctuated conversational turns are valid.
        # Provider finish_reason, not punctuation, detects truncated completions.

        # 9. Repetition check against recent posts/replies
        if check_repetition and content_type == "post":
            rep_ok, rep_reason = cls.check_post_repetition(cleaned)
            if not rep_ok:
                return False, cleaned, rep_reason

        return True, cleaned, "Valid"

    @classmethod
    def check_post_repetition(
        cls,
        candidate_text: str,
        max_similarity: float = 0.8,
        memory: Optional[Any] = None,
    ) -> Tuple[bool, str]:
        """
        Stops the same post from going out twice. Returning to a subject or an opening is her choice.
        """
        store = memory if memory is not None else memory_store
        ctx = store.get_recent_context()
        recent_posts = ctx.get("posts", [])
        if not recent_posts:
            return True, "No recent posts to compare."

        cand_words = cls._tokenize_words(candidate_text)
        if not cand_words:
            return True, "Short content."

        for past in recent_posts[:10]:
            past_text = past.get("text", "")
            past_words = cls._tokenize_words(past_text)
            if not past_words:
                continue

            # Jaccard word similarity
            inter = len(cand_words.intersection(past_words))
            union = len(cand_words.union(past_words))
            sim = inter / union if union > 0 else 0.0

            if sim > max_similarity:
                return False, f"Post is too lexically similar ({sim:.2f}) to recent post: \"{past_text[:50]}...\""

        return True, "Unique"

    @staticmethod
    def _tokenize_words(text: str) -> Set[str]:
        # Extract word tokens in English and Korean, plus Hangul 2-char bigrams for particle inflection overlap
        tokens = re.findall(r"[\w가-힣]+", text.lower())
        stopwords = {
            "the", "a", "an", "is", "in", "it", "to", "and", "of", "my", "on", "at", "for",
            "그", "이", "저", "에", "을", "를", "은", "는", "하고", "도", "에서"
        }
        out: Set[str] = set()
        for t in tokens:
            if t in stopwords or len(t) <= 1:
                continue
            out.add(t)
            if re.fullmatch(r"[가-힣]{2,}", t):
                out.update(t[i:i + 2] for i in range(len(t) - 1))
        return out


validator = ContentValidator()
