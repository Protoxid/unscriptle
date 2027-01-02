"""What she writes to her operator on Telegram, how his messages and orders are read, and how moments make her feel.

Nothing written or read here may reach a public prompt.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from .config import config
from .context_engine import EnvironmentContext, prompt_context_without_mood
from .llm_transport import SPONTANEOUS_INBOUND_MARKER, _encode_review_image_data_url, parse_json_object
from .memory_store import memory_store
from .persona import NAME, worded
from .private_prompts import NOT_A_TOPIC, private_prompt
from .prompts import private as _private_prompts
from .prompts.private import HIS_LETTERS, PHOTO_IS_A_PLAN  # noqa: F401
from .public_writing import _current_age
from .validator import validator, without_markers

_PUBLICATION_WORDS = re.compile(
    r"(?i)\b(post|posts|posting|publish|upload|share|bluesky|bsky|feed|timeline)\b|올려|게시|포스팅|업로드"
)


def _directive_history(history) -> list:
    """The last few Telegram turns, trimmed, so the parser can place follow-ups like 'send it again'."""
    rows = []
    for h in (history or [])[-4:]:
        inbound = str(h.get("inbound") or "")
        is_spontaneous = bool(h.get("spontaneous")) or inbound.strip() == SPONTANEOUS_INBOUND_MARKER
        rows.append({
            **({"spontaneous": True} if is_spontaneous else {"he_said": inbound[:300]}),
            "she_replied": (h.get("reply") or "")[:200],
            "action": (h.get("result") or {}).get("action_type"),
            "success": (h.get("result") or {}).get("success"),
        })
    return rows


def _memories_for(query) -> list:
    """One memory: what he told her and what they agreed first, and her public side only where it fits ``query``.

    Just the memory itself: ids, sources and scores are bookkeeping.
    """
    from .continuity import ContinuityStore
    from .operator_channel import ago
    found = ContinuityStore().context(query, scope="operator", subject="operator", fitting=True)
    try:
        rows = json.loads(found) if isinstance(found, str) else found
    except ValueError:
        return []
    kept = []
    for r in rows or []:
        text = str(r.get("text") or r.get("topic") or r.get("content") or "").strip() if isinstance(r, dict) else ""
        if text:
            kind = "promised, still open" if r.get("collection") == "commitments" else r.get("kind")
            kept.append({k: v for k, v in {"text": text[:400], "kind": kind, "when": ago(r.get("updated_at"))}.items() if v})
    return kept


_EMOJI_PART = "[\U0001F1E6-\U0001FAFF\u2600-\u27BF\u2B50][\ufe0f\U0001F3FB-\U0001F3FF]*"
_EMOJI = re.compile(f"[ \\t]*({_EMOJI_PART}(?:\u200d{_EMOJI_PART})*)")


def _as_ordered(result) -> dict:
    """What she did, for her prompt. Nobody looks at a private photo before it goes out, so its description is only the plan."""
    return {"photo_was_meant_to_show" if k == "photo_shows" else k: v for k, v in (result or {}).items()}


def _sent_a_photo(chat) -> bool:
    return any((row.get("result") or {}).get("photo_was_meant_to_show") for row in chat)


def _foreign_words(text: str, history, message="") -> list:
    """Her words in letters he never writes himself, so probably cannot read. Latin letters are read everywhere."""
    def script(letter):
        return unicodedata.name(letter, "").split(" ")[0]

    his = " ".join([str(r.get("inbound") or "") for r in history if not r.get("spontaneous")
                    and str(r.get("inbound") or "").strip() != SPONTANEOUS_INBOUND_MARKER] + [message])
    reads = {script(c) for c in his if c.isalpha()} | {"LATIN"}
    if len(reads) == 1 and not any(c.isalpha() for c in his):
        return []  # nothing known about what he reads
    return [w for w in re.findall(r"[^\W\d_]+", text) if any(script(c) not in reads for c in w)]


_CLOSING_PERIOD = re.compile(r"(?m)(?<=[^\s.])\.[ \t]*$")  # not the dots of a text that trails off


def _without_her_habits(history) -> list:
    """Past turns for her prompt, so that one way of texting does not feed itself: the model copies what it reads there.

    Her older long replies are cut to their opening, an emoji she used in several replies stays only in the latest, and
    the period that closes a line is left out: every text of hers got one. Capitals are shown as she typed them.
    What she may send is untouched, and so are his messages, the results and the stored conversation.
    """
    shown, seen = [], set()

    def once(match):
        emoji = match.group(1).replace("\ufe0f", "")
        if emoji in seen:
            return ""
        seen.add(emoji)
        return match.group()

    for index, row in reversed(list(enumerate(history))):
        reply = without_markers(row.get("reply") or "")
        if index < len(history) - 1 and len(reply) > 160:
            reply = re.split(r"(?<=[.?!…])\s|\n", reply.strip(), maxsplit=1)[0][:160]
        cleaned = {**row, "reply": _CLOSING_PERIOD.sub("", _EMOJI.sub(once, reply).strip() or reply)}
        if row.get("result"):
            cleaned["result"] = _as_ordered(row["result"])
        if str(cleaned.get("inbound") or "").strip() == SPONTANEOUS_INBOUND_MARKER:
            cleaned.pop("inbound", None)
            cleaned["spontaneous"] = True
        shown.append(cleaned)
    return shown[::-1]


def _clip_fact(value: Any, limit: int) -> str:
    """Collapse whitespace and keep a life fact terse so prose does not leak into chat."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 3)].rstrip() + "..."


def _in_short(moment, *, place=False) -> dict:
    """A moment of her day as she knows it on Telegram. Moments from before ``in_short`` existed keep their activity."""
    short = str(moment.get("in_short") or "").strip()
    activity = short or moment.get("activity")
    kept = {
        "local_time": moment.get("local_time"),
        "location": _clip_fact(moment.get("location"), 80) if (place or not short) and moment.get("location") else None,
        "activity": _clip_fact(activity, 140) if activity else None,
        "did": moment.get("did"),
        "did_not_go_through": moment.get("did_not_go_through"),
    }
    return {k: v for k, v in kept.items() if v}


CHAT_NOW = 4  # exchanges shown word for word
# Like anyone, she may leave a message of his unanswered (operator, 2026-12-21): she writes this word alone, nothing is sent.
NO_REPLY = "NO_REPLY"
LEFT_UNANSWERED = "left_unanswered"
# Or answer when she wants (operator, 2026-12-21): this word and the minutes until she reads it again.
LATER = "LATER"
ANSWER_LATER = "answer_later"
# Or put one emoji on his message, when that says enough: this word and the emoji.
REACT = "REACT"
REACTED = "reacted"
_REACT_FORM = re.compile(rf"[^\w]*{REACT}[\s:]+({_EMOJI_PART}(?:\u200d{_EMOJI_PART})*)[\s.\"'`*]*", re.IGNORECASE)


_LATER_FORM = re.compile(rf"\W*(?:{LATER}|(?i:later))\b[\s:,.\-]*(?:(?i:in)\s+)?(?:(\d{{1,6}}(?:[.,]\d+)?)\s*"
                         r"(?i:(h|hrs?|hours?)|(m|mins?|minutes?))?)?\W*")
# The same with a line of hers to him behind it. Without a number only after a colon or on a line of its own.
_LATER_LINE = re.compile(rf"\W*{LATER}\b(?:[\s:,.\-]*(?:(?i:in)\s+)?(\d{{1,6}}(?:[.,]\d+)?)(?:\s*(?i:(h|hrs?|hours?)|(?:m|mins?|minutes?))\b)?(?!\w)"
                         r"|[ \t]*[:\n])[\s:,.|\-\u2013\u2014]*(\S.*)", re.DOTALL)


def _day_to_tell(facts) -> dict:
    """What she did today, when he would like to hear about her day and she has not written to him yet."""
    if not facts.get("he_would_like_to_hear_about_your_day") or not config.uses_bluesky:
        return {}
    from .context_engine import home_now
    day = memory_store.get_daily_activity_summary(home_now().date())
    return {"your_day": {"posts": [str(p.get("text") or "")[:200] for p in day.get("posts") or []][:5],
                         "replies": [str(r.get("reply_text") or "")[:200] for r in day.get("replies") or []][:5]}}


def _earlier_thoughts(channel) -> dict:
    rows = channel.earlier_thoughts()
    return {"your_earlier_thoughts": rows} if rows else {}


def _why_she_wrote(channel) -> dict:
    """What she had wanted with the message of her own that he is answering now."""
    why = channel.why_she_wrote()
    return {worded("you_had_written_him_because"): why} if why else {}


def _later_minutes(text: str):
    """Her choice to answer later, in any form she may write it: minutes from 5 to 1440, or None for a real reply.

    The bare word counts only in capitals ("later" alone is something she says); with a number either case does.
    """
    found = _LATER_FORM.fullmatch(text.strip())
    if not found or (found.group(1) is None and LATER not in text):
        return None
    return _minutes(found.group(1), found.group(2))


def _minutes(number, hours) -> int:
    if number is None:
        return 60  # she gave no time: she looks again in about an hour
    amount = float(number.replace(",", "."))
    return int(min(1440, max(5, amount * 60 if hours else amount)))


def _later_with_a_line(text: str):
    """(minutes, her line) when she answers later and tells him so now; None for anything else."""
    found = _LATER_LINE.fullmatch(text.strip())
    return (_minutes(found.group(1), found.group(2)), found.group(3).strip()) if found else None


def _chat_now(history) -> tuple:
    """(the chat they are in, what he said before it). A model writes on in the tone of its own earlier messages.

    Word for word she gets only the last few exchanges of this hour, or the last two after a pause, so she knows what he
    answers to. From before that: his words and what she did, not how she put things. Her memory search finds the rest.
    """
    fresh = 0
    for row in reversed(history):
        if re.search(r"hour|day", str(row.get("when") or "")):
            break
        fresh += 1
    keep = min(max(fresh, 2), CHAT_NOW)
    earlier = []
    for row in history[:-keep]:
        if row.get("spontaneous") or str(row.get("inbound") or "").strip() == SPONTANEOUS_INBOUND_MARKER:
            continue
        did = {k: v for k, v in _as_ordered(row.get("result")).items() if k != "told" and v not in (None, "", [])}
        earlier.append({"when": row.get("when"), "he_said": str(row.get("inbound") or "")[:300],
                        **({"he_edited": row["he_edited"]} if row.get("he_edited") else {}), **({"what_you_did": did} if did else {})})
    return _without_her_habits(history[-keep:]), earlier


def _her_habits(history, message=""):
    """(what she keeps saying to him, (her words, his) when her texts are much longer than his)."""
    from .habits import cadence_habits, lengths, worn_phrases
    hers = [r.get("reply") for r in history if r.get("reply")]
    his = [r.get("inbound") for r in history if not r.get("spontaneous") and r.get("inbound") != SPONTANEOUS_INBOUND_MARKER] + [message]
    return worn_phrases(hers, his) + cadence_habits(hers), lengths(hers, his)


def _how_she_closes(history, message="") -> str:
    """Said to her as a fact when only her own texts all close with a period; what she does with it is hers."""
    from .habits import only_hers_close_with_a_period
    hers = [r.get("reply") for r in history if r.get("reply")]
    his = [r.get("inbound") for r in history if not r.get("spontaneous") and r.get("inbound") != SPONTANEOUS_INBOUND_MARKER] + [message]
    return worded(" Your last texts all closed with a period, his did not.") if only_hers_close_with_a_period(hers, his) else ""


def _style_mirrors(history, message="") -> str:
    """Factual observations on bubble shape and capitalization/punctuation asymmetry vs his recent texts."""
    from .habits import formality_asymmetry, monolithic_bubble_streak
    hers = [r.get("reply") for r in history if r.get("reply")]
    his = [r.get("inbound") for r in history if not r.get("spontaneous") and r.get("inbound") != SPONTANEOUS_INBOUND_MARKER] + [message]
    notes = [n for n in (monolithic_bubble_streak(hers, his), formality_asymmetry(hers, his)) if n]
    return "".join(worded(f" Lately you have been ⟦{note}⟧.") for note in notes)


def _reply_fingerprint(text: str) -> str:
    """Case, punctuation and whitespace-insensitive form, to spot a reply repeated word for word."""
    return " ".join(re.findall(r"\w+", (text or "").lower()))


def _private_persona() -> str:
    him = private_prompt("who_he_is", "")
    character = private_prompt("personality", "")
    return "\n".join(part for part in (character, character and NOT_A_TOPIC, _persona_text(), him) if part)


def _persona_text() -> str:
    """How she is with him on the private side: the private persona from the secret, or a neutral default."""
    return private_prompt(
        "private_persona",
        "Be warm when appropriate, candid and able to disagree. "
        "No performance of obedience, devotion, reassurance, or emotional dependency.",
    )


class PrivateWriting:
    """Telegram conversation with her operator, his orders, and how moments make her feel."""

    @staticmethod
    def _private_life_block(told=()) -> str:
        """Her plans with him and older months together (the mind). Private prompts only.

        Earlier moments she already brought up in ``told`` are left out, so they are not offered to her again.
        She gets her own short note of each moment (``in_short``), not the scene, her thoughts or her posts: whatever is
        written out here comes back in her messages, word for word and whatever he wrote about.
        """
        from .her_people import named
        from .life import journal, not_yet_told
        from .mind_state import have_on, mind_store
        from .operator_channel import ago
        store = mind_store()
        data = store.load()
        earlier = [_in_short(e) for e in (data.get("recent_stream") or [])[-8:] if isinstance(e, dict)]
        earlier = not_yet_told(earlier, told, "activity")
        right_now = _in_short({**(data.get("right_now") or {}), "local_time": None}, place=True)
        if right_now.get("activity") and not not_yet_told([right_now], told[-4:], "activity"):
            right_now = {
                **({"location": right_now["location"]} if right_now.get("location") else {}),
                "already_mentioned_to_him": True,
            }
        worn = have_on(data, private=True)
        known = {
            "right_now": right_now,
            "what_you_have_on_if_it_comes_up": worn and _clip_fact(worn["what"], 120),
            "earlier_today": earlier,
            "your_plans": [
                {
                    k: _clip_fact(v, 140) if isinstance(v, str) else v
                    for k, v in p.items()
                    if k != "created_at"
                }
                for p in store.private_plans()
            ],
            "what_you_hope_for_in_your_life": [
                _clip_fact(h["hope"], 120)
                for h in data.get("hopes") or []
                if isinstance(h, dict) and h.get("hope")
            ],
            "questions_you_still_have_from_what_you_read": [
                _clip_fact(q["question"], 140) for q in journal().wondering()
            ] if config.web_search else [],
            "what_you_looked_into_and_found": [
                {
                    "question": _clip_fact(q["question"], 120),
                    "found": _clip_fact(q["found"], 160),
                    "when": ago(q.get("closed_at")),
                    "pages": q.get("pages") or [],
                }
                for q in journal().found_out()[-3:]
            ],
            "people_in_your_life": named(store),
            "places_in_your_life": [
                {
                    "name": _clip_fact(p["name"], 80),
                    "kind": _clip_fact(p.get("kind", ""), 60),
                    "lately": _clip_fact(p.get("lately", ""), 100),
                }
                for p in data.get("places") or []
                if isinstance(p, dict) and p.get("name")
            ],
            "earlier_weeks_with_him": [
                {"period": c.get("period"), "summary": _clip_fact(c.get("summary"), 180)}
                for c in data["operator_chapters"][-2:]
                if isinstance(c, dict)
            ],
        }
        known = {k: v for k, v in known.items() if v}
        return ("PRIVATE CONTEXT (facts only, not lines to recite):\n" + json.dumps(known, ensure_ascii=False) + "\n\n") if known else ""

    def _build_private_system_prompt(self, context: EnvironmentContext) -> str:
        """System prompt for everything she says to her human on Telegram: only what she needs to be herself with him.

        Who she is, where and when, her private life details, what she is doing and planning, his personality text,
        her feelings and the rules. Background (public opinions, day sketches, Bluesky lines, diary) is not laid out
        here; her memory search (``recall_private``) brings it up when his message is about it.
        The public voice and behaviour rules are not included, and nothing here reaches Bluesky.
        """
        ident_prompt = memory_store.format_identity_prompt(public_persona=False)
        persona = _private_persona()
        from .state_manager import state_manager
        feelings = state_manager.feelings_text("private") or "even, nothing in particular"
        told, sense, coming, left_open = [], {}, "", ""
        try:
            from .operator_channel import OperatorChannel
            op = OperatorChannel()
            told = [r.get("reply", "") for r in op.history()]
            sense = op.sense_of_him()
            coming = "; ".join(f"{d['what']} ({d['when']}, {d['day']})" for d in op.his_dates())
            left_open = "; ".join(f"{o['what']} ({o['when']})" for o in op.open_between())
        except Exception as exc:
            print(worded(f"[Private] Chat history for her prompt unavailable: ⟦{type(exc).__name__}⟧"))
        import datetime as dt
        environment = (context.to_private_context() if isinstance(context, EnvironmentContext) else None) or prompt_context_without_mood(context)
        op_tz_name = config.operator_timezone
        if op_tz_name:
            try:
                from zoneinfo import ZoneInfo
                op_now = dt.datetime.now(ZoneInfo(op_tz_name))
                environment += worded(f"\nHis local time right now: ⟦{op_now.strftime('%H:%M (%A)')}⟧")
            except Exception as exc:
                print(worded(f"[Private] His local time unavailable: ⟦{type(exc).__name__}⟧"))
        private_life_details = []
        try:
            from .life import journal
            private_life_details = [f"- {line}" for line in journal().private_lines()]
        except Exception as exc:
            print(f"[Private] Private life details unavailable: {type(exc).__name__}")
        private_details_block = (
            f"PRIVATE LIFE DETAILS (only between the two of you{'; never mention on Bluesky' if config.uses_bluesky else ''}):\n"
            + "\n".join(private_life_details) + "\n\n"
            if private_life_details else ""
        )
        age = _current_age()
        # What stays the same comes first: a provider that reuses the start of a prompt then charges it at a fraction.
        return _private_prompts.private_system_prompt_text(
            ident_prompt=ident_prompt,
            persona=persona,
            age=age,
            uses_bluesky=config.uses_bluesky,
            private_details_block=private_details_block,
            environment=environment,
            life_block=self._private_life_block(told),
            feelings=feelings,
            sense=sense,
            coming=coming,
            left_open=left_open,
        )

    def appraise_operator_message(self, operator_text: str, context) -> tuple[dict[str, float], str]:
        """How his latest Telegram message makes her feel, judged from its content and their history.

        Returns ({emotion: 0..1}, short cause in her words), or ({}, "") when unavailable. Receiving a
        message is not itself a reason to feel better; nothing here can authorize or block an action.
        """
        from .emotions import feeling_name, with_lasts
        from .operator_channel import OperatorChannel, his_today
        self.last_operator_moment, self.last_life_changes, self.last_sense_of_him = None, [], None
        self.last_own_answer = self.last_put_on = None
        instructions = _private_prompts.appraise_operator_instructions()
        op = OperatorChannel()
        payload = {"message": operator_text, "recent_private_conversation": op.history()[-6:],
                   "still_open": [{k: o[k] for k in ("id", "what")} for o in op.open_between()],
                   "his_today": f"{his_today().isoformat()} ({his_today():%A})",
                   "his_dates_you_know": [{k: d[k] for k in ("id", "what", "day")} for d in op.his_dates()],
                   **_why_she_wrote(op), **_earlier_thoughts(op)}
        system = self._build_private_system_prompt(context) + instructions
        for _attempt in range(2):  # only an unusable answer is asked again
            raw, _ = self._call_operator_llm(system, json.dumps(payload, ensure_ascii=False), max_tokens=820, temperature=0.4,
                                             **({"model": config.feelings_model} if config.feelings_model and not _attempt else {}))
            try:
                data = parse_json_object(raw)
                items = list(data["feelings"].items())
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            self.last_sense_of_him = {"sense": data.get("him"), "look_again_minutes": data.get("look_again_minutes"),
                                      "his_dates": data.get("his_dates"), "open_between_you": data.get("open_between_you")}
            own = {key: data.get(key) for key in ("i_think", "i_feel_like", "my_last_texts")}
            self.last_own_answer = {"to": operator_text, **{
                key: said.strip()[:280 if key == "i_think" else 160 if key == "i_feel_like" else 300] for key, said in own.items()
                if isinstance(said, str) and said.strip().lower() not in ("", "null", "none")}}
            now_obj = data.get("now")
            if isinstance(now_obj, dict):
                loc, act = now_obj.get("location"), now_obj.get("activity")
                if isinstance(loc, str) and loc.strip() and isinstance(act, str) and act.strip():
                    self.last_operator_moment = {"location": loc.strip()[:120], "activity": act.strip()[:240]}
            self.last_put_on = data["wearing"] if isinstance(data.get("wearing"), str) else None
            changes = data.get("life_changes")
            self.last_life_changes = changes if isinstance(changes, list) else []  # checked where they are used
            if not items:
                return {}, ""  # she feels nothing new about it, which is an answer
            feelings = {}
            lasts = data.get("lasts_hours") if isinstance(data.get("lasts_hours"), dict) else {}
            lasts = {feeling_name(k): v for k, v in lasts.items() if feeling_name(k)}
            for name, level in items:
                try:
                    if feeling_name(name):
                        feelings[feeling_name(name)] = with_lasts(float(level), lasts.get(feeling_name(name)))
                except (TypeError, ValueError):
                    continue  # one odd value does not discard the others
            if feelings:
                because = data.get("because")
                return feelings, (because.strip()[:120] if isinstance(because, str) else "")
        return {}, ""

    def appraise_moment(self, events: dict, context) -> list[tuple[dict[str, float], str, str]]:
        """What, if anything, she feels about what just happened: what she read, what she did, the world, him.

        She decides herself, in her own words, knowing how she already feels. Returns
        [(feelings, cause, scope)]; feelings about him stay private. Empty when nothing stirs her or on failure.
        """
        from .emotions import feeling_name, with_lasts
        from .public_boundary import public_data
        from .state_manager import state_manager
        about_him = "him" in events
        system = (
            memory_store.format_identity_prompt(public_persona=False)
            # How she relates to him comes from the private persona (secret), never from code.
            + (worded(f"\n\nWITH HIM (private):\n⟦{_private_persona()}⟧") if about_him else "")
            # Outside the private side she only sees the feelings themselves, never what he said to cause them.
            + "\n\nYOUR FEELINGS RIGHT NOW: " + (state_manager.feelings_text("private" if about_him else "public") or "nothing in particular")
            + _private_prompts.appraise_moment_instructions(uses_bluesky=config.uses_bluesky)
        )
        call = self._call_operator_llm if about_him else self._call_llm
        raw, _ = call(system, json.dumps(public_data(events), ensure_ascii=False, default=str),
                      max_tokens=220, temperature=0.4)
        try:
            items = parse_json_object(raw).get("feelings") or []
        except (ValueError, TypeError, AttributeError):
            return []
        grouped: dict[str, tuple[dict[str, object], list[str]]] = {}
        for item in items[:4] if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            name = feeling_name(item.get("feeling"))
            try:
                level = max(0.0, min(1.0, float(item.get("level"))))
            except (TypeError, ValueError):
                continue
            if not name:
                continue
            scope = "private" if item.get("about") == "him" else "public"
            feelings, causes = grouped.setdefault(scope, ({}, []))
            earlier = feelings.get(name, 0.0)
            earlier_level = earlier["level"] if isinstance(earlier, dict) else earlier
            if level >= earlier_level:
                feelings[name] = with_lasts(level, item.get("lasts_hours"))
            because = item.get("because")
            if isinstance(because, str) and because.strip() and because.strip()[:120] not in causes:
                causes.append(because.strip()[:120])
        return [(f, "; ".join(c)[:120], scope) for scope, (f, c) in grouped.items() if f]

    def parse_operator_directive(self, operator_text: str) -> dict[str, Any]:
        """What he orders, if anything. Without a Bluesky account an order for it is talk: she knows she has none, and says so."""
        from .operator_channel import BLUESKY_ACTIONS
        found = self._read_order(operator_text)
        if not config.uses_bluesky and BLUESKY_ACTIONS & {found.get("action_type"), found.get("pending_action")}:
            return {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
        return found

    def _read_order(self, operator_text: str) -> dict[str, Any]:
        """Separate conversation, ambiguity and explicit authorization; never keyword-trigger publishing."""
        quiet = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
        commands = {"/post":"PUBLISH_TEXT_POST", "/photo":"PUBLISH_IMAGE_POST", "/post_image":"PUBLISH_IMAGE_POST",
                    "/private_photo":"SEND_PRIVATE_PHOTO", "/send_photo":"SEND_PRIVATE_PHOTO",
                    "/dms":"ANSWER_DM", "/reply":"BROWSE_AND_REPLY", "/like":"BROWSE_AND_LIKE", "/consolidate":"CONSOLIDATE"}
        commands.update({"/plan": "PLAN_LIFE", "/cancel_plan": "CANCEL_PLAN", "/do": "DO_ON_BLUESKY"})
        if config.web_search:
            commands["/search"] = "LOOK_UP"
        if config.uses_fanvue:
            commands["/fanvue"] = "DO_ON_FANVUE"
        parts=operator_text.strip().split(maxsplit=1)
        if parts and parts[0].lower()=="/checkins":
            mode=parts[1].strip().lower() if len(parts)>1 else ""
            if mode in {"meaningful","daily","off"}:
                return {"is_order":True,"action_type":"SET_CHECKINS","topic_hint":mode}
            return {**quiet,"needs_clarification":True}
        if parts and parts[0].lower()=="/life":
            sub=parts[1].strip().lower() if len(parts)>1 else "status"
            if sub in {"status","undo"}:
                return {"is_order":True,"action_type":"LIFE","topic_hint":sub}
            return {**quiet,"needs_clarification":True}
        if parts and parts[0].lower() in commands:
            return {"is_order":True,"action_type":commands[parts[0].lower()], "topic_hint":parts[1] if len(parts)>1 else ""}
        from .mind_state import mind_store
        from .operator_channel import OperatorChannel, capabilities
        pending = OperatorChannel().pending_request()
        open_plans = {"open_plans": [{k: p.get(k) for k in ("title", "start_date", "end_date")} for p in mind_store().private_plans()]}
        raw, _ = self._call_llm(
            _private_prompts.read_order_system_prompt(web_search=config.web_search, uses_fanvue=config.uses_fanvue),
            json.dumps({"message":operator_text,"pending_request":pending,"capabilities":capabilities(),**open_plans,
                        "recent_private_conversation":_directive_history(OperatorChannel().history())},
                       ensure_ascii=False),max_tokens=300,temperature=0.2,private=True,reasoning_effort="none",
            **({"model_override": config.classifier_model} if config.classifier_model else {}))
        try:
            result=parse_json_object(raw)
            if not isinstance(result,dict):
                return {**quiet,"needs_clarification":True}
            if result.get("mode")=="chat":
                return quiet
            quote=result.get("authorization_quote")
            confidence=result.get("confidence")
            action=result.get("action_type")
            mode=result.get("mode")
            raw_kind=result.get("image_kind")
            image_kind="unspecified" if raw_kind in (None,"","null","none") else str(raw_kind).strip().lower()
            if image_kind not in {"selfie","pov","unspecified"}:
                return {**quiet,"needs_clarification":True}
            raw_photos=result.get("photos")
            try:
                photos_count=max(1,min(int(raw_photos),3)) if raw_photos not in (None,"","null") else 1
            except (TypeError,ValueError):
                photos_count=1
            def _norm_auth(s):
                s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
                return re.sub(r"\s+"," ",s.strip().lower())
            norm_quote=_norm_auth(quote) if isinstance(quote,str) else ""
            norm_operator=_norm_auth(operator_text)
            quote_ok=bool(norm_quote and (quote in operator_text or norm_quote in norm_operator))
            continuing_post=bool(pending and pending.get("action_type")=="PUBLISH_IMAGE_POST")
            if action=="PUBLISH_IMAGE_POST" and not continuing_post and not _PUBLICATION_WORDS.search(operator_text):
                # Without an explicit publication word, pictures go to him privately, never to Bluesky.
                action="SEND_PRIVATE_PHOTO"
            valid=(action in set(commands.values()) and type(confidence) in (int,float) and .85<=confidence<=1
                   and quote_ok)
            raw_pid=result.get("pending_id")
            pid_matches=bool(pending and (raw_pid in (None,"","null") or str(raw_pid)==str(pending["id"])))
            if valid and pending and action==pending["action_type"] and pid_matches and (
                mode=="continue" or mode=="execute"
            ):
                eff_photos = photos_count if photos_count > 1 else pending.get("photos", 1)
                return {"is_order":True,"action_type":action,"topic_hint":pending["request"]+"\nOperator clarification: "+operator_text,
                        "continued_request_id":pending["id"],"image_kind":image_kind if image_kind!="unspecified" else pending.get("image_kind","unspecified"),
                        "photos":eff_photos}
            if valid and len(norm_quote)>=4 and mode in {"execute","clarify"}:
                return {"is_order":True,"action_type":action,"topic_hint":operator_text,"image_kind":image_kind,"photos":photos_count}
            if mode in {"clarify","execute","continue"} and action in set(commands.values()) and quote_ok:
                return {**quiet,"needs_clarification":True,"pending_action":action,"image_kind":image_kind,"photos":photos_count}
        except (ValueError,TypeError):
            pass
        return {**quiet,"needs_clarification":True}

    def generate_operator_reply(self, operator_text, context, directive=None, read_before=None):
        from .memory_index import recall_private
        from .operator_channel import OperatorChannel, ago, capabilities
        from .voice import PRIVATE_TEXTING_VOICE
        directive = directive or {}
        is_operational = bool(directive.get("is_order") or directive.get("needs_clarification"))
        history = OperatorChannel().history()
        chat, earlier = _chat_now(history)
        prompt = {
            "message": operator_text,
            "recent_private_conversation": chat,
            **({"earlier_he_told_you": earlier} if earlier else {}),
            "private_memory": _memories_for(operator_text),
        }
        if is_operational:
            prompt["request"] = directive
            prompt["capabilities"] = capabilities()
        if history and history[-1].get("when"):
            prompt["last_message_was"] = history[-1]["when"]
        if read_before and ago(read_before):
            told = history[-1].get("reply") if history and history[-1].get("you_put_off_answering") else ""
            prompt["you_read_it_before"] = f"{ago(read_before)}, and chose to answer later" + (
                worded(f"; all you wrote him then was: ⟦{told}⟧") if told else "")
        system = self._build_private_system_prompt(context)
        if not directive.get("is_order"):
            remembered = recall_private(operator_text, shown=system + json.dumps(prompt, ensure_ascii=False))
            if remembered:
                prompt["remembered_from_before"] = remembered
        worn, longer = _her_habits(history, operator_text)
        if worn:
            prompt["you_keep_saying"] = worn
        own = getattr(self, "last_own_answer", None) or {}
        own = own if own.get("to") == operator_text else {}  # what she thought about another message says nothing about this one
        prompt.update(_why_she_wrote(OperatorChannel()))
        if own.get("i_think"):
            prompt["what_you_think"] = own["i_think"]
        if own.get("i_feel_like"):
            prompt["what_you_feel_like"] = own["i_feel_like"]
        # Last in the prompt on purpose: a long history otherwise sets the style.
        prompt["now"] = (
            worded("Answer his latest message with what you would really type to him right now.")
            + (worded(f" Your last texts ran to about ⟦{longer[0]}⟧ words, his to ⟦{longer[1]}⟧.") if longer else "")
            + _how_she_closes(history, operator_text)
            + _style_mirrors(history, operator_text)
            + (worded(f" What you noticed about your own last texts to him: ⟦{own['my_last_texts']}⟧") if own.get("my_last_texts") else "")
        )
        op_instructions = (
            _private_prompts.operational_instructions(uses_bluesky=config.uses_bluesky)
            if is_operational
            else _private_prompts.chat_no_action_instructions(uses_bluesky=config.uses_bluesky)
        )
        instructions = _private_prompts.reply_instructions(
            private_texting_voice=PRIVATE_TEXTING_VOICE,
            has_own_view=bool(own.get("i_think") or own.get("i_feel_like")),
            has_remembered=bool(prompt.get("remembered_from_before")),
            has_worn=bool(worn),
            op_clause=op_instructions,
            mentions_photo_plan="photo_was_meant_to_show" in json.dumps([chat, earlier], ensure_ascii=False),
            is_operational=is_operational,
            no_reply_token=NO_REPLY,
            later_token=LATER,
            react_token=REACT,
            operator_language=config.operator_language,
        )
        system += "\n" + instructions
        previous={_reply_fingerprint(r.get("reply","")) for r in history} - {""}
        for attempt in range(2):
            text,model=self._call_operator_llm(
                system,json.dumps(prompt,ensure_ascii=False),max_tokens=350,temperature=0.9,chat=True,
                reasoning_effort=config.chat_effort,
            )
            if not text:
                break
            if re.fullmatch(rf"\W*{NO_REPLY}\W*", text.strip(), re.IGNORECASE):
                return "",LEFT_UNANSWERED
            minutes = _later_minutes(text)
            if minutes is not None:
                self.answer_later_minutes = minutes
                return "",ANSWER_LATER
            put_off = _later_with_a_line(text)
            if put_off:
                self.answer_later_minutes, text = put_off
                model = ANSWER_LATER
            only_emoji = _REACT_FORM.fullmatch(text.strip())
            if only_emoji:
                emoji = only_emoji.group(1).replace("\ufe0f", "")
                return (emoji,model) if is_operational else (emoji,REACTED)
            words = without_markers(text.strip())
            marked = words != text.strip()  # a note for the program that she made up: it says a photo is there
            if marked and not words and directive.get("is_order"):
                return "",LEFT_UNANSWERED  # what he asked for goes ahead without words
            ok,clean,_=validator.validate_outgoing_text(text,content_type="operator",check_repetition=False)
            if marked and not words and not put_off and attempt == 0:
                clean = text.strip()  # nothing to send: she writes it again, below
            elif not (ok and clean):
                if put_off:
                    return "",ANSWER_LATER  # the line may not go out, but her choice of when to answer stands
                break
            if attempt == 1:
                return clean,model
            foreign = _foreign_words(clean, history, operator_text)
            # One more try, with what is wrong made explicit.
            if _reply_fingerprint(clean) in previous:
                system += f"\nYour draft repeated an earlier reply word for word ({clean!r}). Write a different reply."
            elif foreign:
                system += worded(f"\nYour draft was ⟦{clean!r}⟧. He can't read ⟦{', '.join(foreign)}⟧: say it in letters he can read.")
            elif not directive.get("is_order") and (marked or _sent_a_photo(chat) and self._promises_a_photo(clean)):
                system += (worded(f"\nYour draft was ⟦{clean!r}⟧. It sounds as if a photo is coming, but none is being made, and he would wait "
                           "for nothing. Write it without that; if he wants another one, he can ask you for it."))
            else:
                return clean,model
        return "","failed"

    def _promises_a_photo(self, text: str) -> bool:
        """Whether he would now wait for a photo. Unclear answers count as no, so a failed check never holds back her reply."""
        raw, _ = self._call_llm(
            _private_prompts.PROMISES_PHOTO_SYSTEM_PROMPT,
            json.dumps({"message": text}, ensure_ascii=False), max_tokens=60, temperature=0, private=True,
            reasoning_effort="none",
            **({"model_override": config.classifier_model} if config.classifier_model else {}))
        try:
            return parse_json_object(raw).get("promises") is True
        except (ValueError, TypeError, AttributeError):
            return False

    def write_life_plan(self, request: str, context, plans: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Turn his order into a plan for her own life (private model). None when no usable plan comes back."""
        import datetime as dt

        from .context_engine import home_now
        from .life import journal
        from .operator_channel import OperatorChannel
        today = home_now().date()
        raw, _ = self._call_operator_llm(
            self._build_private_system_prompt(context) + _private_prompts.LIFE_PLAN_TASK_PROMPT,
            json.dumps({"order": request, "today": f"{today.isoformat()} ({today.strftime('%A')})",
                        "now": prompt_context_without_mood(context),
                        "your_plans": plans, "your_life": journal().snapshot(context.date_display),
                        "recent_private_conversation": OperatorChannel().history()[-4:]}, ensure_ascii=False),
            max_tokens=900, temperature=0.9)
        try:
            plan = parse_json_object(raw)
            start, end = (dt.date.fromisoformat(str(plan[k])) for k in ("start_date", "end_date"))
            steps = [s for s in plan["public_steps"] if isinstance(s, dict) and str(s.get("what") or "").strip()]
            if not str(plan.get("title") or "").strip() or not steps or end < start or end < today:
                return None
        except (ValueError, TypeError, KeyError, AttributeError):
            return None
        return {**plan, "public_steps": steps}

    def pick_plan(self, request: str, plans: list[dict[str, Any]]) -> str | None:
        """Which open plan he means, as an exact id; None when it is unclear."""
        raw, _ = self._call_operator_llm(
            _private_prompts.PICK_PLAN_SYSTEM_PROMPT,
            json.dumps({"his_words": request, "plans": [{k: p.get(k) for k in ("id", "title", "place", "start_date", "end_date", "private_notes")}
                                                        for p in plans]}, ensure_ascii=False), max_tokens=80, temperature=0.0)
        try:
            chosen = parse_json_object(raw).get("plan_id")
        except (ValueError, TypeError, AttributeError):
            return None
        return chosen if chosen in {p["id"] for p in plans} else None

    def describe_operator_photo(self, image_bytes: bytes, caption: str = "") -> str:
        """What a photo he sent on Telegram shows, in a few plain sentences ("" when it cannot be seen).

        Only a vision model can do this (the Telegram text model cannot see images), and only that model is
        tried: a text-only fallback would invent what is in the picture.
        """
        from .model_catalog import catalog
        known = catalog.get(config.vision_model)
        if known and known.get("sees") is False:
            return ""
        content = [
            {"type": "text", "text": json.dumps({"his_caption": caption or None}, ensure_ascii=False)},
            {"type": "image_url", "image_url": {"url": _encode_review_image_data_url(image_bytes)}},
        ]
        raw, _ = self._call_llm(
            _private_prompts.describe_operator_photo_prompt(NAME),
            content, max_tokens=200, model_override=config.vision_model, temperature=0.2, private=True,
        )
        try:
            description = parse_json_object(raw).get("description")
        except (ValueError, AttributeError):
            return ""
        return description.strip()[:500] if isinstance(description, str) else ""

    def what_to_look_up(self, request: str) -> list[str]:
        """The web searches (or links) that answer what he asked, in her choice of words. Empty when none is needed or on failure."""
        from .operator_channel import OperatorChannel
        raw, _ = self._call_operator_llm(
            _private_prompts.WHAT_TO_LOOK_UP_PROMPT,
            json.dumps({"request": request, "recent": _directive_history(OperatorChannel().history())}, ensure_ascii=False),
            max_tokens=200, temperature=0.2)
        try:
            wanted = parse_json_object(raw)["look_up"]
        except (ValueError, TypeError, KeyError):
            return []
        return [" ".join(q.split())[:300] for q in wanted if isinstance(q, str) and q.strip()][:3] if isinstance(wanted, list) else []

    def tell_what_she_found(self, request: str, found: list[dict[str, Any]], context) -> str:
        """Her answer to him from the pages she found; "" when generation fails."""
        from .operator_channel import OperatorChannel
        from .public_boundary import public_data
        from .voice import PRIVATE_TEXTING_VOICE
        text, _ = self._call_operator_llm(
            self._build_private_system_prompt(context)
            + _private_prompts.tell_what_she_found_prompt(
                private_texting_voice=PRIVATE_TEXTING_VOICE,
                operator_language=config.operator_language,
            ),
            json.dumps({"request": request, "found": public_data([{k: s.get(k) for k in ("url", "title")} | {"text": s["text"][:2500]} for s in found]),
                        "recent_private_conversation": _chat_now(OperatorChannel().history())[0]}, ensure_ascii=False),
            max_tokens=700, temperature=0.9)
        ok, clean, _ = validator.validate_outgoing_text(text, content_type="operator", check_repetition=False) if text else (False, "", "")
        return clean if ok and clean else ""

    def generate_operator_note(self, facts: str, context, must_include=()) -> str:
        """Her own words, from the private side, telling him how an action he ordered went.

        ``facts`` is the exact outcome; the note may not change or embellish it. Returns "" when
        generation fails or drops a required detail (such as a link), so the caller can fall back.
        """
        from .voice import PRIVATE_TEXTING_VOICE
        required = [m for m in must_include if m]
        instructions = _private_prompts.operator_note_instructions(
            required=required,
            private_texting_voice=PRIVATE_TEXTING_VOICE,
            operator_language=config.operator_language,
        )
        from .operator_channel import OperatorChannel
        recent = _chat_now(OperatorChannel().history())[0]
        text, _ = self._call_operator_llm(
            self._build_private_system_prompt(context) + "\n" + instructions,
            json.dumps({"facts": facts, "recent_private_conversation": recent}, ensure_ascii=False),
            max_tokens=160,
            temperature=0.9,
        )
        if not text:
            return ""
        ok, clean, _ = validator.validate_outgoing_text(text, content_type="operator", check_repetition=False)
        if not (ok and clean) or any(m not in clean for m in required):
            return ""
        return clean

    def think_of_him(self, context, moment: dict[str, Any], impulse: str, facts: dict[str, Any],
                     *, just_did: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        """Her train of thought from this moment to him: {"thoughts", "want"}; None when no usable answer comes back.

        The writer used to get only the scene and what made her think of him, so her messages described the scene. Here she
        thinks with their conversation in view and settles what she wants with a message. "" means nothing, and that is as good.
        """
        from .operator_channel import OperatorChannel
        channel = OperatorChannel()
        chat, earlier = _chat_now(channel.history())
        his_last = next((str(r["inbound"]) for r in reversed(chat) if r.get("inbound")), "")
        system = (
            self._build_private_system_prompt(context)
            + _private_prompts.THINK_OF_HIM_PREAMBLE
            + (_private_prompts.THINK_OF_HIM_DAY_HINT if facts.get("he_would_like_to_hear_about_your_day") else "")
            + _private_prompts.THINK_OF_HIM_JSON
        )
        payload = json.dumps({
            "moment": {**_in_short(moment, place=True), **({"you_were_thinking": moment["inner_thought"]} if moment.get("inner_thought") else {})},
            "came_to_mind": impulse or None,
            **({"just_did_on_bluesky": just_did} if just_did else {}),
            **_day_to_tell(facts),
            "between_you": {k: facts.get(k) for k in ("hours_since_he_wrote", "hours_since_you_wrote_him", "your_messages_he_has_not_answered",
                                                       "you_wrote_him_today")},
            "recent_private_conversation": chat,
            **({"earlier_he_told_you": earlier} if earlier else {}),
            **_earlier_thoughts(channel),
            "private_memory": _memories_for(" ".join((str(impulse or ""), str(moment.get("activity") or ""), his_last, *(o["what"] for o in channel.open_between())))),
        }, ensure_ascii=False)
        for _attempt in range(2):  # only an unusable answer is asked again
            raw, _ = self._call_operator_llm(system, payload, max_tokens=900, temperature=0.9)
            try:
                data = parse_json_object(raw)
                thoughts = [t.strip() for t in data["thoughts"] if isinstance(t, str) and t.strip()] if isinstance(data["thoughts"], list) else []
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            if thoughts:
                want = data.get("want")
                want = want.strip() if isinstance(want, str) else ""
                return {"thoughts": thoughts, "want": "" if want.lower() in ("null", "none") else want}
        return None

    def draft_outreach(self, context, moment: dict[str, Any], impulse: str, facts: dict[str, Any],
                       *, just_did: list[dict[str, Any]] | None = None, want: str = "") -> dict[str, Any] | None:
        """The message to him that her thinking led to (``want``), or None when she leaves it after all."""
        from .operator_channel import OperatorChannel
        from .voice import PRIVATE_TEXTING_VOICE
        can_photo = bool(facts.get("can_send_him_photo"))
        history = OperatorChannel().history()
        chat, earlier = _chat_now(history)
        worn, _ = _her_habits(history)
        instructions = _private_prompts.draft_outreach_instructions(
            private_texting_voice=PRIVATE_TEXTING_VOICE,
            operator_language=config.operator_language,
            hear_about_day=bool(facts.get("he_would_like_to_hear_about_your_day")),
            uses_bluesky=config.uses_bluesky,
            has_worn=bool(worn),
            can_photo=can_photo,
            mentions_photo_plan="photo_was_meant_to_show" in json.dumps([chat, earlier], ensure_ascii=False),
        )
        raw, _ = self._call_operator_llm(
            self._build_private_system_prompt(context) + instructions,
            json.dumps({
                "chat_turn_prompt": (
                    worded(
                        "This is a moment of your own (he has not just written). "
                        + (f"What you want with writing to him now: ⟦{want}⟧ " if want else "")
                        + "Write him if you feel like it, or output SKIP."
                    )
                    + _how_she_closes(history)
                    + _style_mirrors(history)
                ),
                **({"you_keep_saying": worn} if worn else {}),
                **({"just_did_on_bluesky": just_did} if just_did else {}),
                **_day_to_tell(facts),
                "between_you": {k: facts.get(k) for k in ("hours_since_he_wrote", "hours_since_you_wrote_him", "your_messages_he_has_not_answered")},
                "recent_private_conversation": chat,
                **({"earlier_he_told_you": earlier} if earlier else {}),
                "private_memory": _memories_for(
                    want or " ".join(str(v) for v in (moment.get("location"), moment.get("activity"), impulse) if v)
                ),
            }, ensure_ascii=False),
            max_tokens=320, temperature=0.9, chat=True, reasoning_effort=config.chat_effort)
        return self._read_outreach(raw, history, can_photo)[0]

    @staticmethod
    def _read_outreach(raw, recent_history, can_photo) -> tuple[dict[str, Any] | None, str]:
        """Validate her answer about writing to him (raw text or legacy JSON). (None, reason) when nothing should be sent."""
        if not raw or not isinstance(raw, str):
            return None, "unavailable"
        text = raw.strip()
        if not text:
            return None, "unavailable"
        wants_photo = False
        image_kind = "selfie"
        photo_idea = ""
        message: str | None = None
        if text.startswith("{") or text.startswith("```"):
            try:
                data = parse_json_object(text)
            except (ValueError, TypeError):
                return None, "invalid"
            if not isinstance(data, dict):
                return None, "invalid"
            if data.get("send") is False:
                return None, "declined"
            if data.get("send") is not True:
                return None, "invalid"
            message = data.get("message")
            if not isinstance(message, str) or not message.strip():
                return None, "invalid"
            wants_photo = bool(can_photo and data.get("photo") is True)
            raw_kind = str(data.get("image_kind") or "selfie").strip().lower()
            image_kind = raw_kind if raw_kind in {"selfie", "pov"} else "selfie"
            photo_idea = str(data.get("photo_idea") or "").strip()[:300] if wants_photo else ""
        else:
            bare = re.sub(r"^[\W_]+|[\W_]+$", "", text)  # quotes, bold or brackets around her answer
            if re.match(r"SKIP\b", bare) or re.search(r"\n\W*SKIP$", bare) or re.fullmatch(
                r"(?i)(?:(?:skip|none|no|nothing|pass|스킵|패스|없음|안\s*보냄|보내지\s*않음)\.?|"
                r"(?:skip|pass|스킵|패스)\s*(?:—|--|-|:|\().*)",
                bare,
            ):
                return None, "declined"
            photo_matches = list(re.finditer(r"(?i)\[photo:\s*([^|\]:\n-]+?)\s*(?:\||-|:)\s*([^\]]*?)\]", text))
            if photo_matches:
                if can_photo:
                    raw_kind = photo_matches[0].group(1).strip().lower()
                    image_kind = "pov" if "pov" in raw_kind else "selfie"
                    photo_idea = photo_matches[0].group(2).strip()[:300]
                    wants_photo = True
                text = re.sub(r"(?i)\s*\[photo:[^\]]*\]\s*", "\n", text).strip()
            message = text
            if not message:
                return None, "invalid"
        ok, clean, _ = validator.validate_outgoing_text(message, content_type="operator", check_repetition=False)
        if not (ok and clean):
            return None, "invalid"
        previous = {_reply_fingerprint(r.get("reply", "")) for r in (recent_history or [])} - {""}
        if _reply_fingerprint(clean) in previous:
            return None, "repeated"
        return {
            "message": clean,
            "photo": wants_photo,
            "image_kind": image_kind,
            "photo_idea": photo_idea,
        }, "proposed"

    def generate_daily_report(
        self,
        summary_data: dict[str, Any],
        context: EnvironmentContext,
        is_catchup: bool = False,
    ) -> tuple[str, str]:
        """
        Generates an authentic, in-character end-of-day message to her human
        summarizing what she posted, replied to, liked, and observed that day.
        """
        date_str = summary_data.get("date", "")
        posts = summary_data.get("posts", [])
        replies = summary_data.get("replies", [])
        likes_count = summary_data.get("likes_count", 0)
        dms_count = summary_data.get("dms_count", 0)
        posts_count = summary_data.get("posts_count", len(posts))
        replies_count = summary_data.get("replies_count", len(replies))

        post_desc = "; ".join(f'"{p.get("text", "")[:70]}"' for p in posts[:3]) if posts else "none published today"
        reply_desc = "; ".join(f'"{r.get("reply_text", "")[:70]}"' for r in replies[:3]) if replies else "none made today"

        from .voice import PRIVATE_TEXTING_VOICE
        sys_prompt = self._build_private_system_prompt(context)
        user_prompt = _private_prompts.daily_report_user_prompt(
            date_str=date_str,
            is_catchup=is_catchup,
            private_texting_voice=PRIVATE_TEXTING_VOICE,
            operator_language=config.operator_language,
            posts_count=posts_count,
            post_desc=post_desc,
            replies_count=replies_count,
            reply_desc=reply_desc,
            likes_count=likes_count,
            dms_count=dms_count,
        )

        text, model = self._call_operator_llm(sys_prompt, user_prompt, max_tokens=350, temperature=0.9)
        if text:
            ok, clean, _ = validator.validate_outgoing_text(text, content_type="operator", check_repetition=False)
            if ok and clean:
                return clean, model

        return "", "failed"
