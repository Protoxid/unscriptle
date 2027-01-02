"""Her fictional everyday life: open-ended choices, ongoing threads, and a log of what happened.

The persona starts with a blank life slate (only her name, birthday/age, appearance, and bond with her
creator are authored). Everything else — where she lives, her past, work, money, family, friends,
hobbies, routines, pets, tastes, and small details — is hers to choose, change, and remember.
"""
from __future__ import annotations

import datetime as dt
import re
import uuid
from pathlib import Path

from .storage import file_lock, read_json, write_json

# Core parts of her life she can change herself, and the identity_memory.json key each replaces.
LIFE_FACTS = {
    "work": "current_vocation",
    "home": "residence",
    "money": "financial_reality",
    "family": "family",
    "friends": "friends",
    "education": "education",
    "past": "past_career",
}
# Immutable core attributes that can never be overwritten by life changes.
PROTECTED_KEYS = {
    "name", "full_name", "native_name", "handle", "birthday", "birth_date", "age", "age_stated", "age_visual",
    "creator", "creator_relationship", "disclosures", "voice_rules",
}

MAX_THREADS = 30  # keeps the prompt affordable; the one that has not moved for longest goes first
MAX_LOG = 200
MAX_NOTES = 12
NOTE_DAYS = 7
MAX_DAYS = 30
MAX_MOMENTS_PER_DAY = 10
MAX_DETAILS = 60  # shown in a prompt; all of them are kept
MAX_CHANGES_LOG = 200
MAX_CHANGES_AT_ONCE = 20
# Earlier notes echo scenes and props the old prompts prescribed. They stay stored but are not shown to her again.
NOTES_FROM = "2026-12-15"

_PHASE_ORDER = {
    "dawn": 0, "morning": 1, "midday": 2, "afternoon": 3,
    "evening": 4, "night": 5, "deep_night": 6,
}


def _without_times(day):
    """A day as she reads it: when in her day, not the clock time kept for a fresh start."""
    if not isinstance(day, dict) or not isinstance(day.get("moments"), list):
        return day
    return {**day, "moments": [{k: v for k, v in m.items() if k != "at"} if isinstance(m, dict) else m for m in day["moments"]]}


def _annotate_day_for_phase(day: dict, phase: str) -> dict:
    """Tag daily sketch moments as earlier/now vs later_today without mutating stored state."""
    if not isinstance(day, dict) or not day or phase not in _PHASE_ORDER:
        return day
    moments = day.get("moments")
    if not isinstance(moments, list):
        return day
    cur_idx = _PHASE_ORDER[phase]
    annotated = []
    for m in moments:
        if not isinstance(m, dict):
            continue
        when = str(m.get("when", "")).lower()
        matched_idx = None
        for p_name, idx in _PHASE_ORDER.items():
            if p_name.replace("_", " ") in when or p_name in when:
                matched_idx = idx
                break
        if matched_idx is None:
            if any(w in when for w in ("lunch", "noon")):
                matched_idx = _PHASE_ORDER["midday"]
            elif any(w in when for w in ("late", "bed", "midnight")):
                matched_idx = _PHASE_ORDER["night"]
        copy_m = dict(m)
        if matched_idx is not None:
            copy_m["timing"] = "earlier_or_now" if matched_idx <= cur_idx else "later_today"
        annotated.append(copy_m)
    return {**day, "moments": annotated}


_WORD = re.compile(r"[a-z]{3,}|[가-힣]{2,}")
_COMMON = set(["the", "and", "her", "she", "for", "with", "that", "this", "from", "was", "were", "has", "had", "have", "not", "but", "you", "your", "are", "out", "into", "then", "than", "just", "its", "it's", "about", "after", "before", "again", "over", "some", "more", "most", "very", "been", "while", "still", "today", "morning", "afternoon", "evening", "night", "day", "time", "went", "goes", "going", "gets", "got"])


def not_yet_told(items, told_texts, key):
    """Items she has not already brought up in ``told_texts`` (two shared content words count as the same thing)."""
    words = lambda text: {w.rstrip("s") for w in _WORD.findall(str(text or "").lower()) if w not in _COMMON}
    told = words(" ".join(str(t or "") for t in told_texts))
    return [i for i in items if isinstance(i, dict) and len(words(i.get(key)) & told) < 2]


def fresh_threads(threads, date, limit=3):
    """Her threads with recent notes; keeps the latest post-NOTES_FROM note so ongoing threads are never forgotten."""
    try:
        since = max(NOTES_FROM, (dt.date.fromisoformat(date) - dt.timedelta(days=NOTE_DAYS)).isoformat())
    except ValueError:
        since = NOTES_FROM
    out = []
    for t in threads:
        post_cut = [n for n in t.get("notes", []) if str(n)[:10] >= NOTES_FROM]
        recent = [n for n in post_cut if str(n)[:10] >= since][-limit:]
        if not recent and post_cut:
            recent = [post_cut[-1]]
        out.append({"id": t["id"], "about": t["about"], "recent": recent})
    return out


def _plain(value, longest: int, shortest: int = 4) -> str:
    """Her own short text, or "" when it is unusable: too short or long, a link, or an attempt to instruct her."""
    from .public_boundary import instruction_attempt
    text = " ".join(value.split()).rstrip(".") if isinstance(value, str) else ""
    return text if shortest <= len(text) <= longest and "://" not in text and not instruction_attempt(text) else ""


QUESTIONS_OPEN, QUESTIONS_KEPT = 4, 8
QUESTION_LASTS = dt.timedelta(days=14)


def _questions(data: dict) -> list:
    rows = data.get("questions")
    return [q for q in rows if isinstance(q, dict) and q.get("id") and q.get("question")] if isinstance(rows, list) else []


def _detail_slug(what: str) -> str:
    """Normalize a custom life detail label to a compact key."""
    return re.sub(r"[^a-z0-9가-힣]+", "_", what.strip().lower()).strip("_")[:40]


def _refusal(row) -> str:
    """Why a proposed life change cannot be used (a counter in ``diagnostics``), or ""."""
    from .public_boundary import instruction_attempt
    if not isinstance(row, dict):
        return "life_not_an_object"
    label = _plain(row.get("what"), 60, shortest=2)
    if not label:
        return "life_bad_what"
    if label.lower() in PROTECTED_KEYS or _detail_slug(label) in PROTECTED_KEYS:
        return "life_protected"
    if row.get("remove") not in (None, True, False):
        return "life_bad_remove"
    if row.get("remove"):
        return ""
    now = " ".join(row["now"].split()).rstrip(".") if isinstance(row.get("now"), str) else ""
    if not now:
        return "life_bad_now"
    if len(now) > 400:
        return "life_too_long"
    return "life_link" if "://" in now else "life_instruction" if instruction_attempt(now) else ""


def checked_changes(rows) -> list:
    """The usable life changes a model proposed, as {what, now, private, remove}. The others are counted, never logged."""
    from . import diagnostics
    rows, out = rows if isinstance(rows, list) else [], []
    if len(rows) > MAX_CHANGES_AT_ONCE:
        diagnostics.count("life_too_many", len(rows) - MAX_CHANGES_AT_ONCE)
    for row in rows[:MAX_CHANGES_AT_ONCE]:
        refused = _refusal(row)
        if refused:
            diagnostics.count(refused)
            print(f"[Life] A proposed change was not usable ({refused[5:]}).")
            continue
        private = row.get("private")
        if private not in (None, True, False):  # unclear: the safe reading
            diagnostics.count("life_bad_private")
            private = True
        out.append({"what": row["what"], "now": row.get("now"), "private": bool(private), "remove": bool(row.get("remove"))})
    return out


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _move_threads(data: dict, date: str, notes) -> None:
    """Apply what moved in her life: a note on a thread, a new thread of her own, or one that is over.

    Each change is also logged with its time (``thread_log``), so a fresh start from a moment can undo it.
    """
    threads = data["threads"]
    log = [e for e in data.get("thread_log") or [] if isinstance(e, dict)]
    for n in notes if isinstance(notes, list) else []:
        if not isinstance(n, dict):
            continue
        note = n["note"].strip()[:200] if isinstance(n.get("note"), str) else ""
        thread = next((t for t in threads if isinstance(n.get("id"), str) and t["id"] == n["id"]), None)
        about = _plain(n.get("about"), 160)
        if thread is None:
            if n.get("id") is not None or not about or n.get("over") is True or any(t["about"].lower() == about.lower() for t in threads):
                continue
            base = re.sub(r"[^a-z0-9가-힣]+", "_", about.lower()).strip("_")[:24] or "thread"
            taken = {t["id"] for t in threads} | set()
            thread_id = next(i for i in [base] + [f"{base}_{k}" for k in range(2, 99)] if i not in taken)
            thread = {"id": thread_id, "about": about, "notes": [], "hers": True, "since": date}
            threads.append(thread)
            log.append({"at": _utc_now(), "thread": thread_id, "new": True})
        elif n.get("over") is True:
            threads.remove(thread)
            data["old_threads"] = ((data.get("old_threads") or []) + [{**thread, "over": date}])[-60:]
            log.append({"at": _utc_now(), "thread": thread["id"], "ended": True})
            continue
        elif about:
            thread.update(about=about, hers=True)
        if note:
            thread["notes"] = (thread.get("notes") or []) + [f"{date}: {note}"]
            thread["notes"] = thread["notes"][-MAX_NOTES:]
            log.append({"at": _utc_now(), "thread": thread["id"], "note": f"{date}: {note}"})
    data["thread_log"] = log[-300:]
    while len(threads) > MAX_THREADS:
        threads.remove(min(threads, key=lambda t: max([str(x)[:10] for x in t.get("notes") or []] + [t.get("since", "")])))


def _trimmed_changes(rows: list) -> list:
    """The latest changes. What is true now of each core part of her life stays, however long ago she decided it,
    together with the one before it (what it was like earlier, and what an undo goes back to)."""
    if len(rows) <= MAX_CHANGES_LOG:
        return rows
    kept, seen = [], {}
    for row in reversed(rows):
        what = row.get("what") if isinstance(row, dict) and not row.get("detail") else None
        if what in LIFE_FACTS and seen.get(what, 0) < 2:
            seen[what] = seen.get(what, 0) + 1
            kept.append(row)
    room = MAX_CHANGES_LOG - len(kept)
    others = [row for row in rows if not any(row is k for k in kept)][-room:]
    wanted = {id(row) for row in kept + others}
    return [row for row in rows if id(row) in wanted]


def _change_detail(bucket: dict, label: str, now: str, date: str, remove: bool):
    """Set or remove one open-ended detail. Returns the entry for the change log, or None when nothing changed."""
    slug = _detail_slug(label)
    prev = bucket.get(slug) if isinstance(bucket.get(slug), dict) else None
    was = str(prev.get("value") or "").rstrip(".") if prev else ""
    if not slug or (remove and not prev) or (not remove and was.lower() == now.lower()):
        return None
    entry = {"what": label, "detail": slug, "label": prev.get("label", label) if prev else label, "now": now, "prev": was,
             "prev_since": prev.get("since", "") if prev else "", "since": date, "at": _utc_now()}
    before = list(prev.get("before") or []) if prev else []
    if remove:
        del bucket[slug]
        return {**entry, "prev_before": before, "removed": True}
    before = (before + [was])[-10:] if was else before
    bucket[slug] = {"label": entry["label"], "value": now, "since": date, **({"before": before} if before else {})}
    return entry


def _detail_lines(details: dict, limit: int = 0) -> list:
    """"label: value." for each detail; with a limit, only those she set most recently. The memory search finds the others."""
    rows = list(details.values())
    if limit and len(rows) > limit:
        latest = sorted(range(len(rows)), key=lambda i: (str(rows[i].get("since") or ""), i))[-limit:]
        rows = [rows[i] for i in sorted(latest)]
    pairs = ((str(d.get("label") or "").strip(), str(d.get("value") or "").strip().rstrip(".")) for d in rows)
    return [f"{label}: {value}." for label, value in pairs if label and value]


class LifeJournal:
    def __init__(self, path=None):
        self.checkpoint = lambda: None
        if path is None:
            from .vault import vault
            path = vault.vault_dir / "life.json"
            self.checkpoint = vault.save_vault
        self.path = Path(path)
        self.private_path = self.path.with_name(f"private_{self.path.name}")

    def load(self):
        data = read_json(self.path, {})
        rows = [t for t in data.get("threads") or [] if isinstance(t, dict) and t.get("id")]
        data["threads"] = [{**t, "about": t.get("about", "")} for t in rows]
        data.setdefault("days", {})
        data.setdefault("log", [])
        if not isinstance(data.get("details"), dict):
            data["details"] = {}
        data.pop("private_details", None)  # legacy cleanup: private details live only in private_path
        return data

    def _load_private(self) -> dict:
        data = read_json(self.private_path, {})
        if not isinstance(data, dict):
            data = {}
        if not isinstance(data.get("details"), dict):
            data["details"] = {}
        if not isinstance(data.get("changes"), list):
            data["changes"] = []
        return data

    def changes(self, *, include_private: bool = False) -> list:
        """Her own changes to the facts of her life, oldest first."""
        rows = read_json(self.path, {}).get("changes")
        out = []
        for r in (rows if isinstance(rows, list) else []):
            if not isinstance(r, dict) or r.get("scope") == "private":
                continue
            if (r.get("what") in LIFE_FACTS or r.get("detail")) and (r.get("now") or r.get("removed")):
                out.append(r)
        if include_private:
            priv_rows = self._load_private().get("changes") or []
            for r in priv_rows:
                if isinstance(r, dict) and r.get("detail") and (r.get("now") or r.get("removed")):
                    out.append(r)
            out.sort(key=lambda r: str(r.get("at") or r.get("since") or ""))
        return out

    def public_details(self) -> dict:
        """Active public-safe open-ended life details she has chosen."""
        raw = self.load().get("details") or {}
        return {
            k: dict(v) for k, v in raw.items()
            if isinstance(v, dict) and str(v.get("value") or "").strip()
        }

    def private_details(self) -> dict:
        """Active private-only life details (stored in private_life.json, visible on private Telegram side only)."""
        raw = self._load_private().get("details") or {}
        return {
            k: dict(v) for k, v in raw.items()
            if isinstance(v, dict) and str(v.get("value") or "").strip()
        }

    def format_details(self, *, include_private: bool = False, everything: bool = False) -> list:
        """Human-readable lines for active chosen details: in a prompt the latest ones, or all of them."""
        limit = 0 if everything else MAX_DETAILS
        return _detail_lines(self.public_details(), limit) + (self.private_lines(everything=everything) if include_private else [])

    def private_lines(self, *, everything: bool = False) -> list:
        return _detail_lines(self.private_details(), 0 if everything else MAX_DETAILS)

    def change_life(self, date: str, what, now, *, private: bool = False, remove: bool = False) -> bool:
        """Her own decision: core life area or any specific detail (city, apartment, pet, routine, etc.)."""
        from .memory_store import memory_store
        if not isinstance(what, str):
            return False
        label = _plain(what, 60, shortest=2)
        if not label:
            return False
        key_lower = label.lower()
        if key_lower in PROTECTED_KEYS or _detail_slug(label) in PROTECTED_KEYS:
            return False
        clean_now = "" if remove else _plain(now, 400, shortest=1)
        if not remove and not clean_now:
            return False
        if private:
            with file_lock(self.private_path):
                pdata = self._load_private()
                entry = _change_detail(pdata["details"], label, clean_now, date, remove)
                if not entry:
                    return False
                pdata["changes"] = _trimmed_changes(pdata["changes"] + [{**entry, "scope": "private"}])
                write_json(self.private_path, pdata)
            self.checkpoint()
            return True

        with file_lock(self.path):
            data = self.load()
            rows = data.get("changes") if isinstance(data.get("changes"), list) else []
            if key_lower in LIFE_FACTS:
                current_val = str(memory_store.get_identity().get(LIFE_FACTS[key_lower], "")).rstrip(".").lower()
                if clean_now.lower() == current_val:  # also: nothing there to remove
                    return False
                entry = {"what": key_lower, "now": clean_now, "since": date, "at": _utc_now(), **({"removed": True} if remove else {})}
            else:
                entry = _change_detail(data.setdefault("details", {}), label, clean_now, date, remove)
                if not entry:
                    return False
            data["changes"] = _trimmed_changes(rows + [entry])
            write_json(self.path, data)
        self.checkpoint()
        return True

    @staticmethod
    def _undo_detail(bucket: dict, last: dict) -> str:
        slug = last["detail"]
        prev_val = str(last.get("prev") or "").strip()
        if prev_val:
            cur = bucket.get(slug) if isinstance(bucket.get(slug), dict) else {}
            before_list = list(last.get("prev_before") or (cur.get("before") or [])[:-1])
            bucket[slug] = {
                "label": last.get("label") or last.get("what") or slug,
                "value": prev_val,
                "since": last.get("prev_since") or last.get("since", ""),
                **({"before": before_list} if before_list else {}),
            }
        else:
            bucket.pop(slug, None)
        what = last.get("label") or last.get("what") or slug
        return f"undone: {what} is back to: {prev_val or 'not decided'}"

    def undo_change(self) -> str:
        """Operator control: take back her latest change (core or custom detail). Returns a short plain answer."""
        from .memory_store import memory_store
        pub_rows = self.changes(include_private=False)
        priv_rows = [r for r in (self._load_private().get("changes") or []) if isinstance(r, dict)]
        if not pub_rows and not priv_rows:
            return "nothing to undo."
        use_priv = bool(priv_rows) and (
            not pub_rows or str(priv_rows[-1].get("at") or "") > str(pub_rows[-1].get("at") or "")
        )
        if use_priv:
            with file_lock(self.private_path):
                pdata = self._load_private()
                rows = pdata["changes"]
                if not rows:
                    return "nothing to undo."
                last = rows[-1]
                pdata["changes"] = rows[:-1]
                msg = self._undo_detail(pdata["details"], last)
                write_json(self.private_path, pdata)
            self.checkpoint()
            return msg

        with file_lock(self.path):
            data = self.load()
            rows = data.get("changes") if isinstance(data.get("changes"), list) else []
            if not rows:
                return "nothing to undo."
            last = rows[-1]
            data["changes"] = rows[:-1]
            if last.get("detail"):
                msg = self._undo_detail(data.setdefault("details", {}), last)
                write_json(self.path, data)
                self.checkpoint()
                return msg
            write_json(self.path, data)
        self.checkpoint()
        what = last["what"]
        return f"undone: {what} is back to: {memory_store.get_identity().get(LIFE_FACTS[what]) or 'not decided'}"

    def recall(self, query: str, limit: int = 6) -> list:
        """Retrieve relevant older threads, days, and posts so nothing is silently lost."""
        from .memory_index import recall_life
        found = recall_life(self, query, limit)
        return self._recall_by_words(query, limit) if found is None else found

    def _recall_by_words(self, query: str, limit: int) -> list:
        """The same by plain word overlap, for when the search index cannot be used."""
        tokens = {w.rstrip("s") for w in _WORD.findall(str(query or "").lower()) if w not in _COMMON}
        if not tokens or limit <= 0:
            return []
        data = self.load()
        scored = []
        for t in data.get("old_threads") or []:
            if not isinstance(t, dict):
                continue
            blob = " ".join([str(t.get("about") or ""), *(str(n) for n in (t.get("notes") or []))])
            hits = len(tokens & {w.rstrip("s") for w in _WORD.findall(blob.lower()) if w not in _COMMON})
            if hits:
                scored.append((hits, str(t.get("over") or t.get("since") or ""), {
                    "kind": "past_thread", "about": t.get("about", ""),
                    "notes": (t.get("notes") or [])[-3:], "ended": t.get("over", ""),
                }))
        for date_str, day in (data.get("days") or {}).items():
            if not isinstance(day, dict):
                continue
            moments = [m for m in (day.get("moments") or []) if isinstance(m, dict) and m.get("what")]
            blob = " ".join(str(m.get("what") or "") for m in moments)
            hits = len(tokens & {w.rstrip("s") for w in _WORD.findall(blob.lower()) if w not in _COMMON})
            if hits:
                scored.append((hits, date_str, {
                    "kind": "past_day", "date": date_str,
                    "moments": [m.get("what", "") for m in moments[-4:]],
                }))
        for entry in (data.get("log") or []):
            if not isinstance(entry, dict) or not entry.get("text"):
                continue
            hits = len(tokens & {w.rstrip("s") for w in _WORD.findall(str(entry["text"]).lower()) if w not in _COMMON})
            if hits:
                scored.append((hits, str(entry.get("date") or ""), {
                    "kind": f"said_{entry.get('kind', 'post')}", "date": entry.get("date", ""),
                    "text": str(entry["text"])[:200],
                }))
        for detail in self.public_details().values():
            text = f"{detail.get('label')}: {detail.get('value')}"
            hits = len(tokens & {w.rstrip("s") for w in _WORD.findall(text.lower()) if w not in _COMMON})
            if hits:
                scored.append((hits, str(detail.get("since") or ""), {"kind": "life_detail", "text": text}))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item for _, _, item in scored[:limit]]

    def set_curiosity(self, subjects) -> None:
        """What she wants to look for next time she is on her phone."""
        found = [s for s in (_plain(x, 80, shortest=2) for x in (subjects if isinstance(subjects, list) else [])) if s and "@" not in s]
        with file_lock(self.path):
            data = self.load()
            data["curious_about"] = list(dict.fromkeys(found))[:2]
            write_json(self.path, data)
        self.checkpoint()

    def curiosity(self):
        """Her chosen searches, or None when she has never chosen any."""
        rows = read_json(self.path, {}).get("curious_about")
        return rows if isinstance(rows, list) else None

    def wonder(self, rows, now=None) -> None:
        """Questions that something she really read left her with, and what she makes of them later. She asks, answers and drops them."""
        now = now or dt.datetime.now(dt.UTC)
        with file_lock(self.path):
            data = self.load()
            questions = _questions(data)
            for row in rows:
                known = next((q for q in questions if q["id"] == row.get("id") and not q.get("closed_at")), None)
                if known is None:
                    question, search = _plain(row.get("question"), 200), _plain(row.get("search"), 80, shortest=2)
                    if row.get("id") or row.get("over") or not question or not search or "@" in search \
                            or question.lower() in {q["question"].lower() for q in questions}:
                        continue
                    questions.append({"id": "q" + uuid.uuid4().hex[:8], "question": question, "search": search, "since": now.isoformat()})
                    continue
                found = _plain(row.get("found"), 400) if known.get("looked_at") else ""
                if found:
                    known["found"] = found
                if found or row.get("over") is True:
                    known["closed_at"] = now.isoformat()
            data["questions"] = [q for q in questions if q.get("closed_at")][-QUESTIONS_KEPT:] + \
                [q for q in questions if not q.get("closed_at")][-QUESTIONS_OPEN:]
            write_json(self.path, data)
        self.checkpoint()

    def looked_into(self, question_id, pages, now=None) -> None:
        """She has the pages for this question in front of her; where they are from stays with it."""
        now = now or dt.datetime.now(dt.UTC)
        with file_lock(self.path):
            data = self.load()
            for q in _questions(data):
                if q["id"] == question_id:
                    q.update(looked_at=now.isoformat(), pages=[{"title": p.get("title"), "url": p.get("url")} for p in pages])
            write_json(self.path, data)
        self.checkpoint()

    def wondering(self, now=None) -> list:
        """Her open questions, oldest first. One that led nowhere for long is no longer on her mind."""
        from .context_engine import parse_utc
        now = now or dt.datetime.now(dt.UTC)
        return [q for q in _questions(self.load()) if not q.get("closed_at")
                and (since := parse_utc(q.get("since"))) is not None and now - since <= QUESTION_LASTS]

    def found_out(self) -> list:
        """What she looked into and has an answer to, oldest first."""
        return [q for q in _questions(self.load()) if q.get("found")]

    def question_lines(self) -> list:
        """Her questions and what came of them, as /life shows them."""
        return ["wondering: " + q["question"] for q in self.wondering()] + [f"found out: {q['question']} {q['found']}" for q in self.found_out()]

    def recent_log(self, days=7):
        from .context_engine import home_now
        cutoff = max(NOTES_FROM, (home_now().date() - dt.timedelta(days=days)).isoformat())
        return [e for e in self.load()["log"] if e.get("date", "") >= cutoff][-25:]

    def record(self, date, text, *, kind="post", uri=""):
        """Store what she published about her life so later posts stay consistent."""
        if not text:
            return
        with file_lock(self.path):
            data = self.load()
            data["log"].append({"date": date, "kind": kind, "text": text[:400], "uri": uri})
            data["log"] = data["log"][-MAX_LOG:]
            write_json(self.path, data)
        self.checkpoint()

    def add_moment(self, date: str, when: str, what: str, thread_notes: list) -> None:
        """Record what she decided she is doing (the mind); keeps up to MAX_MOMENTS_PER_DAY moments of a day."""
        what = (what or "").strip()[:200]
        with file_lock(self.path):
            data = self.load()
            day = dict(data["days"].get(date) or {})
            moments = [m for m in day.get("moments") or [] if isinstance(m, dict)]
            if what and not any(m.get("what") == what for m in moments):
                moments.append({"when": str(when or "")[:40], "what": what, "at": _utc_now()})
            data["days"][date] = {**day, "moments": moments[-MAX_MOMENTS_PER_DAY:]}
            data["days"] = dict(sorted(data["days"].items())[-MAX_DAYS:])
            _move_threads(data, date, thread_notes)
            write_json(self.path, data)
        self.checkpoint()

    def snapshot(self, date_display: str, phase: str = "") -> dict:
        """Read-only fictional life continuity for a date without triggering model calls."""
        data = self.load()
        return {
            "note": "fictional character continuity; do not contradict already_said_recently",
            "today": _annotate_day_for_phase(_without_times(data["days"].get(date_display, {})), phase),
            "threads": fresh_threads(data["threads"], date_display),
            "already_said_recently": self.recent_log(),
        }


life = LifeJournal.__new__(LifeJournal)


def journal():
    """Lazily bound journal so offline/preview isolation is established before the vault path is read."""
    if not getattr(life, "path", None):
        LifeJournal.__init__(life)
    return life
