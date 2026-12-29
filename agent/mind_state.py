"""Her ongoing life between wakeups, kept in the encrypted vault.

Starts empty: where she is, what she does, what she plans and what she remembers are never supplied by code.
``public_*`` readers are the only ones the orchestrator and Bluesky side may use. Plans' private notes and
``operator_chapters`` belong to the private Telegram side alone.
"""
from __future__ import annotations

import datetime as dt
import re
import uuid
from pathlib import Path

from .storage import file_lock, read_json, write_json

MAX_STREAM = 80
MAX_CHAPTERS = 60
MAX_CLOSED_PLANS = 12
MAX_PEOPLE = 20  # also only a bound on what is stored
MAX_PLACES = 12  # recurring spots in her world; none at first
MAX_RIPPLES = 12  # delayed consequences scheduled by chance or her people
MAX_KNOWS = 8  # inter-NPC links per person
MAX_HOPES = 12  # a bound on what is stored, not a number she aims for: she may have none
COMPACT_STREAM_THRESHOLD = 40
OPEN_STATUSES = ("planned", "in_progress")
STATUSES = OPEN_STATUSES + ("completed", "cancelled")


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _today() -> str:
    from .context_engine import home_now
    return home_now().date().isoformat()


def parse_time(value):
    """An aware UTC datetime from a stored timestamp, or None."""
    from .context_engine import parse_utc
    return parse_utc(value)


def _plan_horizon(start_date, end_date, today: dt.date) -> str | None:
    """Plain factual relative timing for an open plan (zero mood labels)."""
    try:
        start = dt.date.fromisoformat(str(start_date))
        end = dt.date.fromisoformat(str(end_date))
    except ValueError:
        return None
    if start > today:
        delta = (start - today).days
        return "starts tomorrow" if delta == 1 else f"starts in {delta} days"
    if today > end:
        overdue = (today - end).days
        return "past end date by 1 day" if overdue == 1 else f"past end date by {overdue} days"
    total = (end - start).days + 1
    if total <= 1:
        return "today"
    day_num = (today - start).days + 1
    if day_num == 1:
        return f"starts today (day 1 of {total})"
    if today == end:
        return f"day {day_num} of {total}, ends today"
    return f"day {day_num} of {total}"


def have_on(data: dict, *, private: bool) -> dict | None:
    """What she has on, as ``{what, since}``; None when nobody knows yet, or when this side may not know."""
    worn = data.get("wearing") or {}
    return {"what": worn["what"], "since": worn.get("since")} if worn.get("what") and (private or not worn.get("private")) else None


def wore(scene, *, private: bool) -> None:
    """A photo of herself went out: what it shows is what she has on. The photo is out already, so nothing here may fail it."""
    try:
        if isinstance(scene, dict) and scene.get("is_selfie"):
            mind_store().put_on(scene.get("wearing"), private=private)
    except Exception as exc:
        print(f"[Photo] What the photo shows her wearing was not remembered: {type(exc).__name__}")


class MindStateStore:
    def __init__(self, path=None, checkpoint=None):
        self.checkpoint = checkpoint or (lambda: None)
        if path is None:
            from .vault import vault
            path = vault.vault_dir / "mind_state.json"
            self.checkpoint = vault.save_vault
        self.path = Path(path)

    def load(self) -> dict:
        try:
            data = read_json(self.path, {})
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except ValueError:
            # Keep the damaged copy for recovery; one unreadable file must not stop her from answering him.
            self.path.replace(self.path.with_name("mind_state.corrupt.json"))
            print("[Mind] Stored life state was unreadable; kept a copy and started empty.")
            data = {}
        for key, empty in (("right_now", {}), ("wearing", {}), ("phone", {}), ("spend", {}), ("recent_stream", []), ("active_plans", []),
                           ("public_chapters", []), ("operator_chapters", []), ("hopes", []), ("old_hopes", []),
                           ("people", []), ("old_people", []), ("places", []), ("old_places", []),
                           ("happened", []), ("ripples", [])):
            if not isinstance(data.get(key), type(empty)):
                data[key] = empty
        if not isinstance(data.get("stream_since_compact"), int):
            data["stream_since_compact"] = 0
        return data

    def _change(self, change):
        with file_lock(self.path):
            data = self.load()
            result = change(data)
            if result is not False:
                write_json(self.path, data)
        if result is not False:
            self.checkpoint()
        return result

    def forget_operator_chapters(self) -> int:
        """His wish for a fresh start: the summaries of their weeks together go. Her public weeks stay."""
        def clear(d):
            count = len(d["operator_chapters"])
            d["operator_chapters"] = []
            return count
        return self._change(clear)

    def set_right_now(self, location: str, activity: str, inner_thought: str, *, private: bool = False, in_short: str = "",
                      company: list | None = None, at_home: bool | None = None) -> None:
        self._change(lambda d: d.update(right_now={
            "location": location[:120], "activity": activity[:240], "inner_thought": inner_thought[:300],
            **({"in_short": in_short[:120]} if in_short else {}),  # all her Telegram side gets of this moment
            **({"with": company} if company is not None else {}), **({"at_home": at_home} if at_home is not None else {}),
            "private": private,  # True keeps where she is out of public posts and photos
            "updated_at": _now().isoformat()}))

    def put_on(self, what, *, private: bool = False) -> None:
        """She has something else on. ``private`` keeps it out of public photos. The same clothes in other words of case or
        punctuation, or nothing at all, change nothing. Kept apart from ``right_now``: going somewhere does not undress her."""
        what = what.strip()[:240] if isinstance(what, str) else ""
        plain = lambda text: re.findall(r"\w+", str(text).lower())
        if not plain(what) or plain(what) in (["null"], ["none"]):
            return
        self._change(lambda d: False if plain(d["wearing"].get("what", "")) == plain(what) else
                     d.update(wearing={"what": what, "private": private, "since": _now().isoformat()}))

    def set_phone(self, next_check: dt.datetime, seen_uris: list) -> None:
        def change(d):
            seen = list(dict.fromkeys(list(d["phone"].get("seen_uris") or []) + [u for u in seen_uris if u]))
            d["phone"] = {"next_check_at": next_check.isoformat(), "seen_uris": seen[-60:]}
        self._change(change)

    def wake(self) -> None:
        """Something happened (he wrote): whatever time she had planned, she looks and decides anew next run."""
        self._change(lambda d: d["phone"].update(next_check_at=_now().isoformat()))

    def add_stream(self, entry: dict) -> None:
        def change(d):
            d["recent_stream"] = (d["recent_stream"] + [{"at": _now().isoformat(), **entry}])[-MAX_STREAM:]
            d["stream_since_compact"] = int(d.get("stream_since_compact") or 0) + 1
        self._change(change)

    def add_spend(self, usd: float) -> None:
        today = _today()

        def change(d):
            before = float(d["spend"].get("usd", 0.0)) if d["spend"].get("date") == today else 0.0
            d["spend"] = {"date": today, "usd": round(before + max(0.0, float(usd)), 6)}
        self._change(change)

    def spent_today(self) -> float:
        spend = self.load()["spend"]
        return float(spend.get("usd", 0.0)) if spend.get("date") == _today() else 0.0

    def hopes(self) -> list:
        """What she wants from her life over months or years, as she put it. Hers alone; none at first."""
        return [h for h in self.load()["hopes"] if isinstance(h, dict)]

    def change_hopes(self, changes: list) -> None:
        """She forms a hope (id null), rewords one, or lets it go (over). Unknown ids and empty hopes change nothing."""
        def change(d):
            hopes = [h for h in d["hopes"] if isinstance(h, dict)]
            by_id = {h.get("id"): h for h in hopes}
            for row in changes:
                hope = row.get("hope").strip()[:300] if isinstance(row.get("hope"), str) else ""
                known = by_id.get(row.get("id")) if row.get("id") else None
                if known is not None and row.get("over"):
                    hopes.remove(known)
                    d["old_hopes"] = (d["old_hopes"] + [{**known, "until": _today()}])[-MAX_HOPES:]
                elif known is not None and hope:
                    known.update(hope=hope, updated_at=_now().isoformat())
                elif known is None and hope and not row.get("over") and len(hopes) < MAX_HOPES:  # null or made-up id: a new one
                    hopes.append({"id": "hope_" + uuid.uuid4().hex[:8], "hope": hope, "since": _today()})
            d["hopes"] = hopes
        self._change(change)

    def people(self) -> list:
        """The fictional people in her life. Hers to choose; none at first."""
        return [p for p in self.load()["people"] if isinstance(p, dict) and p.get("id") and p.get("name")]

    def change_people(self, rows: list) -> None:
        """Someone comes into her life (id null), something about them or between them changes, or they are gone from it."""
        def change(d):
            people = [p for p in d["people"] if isinstance(p, dict)]
            pending_knows: list[tuple[dict, list]] = []
            for row in rows:
                words = {k: row[k].strip()[:n] for k, n in (("name", 60), ("who", 160), ("between", 200), ("lately", 240))
                         if isinstance(row.get(k), str) and row[k].strip()}
                person = next((p for p in people if row.get("id") and p.get("id") == row["id"]), None) or next(
                    (p for p in people if words.get("name") and p.get("name", "").lower() == words["name"].lower()), None)
                if row.get("gone"):
                    if person is not None:
                        people.remove(person)
                        d["old_people"] = (d["old_people"] + [{**person, "until": _today()}])[-MAX_PEOPLE:]
                    continue
                if person is None:
                    if not words.get("name") or len(people) >= MAX_PEOPLE:
                        continue
                    person = {"id": "person_" + uuid.uuid4().hex[:8], "since": _today()}
                    people.append(person)
                if words.get("between") and person.get("between") and words["between"] != person["between"]:
                    from .her_people import BEFORE
                    person["before"] = (list(person.get("before") or []) + [{"between": person["between"], "until": _today()}])[-BEFORE:]
                person.update(words)
                if isinstance(row.get("knows"), list):
                    pending_knows.append((person, row["knows"]))
                if isinstance(row.get("she_said"), str) and row["she_said"].strip():
                    self._say(person, "her", row["she_said"], _now())
            by_id = {p["id"]: p["id"] for p in people if p.get("id")}
            by_name = {str(p.get("name", "")).lower(): p["id"] for p in people if p.get("id") and p.get("name")}
            for person, raw_links in pending_knows:
                resolved: list[str] = []
                for ref in raw_links:
                    if not isinstance(ref, str) or not ref.strip():
                        continue
                    key = ref.strip()
                    pid = by_id.get(key) or by_name.get(key.lower())
                    if pid and pid != person.get("id") and pid not in resolved:
                        resolved.append(pid)
                    if len(resolved) >= MAX_KNOWS:
                        break
                person["knows"] = resolved
            d["people"] = people
        self._change(change)

    def places(self) -> list:
        """Recurring places in her world. Hers to choose; none at first."""
        return [p for p in self.load()["places"] if isinstance(p, dict) and p.get("id") and p.get("name")]

    def change_places(self, rows: list) -> None:
        """A recurring place enters her world (id null), changes, or is gone."""
        def change(d):
            places = [p for p in d["places"] if isinstance(p, dict)]
            for row in rows:
                words = {k: row[k].strip()[:n] for k, n in (("name", 80), ("kind", 80), ("lately", 240))
                         if isinstance(row.get(k), str) and row[k].strip()}
                place = next((p for p in places if row.get("id") and p.get("id") == row["id"]), None) or next(
                    (p for p in places if words.get("name") and p.get("name", "").lower() == words["name"].lower()), None)
                if row.get("gone"):
                    if place is not None:
                        places.remove(place)
                        d["old_places"] = (d["old_places"] + [{**place, "until": _today()}])[-MAX_PLACES:]
                    continue
                if place is None:
                    if not words.get("name") or len(places) >= MAX_PLACES:
                        continue
                    place = {"id": "place_" + uuid.uuid4().hex[:8], "since": _today()}
                    places.append(place)
                place.update(words)
            d["places"] = places
        self._change(change)

    def pending_ripples(self) -> list:
        """Delayed consequences waiting to surface."""
        return [r for r in self.load()["ripples"] if isinstance(r, dict) and r.get("id") and r.get("seed") and not r.get("resolved")]

    def due_ripples(self, now: dt.datetime | None = None) -> list:
        """Delayed consequences whose scheduled time has arrived."""
        ref = now or _now()
        return [r for r in self.pending_ripples() if (due := parse_time(r.get("due_at"))) is not None and due <= ref]

    @staticmethod
    def _say(person: dict, by: str, text: str, at: dt.datetime) -> None:
        from .her_people import SAID
        said = [s for s in person.get("said") or [] if isinstance(s, dict)]
        person["said"] = (said + [{"by": by, "text": text.strip()[:400], "at": at.isoformat(), **({"new": True} if by == "them" else {})}])[-SAID:]
        person["last_contact"] = at.isoformat()

    def met(self, names: list, at: dt.datetime | None = None) -> None:
        """She was with them, or talked to them."""
        wanted = {str(n).strip().lower() for n in names}

        def change(d):
            found = [p for p in d["people"] if isinstance(p, dict) and wanted & {str(p.get("name")).lower(), str(p.get("id")).lower()}]
            for p in found:
                p["last_contact"] = (at or _now()).isoformat()
            return bool(found)
        self._change(change)

    def take_news(self, news: list, at: dt.datetime, happened: str = "", *,
                  place_news: list = (), new_ripples: list = (), resolved_ripples: list = ()) -> None:
        """What happened in their own lives, what they said to her, place updates, ripples, and what chance brought her."""
        from .her_people import past_month

        def change(d):
            if happened:
                d["happened"] = past_month(d["happened"] + [{"what": happened[:300], "at": at.isoformat(), "new": True}], at)
            valid_ids = {p["id"] for p in d["people"] if isinstance(p, dict) and p.get("id")}
            for row in news:
                for p in d["people"]:
                    if isinstance(p, dict) and p.get("id") == row["id"]:
                        if row.get("lately"):
                            p["lately"] = row["lately"][:240]
                        if row.get("toward_her"):
                            p["toward_her"] = row["toward_her"][:240]
                        if isinstance(row.get("knows"), list):
                            merged = list(p.get("knows") or [])
                            for pid in row["knows"]:
                                if isinstance(pid, str) and pid in valid_ids and pid != p["id"] and pid not in merged:
                                    merged.append(pid)
                            p["knows"] = merged[:MAX_KNOWS]
                        if row.get("to_her"):
                            self._say(p, "them", row["to_her"], at)
            for row in place_news:
                if not isinstance(row, dict) or not row.get("id") or not row.get("lately"):
                    continue
                for place in d["places"]:
                    if isinstance(place, dict) and place.get("id") == row["id"]:
                        place["lately"] = str(row["lately"]).strip()[:240]
            drop = set(resolved_ripples or ())
            expire_before = at - dt.timedelta(days=7)
            kept_pending = []
            kept_resolved = []
            for r in d["ripples"]:
                if not isinstance(r, dict) or not r.get("id"):
                    continue
                if r.get("resolved"):
                    kept_resolved.append(r)
                    continue
                if r["id"] in drop:
                    kept_resolved.append({**r, "resolved": True, "resolved_at": at.isoformat()})
                    continue
                due = parse_time(r.get("due_at"))
                if due is not None and due < expire_before:
                    continue
                kept_pending.append(r)
            for r in new_ripples:
                if not isinstance(r, dict):
                    continue
                seed = str(r.get("seed") or "").strip()[:240]
                due_at = str(r.get("due_at") or "").strip()
                if not seed or parse_time(due_at) is None:
                    continue
                entry = {
                    "id": "ripple_" + uuid.uuid4().hex[:8],
                    "seed": seed,
                    "from_event": str(r.get("from_event") or "").strip()[:160],
                    "created_at": at.isoformat(),
                    "due_at": due_at,
                }
                pid = r.get("person_id")
                if isinstance(pid, str) and pid in valid_ids:
                    entry["person_id"] = pid
                kept_pending.append(entry)
            d["ripples"] = kept_resolved[-MAX_RIPPLES:] + kept_pending[-MAX_RIPPLES:]
            d["people_moved_at"] = at.isoformat()
        self._change(change)

    def set_people_moved(self, at: dt.datetime) -> None:
        self._change(lambda d: d.update(people_moved_at=at.isoformat()))

    def heard(self) -> None:
        """Her moment took in what they said and what happened."""
        def change(d):
            for row in d["happened"]:
                if isinstance(row, dict):
                    row.pop("new", None)
            for p in d["people"]:
                for said in (p.get("said") or []) if isinstance(p, dict) else []:
                    said.pop("new", None)
        self._change(change)

    def add_plan(self, plan: dict) -> dict:
        steps = [{"when": str(s.get("when", ""))[:60], "what": str(s.get("what", ""))[:200], "done": False}
                 for s in (plan.get("public_steps") or []) if isinstance(s, dict) and str(s.get("what") or "").strip()][:12]
        row = {
            "id": "plan_" + uuid.uuid4().hex[:10],
            "status": "planned",
            # His plans stay until he calls them off; her own she may change or drop herself.
            "from": "him" if plan.get("from") == "him" else "her",
            # Anything but an explicit public_ok stays between the two of them.
            "visibility": "public_ok" if plan.get("visibility") == "public_ok" else "private_only",
            **{k: str(plan.get(k) or "")[:n] for k, n in (("title", 120), ("start_date", 10), ("end_date", 10), ("place", 120),
                                                          ("private_notes", 1200))},
            "public_steps": steps,
            "created_at": _now().isoformat(),
        }

        def change(d):
            closed = [p for p in d["active_plans"] if p.get("status") not in OPEN_STATUSES][-MAX_CLOSED_PLANS:]
            d["active_plans"] = closed + [p for p in d["active_plans"] if p.get("status") in OPEN_STATUSES] + [row]
        self._change(change)
        return row

    def update_plan(self, plan_id, *, completed_step=None, status=None) -> bool:
        def change(d):
            plan = next((p for p in d["active_plans"] if p.get("id") == plan_id and p.get("status") in OPEN_STATUSES), None)
            if plan is None or (status is not None and status not in STATUSES) or (completed_step is None and status is None):
                return False
            if completed_step is not None:
                if type(completed_step) is not int or not 0 <= completed_step < len(plan["public_steps"]):
                    return False
                plan["public_steps"][completed_step]["done"] = True
            if status is not None:
                plan["status"] = status
                if status in ("completed", "cancelled"):
                    plan["closed_at"] = _today()
            return True
        return bool(self._change(change))

    def _open_plans(self) -> list:
        return [p for p in self.load()["active_plans"] if p.get("status") in OPEN_STATUSES]

    def private_plans(self) -> list:
        return self._open_plans()

    def public_plans(self, today: dt.date | None = None) -> list:
        """What the orchestrator may know: nothing of the notes, and only the dates of a private plan."""
        ref_day = today or dt.date.fromisoformat(_today())
        shown = []
        for p in self._open_plans():
            base = {k: p.get(k) for k in ("id", "status", "from", "start_date", "end_date")}
            timing = _plan_horizon(p.get("start_date"), p.get("end_date"), ref_day)
            if timing:
                base["timing"] = timing
            if p.get("visibility") == "public_ok":
                shown.append({**base, "title": p.get("title"), "place": p.get("place"),
                              "steps": [{"index": i, **s} for i, s in enumerate(p.get("public_steps") or [])]})
            else:
                shown.append({**base, "private": True})
        return shown

    def recently_closed_public_plans(self, days: int = 3, today: dt.date | None = None) -> list:
        """Public plans completed or cancelled in the last few days (never private plans)."""
        ref_day = today or dt.date.fromisoformat(_today())
        out = []
        for p in self.load()["active_plans"]:
            if p.get("status") not in ("completed", "cancelled") or p.get("visibility") != "public_ok":
                continue
            stamp = p.get("closed_at") or p.get("end_date")
            try:
                closed = dt.date.fromisoformat(str(stamp))
            except ValueError:
                continue
            ago = (ref_day - closed).days
            if -1 <= ago <= days:
                ended = "today" if ago <= 0 else "yesterday" if ago == 1 else f"{ago} days ago"
                out.append({
                    "id": p.get("id"),
                    "status": p.get("status"),
                    "title": p.get("title"),
                    "place": p.get("place"),
                    "ended": ended,
                })
        return out[-4:]

    def add_chapter(self, scope: str, period: str, summary: str) -> None:
        if scope not in ("public", "operator"):
            raise ValueError("unknown chapter scope")
        key = scope + "_chapters"
        chapter = {"period": period, "summary": summary[:2400], "made_at": _now().isoformat()}  # lets a fresh start place it
        self._change(lambda d: d.update({key: (d[key] + [chapter])[-MAX_CHAPTERS:]}))

    def mark_compacted(self, scope: str, date: str) -> None:
        def change(d):
            d[f"{scope}_compacted_date"] = date
            if scope == "public":
                d["stream_since_compact"] = 0
        self._change(change)


_store = None


def mind_store() -> MindStateStore:
    """Bound on first use, so offline and preview isolation is in place before the vault path is read."""
    global _store
    if _store is None:
        _store = MindStateStore()
    return _store
