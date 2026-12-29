"""A fresh start from a moment on: what happened with him since then is forgotten, everything before it stays.

Only when he asks, by hand, with the service stopped: ``scripts/maintain.py forget-since TIME``.
Each part returns counts only. Her life choices, Bluesky posts, budget and outbox are never touched.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from .context_engine import parse_utc
from .storage import file_lock, write_json


def _since(value, cutoff) -> bool:
    when = parse_utc(value)
    return when is not None and when >= cutoff


def _undo_edits(row, cutoff) -> None:
    """An older message he edited since then says again what it first said; wordings in between were never kept."""
    from .operator_channel import reworded
    edits = [e for e in row.get("edits") or [] if isinstance(e, dict)]
    later = [e for e in edits if _since(e.get("at"), cutoff)]
    for edit in later:
        if edit.get("id") in (row.get("his_messages") or {}):
            reworded(row, edit["id"], str(edit.get("first") or ""))
    if later:
        row["edits"] = [e for e in edits if e not in later]


def chat(channel, cutoff) -> dict:
    """The words of their chat since then go; times and flags stay, so nothing is fetched or sent twice."""
    from .privacy_guard import his_names
    counts = {"forgotten_messages": 0, "forgotten_own_messages": 0, "kept_unfinished": 0}
    with file_lock(channel.path):
        data = channel.load()
        names = set(data.get("his_names") or [])
        for row in data["turns"].values():
            if not isinstance(row, dict):
                continue
            if not _since(row.get("created_at"), cutoff):
                _undo_edits(row, cutoff)
                continue
            if row.get("stage") != "done" or not row.get("ack_sent"):
                counts["kept_unfinished"] += 1  # an interrupted order or unsent answer keeps its own handling
            elif not row.get("forgotten"):
                # The names he gave stay known, so the public privacy check still recognises his name.
                names |= his_names(str(row.get("inbound") or ""))
                row.update(inbound="", reply="", directive={}, forgotten=True)
                if isinstance(row.get("result"), dict):
                    row["result"] = {k: v for k, v in row["result"].items() if k in ("success", "action_type")}
                row.pop("left_unanswered", None)
                row.pop("reacted", None)
                row.pop("his_messages", None)
                row.pop("edits", None)
                counts["forgotten_messages"] += 1
        for item in data.get("outreach", {}).values():
            if isinstance(item, dict) and _since(item.get("sent_at"), cutoff) and (item.get("message") or item.get("photo_scene")):
                item.update(message="", photo_scene="")
                counts["forgotten_own_messages"] += 1
        if _since((data.get("him_now") or {}).get("at"), cutoff):
            data.pop("him_now")
        if data.get("his_dates"):
            data["his_dates"] = [d for d in data["his_dates"] if not _since(d.get("at"), cutoff)]
        if data.get("open_between"):
            data["open_between"] = [o for o in data["open_between"] if not _since(o.get("at"), cutoff)]
        if data.get("thoughts"):
            data["thoughts"] = [t for t in data["thoughts"] if not _since(t.get("at"), cutoff)]
        data["his_names"] = sorted(names)
        write_json(channel.path, data)
    return counts


def memories(store, cutoff, scope: str = "operator") -> dict:
    """Her records with him since then, and memories and promises that come only from them; no other scope.

    A memory or promise with a source from before stays (an older promise touched tonight is not lost): it only
    loses the later sources. Its wording may still carry a change made since; it is counted as ``kept_older``.
    """
    counts = {}
    with file_lock(store.path):
        data = store.load()
        events = data.get("events") if isinstance(data.get("events"), dict) else {}
        later = {k for k, v in events.items() if isinstance(v, dict) and _since(v.get("occurred_at"), cutoff)}
        kept_older = 0
        for name, rows in data.items():
            if not isinstance(rows, dict) or name == "world":
                continue
            gone = []
            for key, v in rows.items():
                if not isinstance(v, dict) or v.get("scope") != scope:
                    continue
                if name == "events":
                    if key in later:
                        gone.append(key)
                    continue
                if not _since(v.get("updated_at"), cutoff):
                    continue
                sources = [s for s in v.get("source_ids") or [] if isinstance(s, str)]
                older = [s for s in sources if s not in later]  # a source no longer stored is older, not new
                if older:
                    v["source_ids"] = [s for s in sources if s not in later]
                    kept_older += 1
                else:
                    gone.append(key)
            for key in gone:
                del rows[key]
            if gone:
                counts[name] = len(gone)
        write_json(store.path, data)
    if kept_older:
        counts["kept_older"] = kept_older
    return counts


def feelings(manager, cutoff) -> int:
    """Feelings she took on since then go; older ones keep fading as they were."""
    from .emotions import short_mood
    state = manager.load_state()
    # `at` moves with every fading; `felt_at` is when she last felt it (older feelings without it fall back to `at`).
    gone = [name for name, item in state.emotions.items()
            if isinstance(item, dict) and _since(item.get("felt_at") or item.get("at"), cutoff)]
    for name in gone:
        del state.emotions[name]
    state.mood_descriptor = short_mood(state.emotions)
    manager.save_state(state)
    return len(gone)


def moments(store, cutoff) -> int:
    """Her moments since then go, and where she is now goes back to the last moment before."""
    def change(d):
        kept = [m for m in d["recent_stream"] if not (isinstance(m, dict) and _since(m.get("at"), cutoff))]
        gone = len(d["recent_stream"]) - len(kept)
        d["recent_stream"] = kept
        d["happened"] = [h for h in d["happened"] if not (isinstance(h, dict) and _since(h.get("at"), cutoff))]
        d["ripples"] = [r for r in d.get("ripples") or [] if not (isinstance(r, dict) and _since(r.get("created_at"), cutoff))]
        for person in d["people"]:
            if isinstance(person, dict):
                person["said"] = [s for s in person.get("said") or [] if not (isinstance(s, dict) and _since(s.get("at"), cutoff))]
                if _since(person.get("last_contact"), cutoff):
                    person.pop("last_contact")
        d["stream_since_compact"] = max(0, int(d.get("stream_since_compact") or 0) - gone)
        if _since(d["wearing"].get("since"), cutoff):
            d["wearing"] = {}
        if _since(d["right_now"].get("updated_at"), cutoff):
            last = kept[-1] if kept else None
            d["right_now"] = {} if last is None else {
                "location": last.get("location", ""), "activity": last.get("activity", ""),
                "inner_thought": last.get("thought", ""), **({"in_short": last["in_short"]} if last.get("in_short") else {}),
                "private": bool(last.get("private")), "updated_at": last.get("at")}
        return gone
    return store._change(change)


def diary(path, cutoff) -> dict:
    """Diary lines written since then go.

    Lines carry their time (``at`` or ``timestamp``). Older notes without one are placed by their neighbours:
    after a line known to be later they go; between the last earlier line and the first later one they stay,
    counted as unplaced. A damaged line is kept as it is.
    """
    path = Path(path)
    if not path.exists():
        return {"forgotten_diary_lines": 0, "unplaced_diary_lines": 0}
    lines = path.read_text(encoding="utf-8").splitlines()
    times = []
    for line in lines:
        try:
            entry = json.loads(line) if line.strip() else None
        except ValueError:
            entry = None
        when = parse_utc(entry.get("at") or entry.get("timestamp")) if isinstance(entry, dict) else None
        times.append((isinstance(entry, dict), when))
    later = [i for i, (_, when) in enumerate(times) if when is not None and when >= cutoff]
    first_later = later[0] if later else len(lines)
    earlier = [i for i, (_, when) in enumerate(times) if when is not None and when < cutoff and i < first_later]
    last_earlier = earlier[-1] if earlier else -1
    kept, gone, unplaced = [], 0, 0
    for i, (line, (readable, when)) in enumerate(zip(lines, times)):
        if not readable:
            kept.append(line)
        elif (when is not None and when >= cutoff) or (when is None and i > first_later):
            gone += 1
        else:
            if when is None and later and last_earlier < i < first_later:
                unplaced += 1
            kept.append(line)
    if gone:
        from .storage import atomic_write_bytes
        atomic_write_bytes(path, "".join(line + "\n" for line in kept).encode("utf-8"))
    return {"forgotten_diary_lines": gone, "unplaced_diary_lines": unplaced}


def life(journal, cutoff) -> dict:
    """Her life journal since then: the moments of her days, notes, new threads and endings in what runs through it,
    and what she wondered about and found out.

    Her life choices (home, work, pets and other details) stay: they are hers, and she can change them again.
    """
    counts = {"forgotten_life_moments": 0, "forgotten_thread_changes": 0}
    with file_lock(journal.path):
        data = journal.load()
        for day in data["days"].values():
            moments = day.get("moments") if isinstance(day, dict) else None
            if isinstance(moments, list):
                kept = [m for m in moments if not (isinstance(m, dict) and _since(m.get("at"), cutoff))]
                counts["forgotten_life_moments"] += len(moments) - len(kept)
                day["moments"] = kept
        log = [e for e in data.get("thread_log") or [] if isinstance(e, dict)]
        undo = [e for e in log if _since(e.get("at"), cutoff)]
        threads, old = data["threads"], data.get("old_threads") or []
        for entry in reversed(undo):  # latest first, so each change is undone on the state it was made on
            tid = entry.get("thread")
            if entry.get("ended"):
                ended = next((t for t in reversed(old) if t.get("id") == tid), None)
                if ended is not None:
                    old.remove(ended)
                    threads.append({k: v for k, v in ended.items() if k != "over"})
            elif entry.get("new"):
                threads[:] = [t for t in threads if t.get("id") != tid]
            elif isinstance(entry.get("note"), str):
                thread = next((t for t in threads + old if t.get("id") == tid), None)
                notes = thread.get("notes") if thread else None
                if isinstance(notes, list) and entry["note"] in notes:
                    del notes[len(notes) - 1 - notes[::-1].index(entry["note"])]
            counts["forgotten_thread_changes"] += 1
        data["old_threads"] = old
        data["thread_log"] = [e for e in log if e not in undo]
        if data.get("questions"):
            data["questions"] = [q for q in data["questions"] if isinstance(q, dict) and not _since(q.get("since"), cutoff)]
            for question in data["questions"]:
                for when, what in (("closed_at", "found"), ("looked_at", "pages")):
                    if _since(question.get(when), cutoff):
                        question.pop(when)
                        question.pop(what, None)
        write_json(journal.path, data)
    return counts


def chapters(store, cutoff) -> int:
    """Summaries of their weeks, and of her public weeks, written since then."""
    def change(d):
        gone = 0
        for key in ("operator_chapters", "public_chapters"):
            kept = [c for c in d[key] if not (isinstance(c, dict) and _since(c.get("made_at"), cutoff))]
            gone += len(d[key]) - len(kept)
            d[key] = kept
        return gone
    return store._change(change)


def waiting(queue_file, cutoff) -> int:
    """His messages still waiting from since then, including ones she chose to answer later. Telegram is past them."""
    from .storage import read_json
    queue = read_json(queue_file, {})
    if not isinstance(queue, dict):
        return 0

    def sent_since(item):
        if not isinstance(item, dict):
            return False
        try:
            sent = dt.datetime.fromtimestamp(int(item["date"]), dt.timezone.utc) if item.get("date") is not None else None
        except (TypeError, ValueError, OverflowError, OSError):
            sent = None
        return (sent is not None and sent >= cutoff) or _since(item.get("first_read_at"), cutoff)
    gone = [k for k, item in queue.items() if sent_since(item)]
    for key in gone:
        del queue[key]
    if gone:
        write_json(queue_file, queue)
    return len(gone)
