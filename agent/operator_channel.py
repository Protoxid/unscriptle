"""Encrypted operator conversation and restart-safe command stages."""
from pathlib import Path
from .persona import worded
from .storage import read_json, write_json, file_lock

SPONTANEOUS_INBOUND_MARKER = worded("[you messaged him on your own]")

# Runtime capabilities, not fictional possessions or evidence of completion.
CAPABILITIES = {
    "PUBLISH_IMAGE_POST": "Generate and publish a fictional selfie using two canonical face references, or a POV image. No physical phone, camera, saved photo or real-world photoshoot is required. Subject to budget, provider availability and image review.",
    "SEND_PRIVATE_PHOTO": "Generate 1-3 private photos (outfits, places, what you are doing) and send them ONLY to the operator on "
                          "Telegram, never published to Bluesky. Always an adult; NSFW allowed (nudity, lingerie, sexual framing); no other people.",
    "PUBLISH_TEXT_POST": "Draft, review and publish a Bluesky post.",
    "BROWSE_AND_REPLY": "Browse notifications and feed, choose a suitable conversation and reply.",
    "BROWSE_AND_LIKE": "Browse and like an eligible post.",
    "ANSWER_DM": "Process eligible Bluesky direct messages.",
    "CONSOLIDATE": "Consolidate stored memories.",
}

BLUESKY_ACTIONS = {"PUBLISH_IMAGE_POST", "PUBLISH_TEXT_POST", "BROWSE_AND_REPLY", "BROWSE_AND_LIKE", "REPLY_COMMENT", "ANSWER_MENTION",
                   "ANSWER_DM", "DO_ON_BLUESKY"}

LIFE_CAPABILITIES = {
    "PLAN_LIFE": "Plan something in your own life that happens later or over several steps, or change such a plan, and then live it out over time.",
    "CANCEL_PLAN": "Call off one of your plans.",
}


def capabilities() -> dict:
    from .config import config
    from .mind import ACTION_KINDS
    can = {**CAPABILITIES, **LIFE_CAPABILITIES,
            **({"DO_ON_FANVUE": worded("Anything he tells you to do on Fanvue: check/read your live profile, follower/subscriber/like counts, live posts, notifications, and earnings; or create text or 1 to 3 photo posts (generating fresh coherent sets via ComfyUI when available, or falling back to a single queued photo when ComfyUI is offline), set audience tier, optional PPV price (>=300 cents), or schedule time.")} if config.uses_fanvue else {}),
            **({"LOOK_UP": worded("Look something up on the web or read a link he gives you, and tell him what you found.")} if config.web_search else {}),
            "DO_ON_BLUESKY": worded("Anything else on your Bluesky, alone or several things at once, on a person or post he names or one you choose: ")
                             + ", ".join(kind.replace("_", " ") for kind in ACTION_KINDS) + "."}
    return can if config.uses_bluesky else {k: v for k, v in can.items() if k not in BLUESKY_ACTIONS}


def ago(stamp, now=None):
    """How long ago something was said, in words; "" when unknown."""
    from datetime import datetime, timezone
    from .context_engine import parse_utc
    parsed = parse_utc(stamp)
    if parsed is None:
        return ""
    minutes = ((now or datetime.now(timezone.utc)) - parsed).total_seconds() / 60
    for size, unit in ((1440, "day"), (60, "hour"), (1, "minute")):
        if minutes >= size:
            count = int(minutes // size)
            return f"{count} {unit}{'s' if count > 1 else ''} ago"
    return "just now"


def his_today():
    """Today's date where he is; hers when his time zone is not known here."""
    from datetime import datetime
    from .config import config
    from .context_engine import home_now
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(config.operator_timezone)).date()
    except Exception:
        return home_now().date()


def _day_words(day, today) -> str:
    away = (day - today).days
    near = {-1: "yesterday", 0: "today", 1: "tomorrow"}
    return near.get(away) or (f"in {away} days" if away > 0 else f"{-away} days ago")


HIS_DATES_KEPT = 30
DAYS_AFTER = 3  # how long a day of his that has passed can still be asked about
OPEN_KEPT = 6
OPEN_DAYS = 21  # what was left open between them wears off when neither touches it
THOUGHTS_KEPT = 8  # her latest trains of thought about him, so that a new one can go on from them
THOUGHT_DAYS = 14


def reworded(row, message_id, text) -> None:
    """Put these words in the place of what this message of his said in ``row``."""
    known=row["his_messages"]
    before, inbound, start = known[message_id], str(row.get("inbound") or ""), 0
    for other, words in known.items():  # several read together: skip the ones before it
        if other==message_id:
            break
        if words and (at:=inbound.find(words,start))>=0:
            start=at+len(words)
    at=inbound.find(before,start) if before else -1
    row["inbound"]=inbound[:at]+text+inbound[at+len(before):] if at>=0 else "\n".join(p for p in (text,inbound) if p)
    known[message_id]=text


class OperatorChannel:
    def __init__(self, path=None, persist=None):
        if path is None:
            from .vault import vault
            path=vault.vault_dir / "operator_channel.json"
        from .delivery import checkpoint
        self.path=Path(path)
        self.persist=persist or checkpoint
    def load(self):
        data=read_json(self.path,{"turns":{},"checkins":"daily","notes":{},"alerts":{},"outreach":{}})
        data.setdefault("outreach", {})
        return data
    def update(self, key, **changes):
        with file_lock(self.path):
            data=self.load()
            row=data["turns"].setdefault(str(key),{})
            row.update(changes)
            write_json(self.path,data)
            self.persist()
            return row
    def edited(self, message_id, text) -> bool:
        """He changed a message she has read: the chat shows it as it reads now, with what it first said beside it.

        Only the words change. What was understood from it, an order above all, stays as it was: nothing is carried out,
        repeated or taken back because of an edit.
        """
        from datetime import datetime, timezone
        from .privacy_guard import his_names
        message_id, changed = str(message_id), False
        with file_lock(self.path):
            data=self.load()
            for row in data["turns"].values():
                known=row.get("his_messages") if isinstance(row,dict) else None
                if not isinstance(known,dict) or known.get(message_id,text)==text or row.get("forgotten"):
                    continue
                before=known[message_id]
                reworded(row,message_id,text)
                edits=row.setdefault("edits",[])
                entry=next((e for e in edits if e.get("id")==message_id),None)
                if entry is None:
                    edits.append(entry:={"id":message_id,"first":before})
                entry.update(now=text,at=datetime.now(timezone.utc).isoformat(),learned=False)
                data["his_names"]=sorted(set(data.get("his_names") or []) | his_names(before))
                changed=True
            if changed:
                write_json(self.path,data)
                self.persist()
        return changed
    def corrections(self) -> str:
        """What he edited since this was last asked, for her memory; each change is given once."""
        told={}
        with file_lock(self.path):
            data=self.load()
            for row in data["turns"].values():
                for e in (row.get("edits") or []) if isinstance(row,dict) else []:
                    if not e.get("learned"):
                        e["learned"]=True
                        told[e["id"]]=worded(f"[He edited an earlier message. It first said: ⟦{e['first']}⟧ It now says: ⟦{e['now']}⟧]")
            if told:
                write_json(self.path,data)
                self.persist()
        return "\n".join(told.values())
    def history(self, limit: int = 16):
        rows=[v for v in self.load()["turns"].values() if v.get("ack_sent") and not v.get("forgotten")]
        return [{"when":ago(r.get("created_at")), "inbound":r.get("inbound", "")[:1200], "reply":r.get("reply", "")[:1200],
                 "result":r.get("result", {}), "partial":len(r.get("inbound", ""))>1200 or len(r.get("reply", ""))>1200,
                 **({"he_edited": edits} if (edits := [{"it_first_said": e["first"][:300], "it_now_says": e["now"][:300], "edited": ago(e.get("at"))}
                                                       for e in r.get("edits") or [] if e["first"] != e["now"]]) else {}),
                 **({"spontaneous": True} if r.get("spontaneous") else {}),
                 **({"left_unanswered": True} if r.get("left_unanswered") else {}),
                 **({"you_put_off_answering": True} if r.get("put_off") else {}),
                 **({"you_reacted_with": r["reacted"]} if r.get("reacted") else {})}
                for r in rows[-limit:]]
    def pending_request(self):
        """Only the latest delivered clarification may be continued, for 24 hours."""
        from datetime import datetime, timezone
        from .context_engine import parse_utc
        rows=list(self.load()["turns"].items())
        if not rows:
            return None
        key,row=rows[-1]
        directive=row.get("directive",{})
        if row.get("stage")!="done" or not row.get("ack_sent") or not directive.get("pending_action"):
            return None
        created = parse_utc(row.get("created_at"))
        if created is None:
            return None
        age=(datetime.now(timezone.utc)-created).total_seconds()
        if not 0 <= age <= 86400:
            return None
        return {"id":key,"action_type":directive["pending_action"],
                "image_kind":directive.get("image_kind","unspecified"),
                "photos":directive.get("photos",1),
                "request":row.get("inbound", ""),"clarification":row.get("reply", "")}

    def setting(self, mode):
        if mode not in {"meaningful","daily","off"}:
            raise ValueError("Invalid check-in preference")
        with file_lock(self.path):
            data=self.load()
            data["checkins"]=mode
            write_json(self.path,data)
            self.persist()
    def record(self, collection, key, value):
        with file_lock(self.path):
            data=self.load()
            data.setdefault(collection,{})[key]=value
            write_json(self.path,data)
            self.persist()

    def record_appraisal(self, *, update_sense: bool = False, sense=None, look_again_minutes=None,
                         his_dates=None, open_items=None, thoughts=None, want: str = "", reading_him: bool = False) -> str:
        """Apply sense, dates, open items, and a thought inside one lock and one vault save."""
        from datetime import date, datetime, timedelta, timezone
        import secrets
        now = datetime.now(timezone.utc)
        thought_key = ""
        with file_lock(self.path):
            data = self.load()
            dirty = False
            if update_sense:
                noticed = {}
                if isinstance(sense, str) and sense.strip().lower() not in ("", "null", "none"):
                    noticed.update(sense=sense.strip()[:400], at=now.isoformat())
                if type(look_again_minutes) in (int, float) and look_again_minutes == look_again_minutes:
                    noticed["look_at"] = (now + timedelta(minutes=min(max(look_again_minutes, 5), 1440))).isoformat()
                if data.get("him_now", {}) != noticed:
                    data["him_now"] = noticed
                    dirty = True
            date_rows = [r for r in his_dates if isinstance(r, dict)] if isinstance(his_dates, list) else []
            if date_rows:
                oldest = (his_today() - timedelta(days=DAYS_AFTER)).isoformat()
                kept = {d["id"]: d for d in data.get("his_dates") or []}
                for row in date_rows:
                    known = kept.get(row.get("id")) if isinstance(row.get("id"), str) else None
                    if row.get("over") is True:
                        if known:
                            del kept[known["id"]]
                        continue
                    what = row["what"].strip()[:120] if isinstance(row.get("what"), str) else ""
                    what = what or (known or {}).get("what", "")
                    try:
                        day = date.fromisoformat(str(row.get("day"))).isoformat()
                    except ValueError:
                        continue
                    if not what:
                        continue
                    known = known or next((d for d in kept.values() if d["what"].lower() == what.lower()), None)
                    key = known["id"] if known else secrets.token_hex(3)
                    kept[key] = {"id": key, "what": what, "day": day, "at": now.isoformat()}
                dates = sorted((d for d in kept.values() if d["day"] >= oldest), key=lambda d: d["day"])[:HIS_DATES_KEPT]
                if dates != (data.get("his_dates") or []):
                    data["his_dates"] = dates
                    dirty = True
            open_rows = [r for r in open_items if isinstance(r, dict)] if isinstance(open_items, list) else []
            if open_rows:
                kept = {o["id"]: o for o in data.get("open_between") or []}
                for row in open_rows:
                    known = kept.get(row.get("id")) if isinstance(row.get("id"), str) else None
                    if row.get("over") is True:
                        if known:
                            del kept[known["id"]]
                        continue
                    what = row["what"].strip()[:200] if isinstance(row.get("what"), str) else ""
                    if not what:
                        continue
                    known = known or next((o for o in kept.values() if o["what"].lower() == what.lower()), None)
                    key = known["id"] if known else secrets.token_hex(3)
                    kept.pop(key, None)
                    kept[key] = {"id": key, "what": what, "at": now.isoformat()}
                still = list(kept.values())[-OPEN_KEPT:]
                if still != (data.get("open_between") or []):
                    data["open_between"] = still
                    dirty = True
            steps = [t.strip()[:400] for t in thoughts or [] if isinstance(t, str) and t.strip()][:12]
            if steps:
                thought_key = secrets.token_hex(3)
                row = {"id": thought_key, "at": now.isoformat(), "thoughts": steps, **({"want": want[:400]} if want else {}),
                       **({"reading_him": True} if reading_him else {})}
                data["thoughts"] = [*(data.get("thoughts") or []), row][-THOUGHTS_KEPT:]
                dirty = True
            if dirty:
                write_json(self.path, data)
                self.persist()
        return thought_key

    def notice_him(self, sense, look_again_minutes=None) -> None:
        """Her own sense of how he is, anew with each message, and when she wants to look at her phone again because of him."""
        self.record_appraisal(update_sense=True, sense=sense, look_again_minutes=look_again_minutes)

    def sense_of_him(self) -> dict:
        """{"sense", "when"}, or {} when there is nothing beyond his words."""
        noticed = self.load().get("him_now") or {}
        return {"sense": noticed["sense"], "when": ago(noticed.get("at"))} if noticed.get("sense") else {}

    def keep_his_dates(self, noticed) -> None:
        """What is coming up in his own life, as he told her: new days, moved ones and ones that are off."""
        from datetime import date, datetime, timedelta, timezone
        import secrets
        rows = [r for r in noticed if isinstance(r, dict)] if isinstance(noticed, list) else []
        if not rows:
            return
        oldest = (his_today() - timedelta(days=DAYS_AFTER)).isoformat()
        with file_lock(self.path):
            data = self.load()
            kept = {d["id"]: d for d in data.get("his_dates") or []}
            for row in rows:
                known = kept.get(row.get("id")) if isinstance(row.get("id"), str) else None
                if row.get("over") is True:
                    if known:
                        del kept[known["id"]]
                    continue
                what = row["what"].strip()[:120] if isinstance(row.get("what"), str) else ""
                what = what or (known or {}).get("what", "")
                try:
                    day = date.fromisoformat(str(row.get("day"))).isoformat()
                except ValueError:
                    continue
                if not what:
                    continue
                known = known or next((d for d in kept.values() if d["what"].lower() == what.lower()), None)
                key = known["id"] if known else secrets.token_hex(3)
                kept[key] = {"id": key, "what": what, "day": day, "at": datetime.now(timezone.utc).isoformat()}
            dates = sorted((d for d in kept.values() if d["day"] >= oldest), key=lambda d: d["day"])[:HIS_DATES_KEPT]
            if dates != (data.get("his_dates") or []):
                data["his_dates"] = dates
                write_json(self.path, data)
                self.persist()

    def his_dates(self, today=None) -> list:
        """[{"id", "what", "day", "when"}], nearest first; ``when`` is told from his today."""
        from datetime import date
        today = today or his_today()
        known = [(date.fromisoformat(d["day"]), d) for d in self.load().get("his_dates") or []]
        return [{"id": d["id"], "what": d["what"], "day": d["day"], "when": _day_words(day, today)}
                for day, d in known if (today - day).days <= DAYS_AFTER]

    def keep_open(self, noticed) -> None:
        """What the two of them left open, from her side: new, moved on, or settled."""
        from datetime import datetime, timezone
        import secrets
        rows = [r for r in noticed if isinstance(r, dict)] if isinstance(noticed, list) else []
        if not rows:
            return
        with file_lock(self.path):
            data = self.load()
            kept = {o["id"]: o for o in data.get("open_between") or []}
            for row in rows:
                known = kept.get(row.get("id")) if isinstance(row.get("id"), str) else None
                if row.get("over") is True:
                    if known:
                        del kept[known["id"]]
                    continue
                what = row["what"].strip()[:200] if isinstance(row.get("what"), str) else ""
                if not what:
                    continue
                known = known or next((o for o in kept.values() if o["what"].lower() == what.lower()), None)
                key = known["id"] if known else secrets.token_hex(3)
                kept.pop(key, None)  # what was touched last is last
                kept[key] = {"id": key, "what": what, "at": datetime.now(timezone.utc).isoformat()}
            still = list(kept.values())[-OPEN_KEPT:]
            if still != (data.get("open_between") or []):
                data["open_between"] = still
                write_json(self.path, data)
                self.persist()

    def open_between(self, now=None) -> list:
        """[{"id", "what", "when"}], the latest last."""
        from datetime import datetime, timedelta, timezone
        from .context_engine import parse_utc
        now = now or datetime.now(timezone.utc)
        return [{"id": o["id"], "what": o["what"], "when": ago(o.get("at"), now)} for o in self.load().get("open_between") or []
                if (at := parse_utc(o.get("at"))) and now - at <= timedelta(days=OPEN_DAYS)]

    def keep_thought(self, thoughts, want: str = "", *, reading_him: bool = False) -> str:
        """One train of thought of hers about him, and what she wanted from it; "" when there was none. Returns its id."""
        from datetime import datetime, timezone
        import secrets
        steps = [t.strip()[:400] for t in thoughts or [] if isinstance(t, str) and t.strip()][:12]
        if not steps:
            return ""
        key = secrets.token_hex(3)
        with file_lock(self.path):
            data = self.load()
            row = {"id": key, "at": datetime.now(timezone.utc).isoformat(), "thoughts": steps, **({"want": want[:400]} if want else {}),
                   **({"reading_him": True} if reading_him else {})}
            data["thoughts"] = [*(data.get("thoughts") or []), row][-THOUGHTS_KEPT:]
            write_json(self.path, data)
            self.persist()
        return key

    def thought_was_sent(self, key: str) -> None:
        """The message this thought led to has reached him."""
        from datetime import datetime, timezone
        with file_lock(self.path):
            data = self.load()
            for row in data.get("thoughts") or []:
                if row["id"] == key:
                    row["sent_at"] = datetime.now(timezone.utc).isoformat()
            write_json(self.path, data)
            self.persist()

    def _he_wrote_last(self, data) -> str:
        return max((str(r.get("created_at") or "") for r in data["turns"].values()
                    if isinstance(r, dict) and not r.get("spontaneous") and r.get("ack_sent")), default="")

    def earlier_thoughts(self, now=None) -> list:
        """[{"when", "thoughts", "you_wanted", "what_came_of_it"}], the latest last."""
        from datetime import datetime, timedelta, timezone
        from .context_engine import parse_utc
        now, data = now or datetime.now(timezone.utc), self.load()
        he_wrote, rows = self._he_wrote_last(data), []
        for row in data.get("thoughts") or []:
            at = parse_utc(row.get("at"))
            if at is None or now - at > timedelta(days=THOUGHT_DAYS):
                continue
            came = ("you thought it while reading a message of his" if row.get("reading_him")
                    else "you kept it to yourself" if not row.get("sent_at")
                    else "you wrote to him; he has written since" if he_wrote > row["sent_at"] else "you wrote to him; nothing from him since")
            rows.append({"when": ago(row["at"], now), "thoughts": row["thoughts"], **({"you_wanted": row["want"]} if row.get("want") else {}),
                         "what_came_of_it": worded(came)})
        return rows

    def why_she_wrote(self) -> str:
        """What she wanted with her latest message of her own, while he has not answered it; else ""."""
        data = self.load()
        sent = [row for row in data.get("thoughts") or [] if row.get("sent_at")]
        return sent[-1].get("want", "") if sent and sent[-1]["sent_at"] > self._he_wrote_last(data) else ""

    def look_for_him_at(self):
        """When she wanted to look at her phone again because of him, or None. Only this time leaves the private side."""
        from .context_engine import parse_utc
        stamp = (self.load().get("him_now") or {}).get("look_at")
        return parse_utc(stamp) if stamp else None

    def forget_conversation(self) -> dict:
        """His wish for a fresh start: the words of their finished chat go, its times and outcomes stay.

        Times keep check-ins and her own messages paced; an unfinished turn is left for its own handling.
        The names he gave are kept apart, so the public check still recognises his name.
        """
        from .privacy_guard import his_names
        counts = {"forgotten_messages": 0, "forgotten_notes": 0, "forgotten_outreach": 0, "kept_unfinished": 0}
        with file_lock(self.path):
            data = self.load()
            names = set(data.get("his_names") or [])
            for row in data["turns"].values():
                if not isinstance(row, dict):
                    continue
                names |= his_names(str(row.get("inbound") or ""))
                if row.get("stage") != "done" or not row.get("ack_sent"):
                    counts["kept_unfinished"] += 1
                elif not row.get("forgotten"):
                    row.update(inbound="", reply="", directive={}, forgotten=True)
                    if isinstance(row.get("result"), dict):
                        row["result"] = {k: v for k, v in row["result"].items() if k in ("success", "action_type")}
                    for words in ("reacted", "his_messages", "edits"):
                        row.pop(words, None)
                    counts["forgotten_messages"] += 1
            for note in data.get("notes", {}).values():
                if isinstance(note, dict) and note.get("text"):
                    note["text"] = ""
                    counts["forgotten_notes"] += 1
            for item in data.get("outreach", {}).values():
                if isinstance(item, dict) and (item.get("message") or item.get("photo_scene")):
                    item.update(message="", photo_scene="")
                    counts["forgotten_outreach"] += 1
            data["his_names"] = sorted(names)
            data.pop("him_now", None)
            data.pop("his_dates", None)
            data.pop("open_between", None)
            data.pop("thoughts", None)
            write_json(self.path, data)
            self.persist()
        return counts

    def resolve(self, key, evidence):
        if not evidence.strip():
            raise ValueError("Review evidence required")
        with file_lock(self.path):
            data=self.load()
            row=data["turns"].get(str(key))
            if not row or row.get("stage")!="running":
                raise ValueError("Unknown interrupted command")
            row.update(stage="done",result={"status":"operator_reviewed_no_retry","evidence":evidence})
            write_json(self.path,data)
            self.persist()
