"""What reaches him without being an answer: her own messages, reports, questions and operational alerts."""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Dict, Optional

from .persona import worded
from .diagnostics import hidden
from .config import config
from .context_engine import home_now


# Fixed factual alert texts. They go to the log and /health, never to Telegram on their own.
ALERTS = {
    "authentication_failed":"Bluesky authentication failed. Check account credentials; no new social action was sent.",
    "not_marked_as_ai":"The Bluesky account does not say that it is an AI, and that could not be changed. Nothing is done on Bluesky until it does. Give the profile a name once, by hand.",
    "delivery_pending":"A delivery is unconfirmed. Review pending deliveries before retrying; do not assume it failed.",
    "operator_command_interrupted":"An operator command was interrupted. Review its delivery receipts before issuing another request.",
    "operator_command_unconfirmed":"The requested action was not confirmed. It will not be retried automatically. Check the delivery state before requesting a retry.",
    "model_unavailable":"Language model selection failed repeatedly. Check OpenRouter credentials, model configuration, or budget holds; no social action was taken.",
    "private_detail_held":"An outgoing text was held back: it contained something that is only in private records, or those could not be read. It was not sent. /health shows how often.",
    "daemon_failing":"The always-on process runs, but its wakeups keep failing. Check its log.",
    "backup_failing":worded("The encrypted backup to the state branch keeps failing. She goes on; check the server's access to GitHub."),
    "telegram_other_reader":"Another program is reading this bot's messages, such as a GitHub run or the Telegram watcher. Only one may.",
    "state_conflict":"The always-on process has stopped: the state branch was changed by something else, such as a GitHub run. Nothing was overwritten. Decide which state to keep before starting it again.",
}


def _usual_wait(state) -> dt.timedelta:
    """How long he usually takes to answer a message of hers: three times out of four he was faster. Before he has
    answered any, ``SILENCE_HOURS``."""
    from .context_engine import parse_utc
    wrote = sorted(at for r in (state.get("turns") or {}).values() if isinstance(r, dict) and not r.get("spontaneous")
                   for at in [parse_utc(r.get("created_at"))] if at)
    waits = []
    for item in (state.get("outreach") or {}).values():
        sent = parse_utc(item.get("sent_at")) if isinstance(item, dict) and item.get("sent") else None
        answer = next((at for at in wrote if sent and at > sent), None)
        if answer:
            waits.append((sent, answer - sent))
    recent = sorted(wait for _, wait in sorted(waits)[-10:])
    return max(recent[len(recent) * 3 // 4], dt.timedelta(hours=1)) if recent else dt.timedelta(hours=config.silence_hours)


class TelegramOutreach:
    """Messages that do not answer one of his."""

    def report_to_operator(self, context, facts, fallback, dry_run=None, must_include=()):
        """Tell him how an ordered action went, in her own AI-written words from the private side.

        The exact ``fallback`` is sent only when generation is unavailable or drops a required detail.
        """
        from .generator import generator
        from .runtime import may_publish
        text = ""
        # Dry runs (and tests) keep the exact fallback: no model spend for a message that is never delivered.
        if not ((dry_run if dry_run is not None else config.dry_run) or not may_publish()):
            try:
                text = generator.generate_operator_note(facts, context, must_include=must_include)
            except Exception as error:
                hidden("chat", error)
                text = ""
        return self.send_telegram_message(text or fallback, dry_run=dry_run)

    def ask_operator(
        self,
        question: str,
        context: Optional[str] = None,
        dry_run: Optional[bool] = None,
    ) -> bool:
        """
        In-character inquiry or escalation to the human creator / operator.
        """
        message = question.strip()
        if context:
            message += "\n\n" + context.strip()
        return self.send_telegram_message(message, dry_run=dry_run)

    def send_daily_summary(
        self,
        summary_text: str,
        summary_data: Optional[Dict[str, Any]] = None,
        dry_run: Optional[bool] = None,
    ) -> bool:
        """
        Sends the end-of-day in-character check-in message to my human.
        """
        if not summary_text.strip():
            return False
        return self.send_telegram_message(summary_text.strip(), dry_run=dry_run)

    def operational_alert(self, code, dry_run=None):
        """A bounded factual alert, kept for /health and written to the log. It is never sent to him on Telegram
        (his choice, 2026-12-21): he reads alerts when he asks with /health. Returns whether it was newly noted."""
        messages=ALERTS
        if code not in messages:
            return False
        from .operator_channel import OperatorChannel
        from .runtime import may_publish
        channel=OperatorChannel()
        dry=bool(dry_run) or not may_publish()
        # One alert per code per day at her home.
        key=home_now().date().isoformat()+":"+code
        if channel.load()["alerts"].get(key):
            return False
        print(f"[Alert] {messages[code]}")
        if not dry:
            channel.record("alerts",key,{"code":code,"at":dt.datetime.now(dt.timezone.utc).isoformat()})
        return True

    @staticmethod
    def _feel_silence(context, channel, unanswered_items) -> None:
        """His silence since her own message, once per message, when it has become a silence. Always private.

        That is when the time she had set herself to look for him has come, or else once he takes longer than he usually does.
        """
        from .context_engine import parse_utc
        state = channel.load()
        look_at, usual = channel.look_for_him_at(), _usual_wait(state)
        now_utc = dt.datetime.now(dt.timezone.utc)
        stale_unanswered = []
        for k, v in unanswered_items:
            if v.get("felt_unanswered"):
                continue
            sent_dt = parse_utc(v.get("sent_at"))
            if sent_dt is None:
                continue
            age_hours = (now_utc - sent_dt).total_seconds() / 3600.0
            if now_utc >= (look_at if look_at and look_at > sent_dt else sent_dt + usual):
                stale_unanswered.append((k, v, age_hours))
        if stale_unanswered:
            try:
                from .generator import generator
                from .state_manager import state_manager
                hours = max(age for _, _, age in stale_unanswered)
                waited = f"{hours:.0f} hours" if hours >= 1.5 else f"{hours * 60:.0f} minutes"
                events = {"him": worded(f"he hasn't answered the message you sent him ⟦{waited}⟧ ago"), "world": context.to_prompt_context()}
                for feelings, cause, _scope in generator.appraise_moment(events, context):
                    state_manager.record_feelings(feelings, cause or worded("he hasn't answered yet"), scope="private")
                for k, v, _age in stale_unanswered:
                    channel.record("outreach", k, {**v, "felt_unanswered": True})
            except Exception as exc:
                print(worded(f"[Feelings] His silence was not felt: ⟦{type(exc).__name__}⟧"))

    @staticmethod
    def _unanswered(state):
        """(her delivered messages since he last wrote, when he last wrote)."""
        stamps = [str(r.get("created_at") or "") for r in (state.get("turns") or {}).values()
                  if isinstance(r, dict) and not r.get("spontaneous") and r.get("ack_sent") and r.get("created_at")]
        last = max(stamps, default="")
        rows = [(k, v) for k, v in (state.get("outreach") or {}).items()
                if isinstance(v, dict) and v.get("sent") and str(v.get("sent_at") or "") > last]
        return rows, last

    def appraise_silence(self, context) -> None:
        """the mind: let an unanswered message reach her feelings even when she may not write again."""
        from .operator_channel import OperatorChannel
        from .runtime import MODE, may_publish
        if config.dry_run or MODE.get() != "live" or not may_publish():
            return
        channel = OperatorChannel()
        self._feel_silence(context, channel, self._unanswered(channel.load())[0])

    def bond_facts(self, *, just_talked: bool = False) -> Dict[str, Any]:
        """When they last wrote and what is possible now. Numbers only, never anything they said."""
        from .budget_manager import budget_manager
        from .mind_state import parse_time
        from .operator_channel import OperatorChannel
        state = OperatorChannel().load()
        now = dt.datetime.now(dt.timezone.utc)
        today = home_now().date().isoformat()

        def hours(stamp):
            at = parse_time(stamp) if stamp else None
            return round(max(0.0, (now - at).total_seconds() / 3600), 2) if at else None

        turns = [r for r in (state.get("turns") or {}).values() if isinstance(r, dict)]
        sent = [v for v in (state.get("outreach") or {}).values() if isinstance(v, dict) and v.get("sent")]
        sent_today = [v for v in sent if v.get("date") == today]
        near = [d["when"] for d in OperatorChannel().his_dates() if d["when"] in ("today", "tomorrow", "yesterday")]
        near.sort(key=("today", "tomorrow", "yesterday").index)
        unanswered, he_wrote = self._unanswered(state)
        since_him, since_her = hours(he_wrote), hours(max((str(v.get("sent_at") or "") for v in sent), default=""))
        can_message = bool(
            config.allow_spontaneous_telegram and not just_talked and not self.has_waiting_message(include_later=True) and state.get("checkins", "daily") != "off"
            and not any(r.get("stage") == "running" for r in turns)
            # How often she writes to him is hers (operator, 2026-12-21): 0 means no count, and that is the default.
            and len(sent_today) < (config.wakeup_max_telegram_per_day or math.inf)
            and len(unanswered) < (config.max_unanswered_spontaneous_telegram or math.inf))
        can_photo = bool(
            can_message and config.allow_images
            and sum(1 for v in sent_today if v.get("has_photo")) < (config.wakeup_max_telegram_photos_per_day or math.inf)
            and budget_manager.can_generate_image(counts_toward_limit=True)[0])
        return {"hours_since_he_wrote": since_him, "hours_since_you_wrote_him": since_her,
                "your_messages_he_has_not_answered": len(unanswered), "you_wrote_him_today": len(sent_today),
                **({"he_would_like_to_hear_about_your_day": True} if state.get("checkins", "daily") == "daily" and not sent_today else {}),
                **({"something_he_told_you_about_is": near[0]} if near and not sent_today else {}),
                "just_talked": just_talked, "can_message_him": can_message, "can_send_him_photo": can_photo}

    def reach_out(self, context, moment: Dict[str, Any], impulse: str = "", *, just_did: Optional[list] = None) -> bool:
        """the mind: her private side decides whether she writes to him now, and what."""
        from .generator import generator
        from .operator_channel import OperatorChannel
        from .runtime import MODE, may_publish
        if config.dry_run or MODE.get() != "live" or not may_publish():
            return False
        facts = self.bond_facts()
        if not facts["can_message_him"]:
            return False
        channel = OperatorChannel()
        thought = generator.think_of_him(context, moment, impulse, facts, just_did=just_did)
        if not thought:
            print("[Thoughts] No usable answer; nothing is written.")
            return False
        kept = channel.keep_thought(thought["thoughts"], thought["want"])
        # Counts only: logs may be shared.
        print(worded(f"[Thoughts] ⟦{len(thought['thoughts'])}⟧ about him; " + ("she wants something with a message." if thought["want"] else "kept to herself.")))
        if not thought["want"]:
            return False
        proposal = generator.draft_outreach(context, moment, impulse, facts, just_did=just_did, want=thought["want"])
        if not proposal:
            return False
        sent = self._deliver_outreach(context, channel, proposal, facts["can_send_him_photo"],
                                      home_now().date().isoformat(), facts["you_wrote_him_today"])
        if sent:
            channel.thought_was_sent(kept)
        return sent

    def _deliver_outreach(self, context, channel, proposal, can_photo, today, outreach_today) -> bool:
        """Send her own message or photo to him and record it only once it is delivered."""
        import hashlib
        from .generator import generator
        outreach_key = f"{today}:{outreach_today + 1}:{hashlib.sha256(proposal['message'].encode('utf-8')).hexdigest()[:10]}"
        previous = getattr(self, "action_identity", "")
        self.action_identity = "outreach:" + outreach_key
        sent = False
        sent_photo = False
        scene_desc = ""
        try:
            if proposal["photo"] and can_photo:
                scene_desc = generator.determine_image_scene(
                    proposal["message"],
                    context,
                    hint=proposal["photo_idea"] or proposal["message"],
                    image_kind=proposal["image_kind"],
                    private_only=True,
                )
                if not scene_desc:
                    return False
                scene_meta = dict(getattr(generator, "last_scene", {}) or {})
                scene_meta.setdefault("is_selfie", proposal["image_kind"] != "pov")
                img_bytes, _, _ = self._make_private_photo(
                    scene_desc, scene_meta, is_dry=False, counts_toward_limit=True,
                    purpose="spontaneous private image generation")
                if not img_bytes:
                    return False
                bubbles = self._split_bubbles(proposal["message"])
                sent = self.send_telegram_photo(img_bytes, caption=bubbles[0] if bubbles else proposal["message"], dry_run=False)
                if sent:
                    sent_photo = True
                    from .mind_state import wore
                    wore(scene_meta, private=True)
                    print("[Operator] Spontaneous Telegram photo sent.")
                    if len(bubbles) > 1:
                        self.action_identity = f"outreach:{outreach_key}:follow"
                        self.send_telegram_bubbles("\n||\n".join(bubbles[1:]), dry_run=False)
            else:
                sent = self.send_telegram_bubbles(proposal["message"], dry_run=False)
                if sent:
                    print("[Operator] Spontaneous Telegram message sent.")
        finally:
            self.action_identity = previous

        if not sent:
            return False

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        channel.record(
            "outreach",
            outreach_key,
            {
                "sent": True,
                "sent_at": now_iso,
                "date": today,
                "has_photo": sent_photo,
                "message": proposal["message"][:1200],
                "photo_scene": scene_desc[:300] if sent_photo else "",
            },
        )
        reply_record = proposal["message"] + (f"\n[you sent a private photo: {scene_desc[:200]}]" if sent_photo else "")
        from .operator_channel import SPONTANEOUS_INBOUND_MARKER
        channel.update(
            "spontaneous:" + outreach_key,
            inbound=SPONTANEOUS_INBOUND_MARKER,
            reply=reply_record,
            directive={"is_order": False},
            ack_sent=True,
            stage="done",
            spontaneous=True,
            created_at=now_iso,
            result={
                "success": True,
                "action_type": "SPONTANEOUS_TELEGRAM_PHOTO" if sent_photo else "SPONTANEOUS_TELEGRAM_MESSAGE",
                **({"photo_shows": scene_desc[:600]} if sent_photo else {}),
            },
        )
        try:
            from .continuity import learn_interaction
            learn_interaction("telegram:spontaneous:" + outreach_key, "",
                              proposal["message"] + (worded("\n[she sent him a photo]") if sent_photo else ""), "operator", scope="operator")
        except Exception as exc:
            print(worded(f"[Continuity] Her own message was not learned: ⟦{type(exc).__name__}⟧"))
        return True
