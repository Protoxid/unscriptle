"""His waiting messages: each is understood once, answered or carried out, and kept until that is certain."""
from __future__ import annotations


from .persona import worded
from . import shutdown


def _not_yet(item) -> bool:
    """True while a message she chose to answer later is still before her time."""
    from datetime import datetime, timezone
    from .context_engine import parse_utc
    due = parse_utc(item.get("answer_after")) if isinstance(item, dict) else None
    return due is not None and due > datetime.now(timezone.utc)


class TelegramInbox:
    """His waiting messages: reading, answering and what they change."""

    @staticmethod
    def waiting_messages(include_later: bool = False) -> list:
        """Keys of his queued messages without an answer. Interrupted commands wait for review instead.

        Messages she chose to answer later count only from her time on, unless ``include_later``.
        """
        from .operator_channel import OperatorChannel
        from .storage import read_json
        from .vault import vault
        queue = read_json(vault.vault_dir / "telegram_inbox.json", {})
        if not queue:
            return []
        turns = OperatorChannel().load()["turns"]
        return [key for key, item in queue.items() if (turns.get(key) or {}).get("stage") != "running"
                and (include_later or not _not_yet(item))]

    def has_waiting_message(self, include_later: bool = False) -> bool:
        return bool(self.waiting_messages(include_later=include_later))

    @staticmethod
    def _answer_later(read, minutes):
        """She read these and answers at her own time: until then they wait, unread, in the durable queue."""
        from datetime import datetime, timedelta, timezone
        from .delivery import checkpoint
        from .storage import read_json, write_json
        from .vault import vault
        now = datetime.now(timezone.utc)
        queue_file = vault.vault_dir / "telegram_inbox.json"
        queue = read_json(queue_file, {})
        for key, heard in read:
            item = queue.get(key)
            if isinstance(item, dict):
                item.setdefault("first_read_at", now.isoformat())
                item["answer_after"] = (now + timedelta(minutes=minutes)).isoformat()
                item["heard"] = heard  # what she took in, so a photo is not looked at twice
        write_json(queue_file, queue)
        checkpoint()

    def _tell_him_later(self, channel, key, heard, line, his_messages=None):
        """The line she sends when she puts off her answer, once: one that may not have arrived is neither repeated nor
        remembered as said. It is a turn of its own; the answer still to come gets the message's own key."""
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        identity = self.action_identity
        self.action_identity = f"{identity}:later:{now}"
        try:
            sent = self.send_telegram_bubbles(line, dry_run=False)
        finally:
            self.action_identity = identity
        if sent:
            channel.update(f"later:{key}:{now}", inbound=heard, reply=line, directive={"is_order": False}, ack_sent=True,
                           stage="done", put_off=True, created_at=now, result={}, his_messages=his_messages or {})

    @staticmethod
    def _forget_queued(keys):
        """Remove answered messages from the durable queue."""
        from .delivery import checkpoint
        from .storage import read_json, write_json
        from .vault import vault
        queue_file=vault.vault_dir / "telegram_inbox.json"
        queue=read_json(queue_file,{})
        for key in keys:
            queue.pop(key,None)
        write_json(queue_file,queue)
        checkpoint()

    def _close_abandoned(self, channel, key, row):
        """This reply never goes out (he closed it, or Telegram does not accept it): no resend, no late order, and his
        later messages are no longer held up."""
        channel.update(key,stage="done",result={"status":"reply_abandoned"})
        self._forget_queued([key])
        if row["directive"].get("is_order"):
            self.operational_alert("operator_command_unconfirmed",dry_run=False)

    def _answer_from_records(self, incoming, item_key, is_dry):
        """Answer /health and /feelings from what is stored and return the other messages. No model, and not part of her conversation."""
        from . import health
        from .state_manager import state_manager
        answers={"/health":health.report,"/feelings":state_manager.feelings_list}
        command=lambda item: next((name for name in answers if health.is_command(item.get("text"),name)),None)
        asked=[i for i in incoming if command(i)]
        previous=getattr(self,"action_identity","")
        try:
            for item in asked:
                if shutdown.requested():
                    break
                self.action_identity="status:"+item_key(item)
                self.send_telegram_message(answers[command(item)](),dry_run=is_dry)
                if not is_dry:
                    self._forget_queued([item_key(item)])  # if it did not arrive, he simply asks again
        finally:
            self.action_identity=previous
        return [i for i in incoming if i not in asked]

    def _read_operator_heard(self, item, is_dry: bool) -> str:
        """Assemble what she takes in from one incoming Telegram item (words, photo, voice, or context notes)."""
        text = item.get("text", "")
        if item.get("heard"):
            return item["heard"]
        heard = self._with_photo(text, item.get("photo_file_id"), is_dry)
        transcribed = False
        if item.get("voice_file_id"):
            heard, transcribed = self._with_voice(
                heard,
                item.get("voice_file_id"),
                int(item.get("voice_duration") or 0),
                str(item.get("voice_suffix") or ".ogg"),
                is_dry,
            )
        if item.get("sent_you") and not transcribed:
            heard = "\n".join(part for part in (heard, item["sent_you"]) if part)
        if item.get("reply_to"):
            heard = "\n".join(part for part in (item["reply_to"], heard) if part)
        return heard

    def _prepare_operator_turn(
        self,
        channel,
        key: str,
        item: dict,
        unread: list,
        waiting: list,
        read_at: list,
        by_key: dict,
        context,
        actions_available: bool,
        is_dry: bool,
    ):
        """Parse, feel, draft, and durably stage a new operator turn. Returns ``(status, row)``."""
        from datetime import datetime, timezone
        from .generator import generator
        from .operator_channel import LIFE_CAPABILITIES
        from .private_writing import ANSWER_LATER, LEFT_UNANSWERED, REACTED

        text = item.get("text", "")
        # Only his own words can authorize anything; what she sees in a photo never does.
        directive = generator.parse_operator_directive(text) if text else {
            "is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
        directive["execution_available"] = actions_available or directive.get("action_type") in (*LIFE_CAPABILITIES, "SET_CHECKINS", "LIFE")
        heard = self._read_operator_heard(item, is_dry)
        if item.get("first_read_at"):
            read_at.append(item["first_read_at"])
        if key != unread[-1] and not directive.get("is_order") and not directive.get("needs_clarification"):
            waiting.append((key, heard))
            return "continue", None
        read = waiting + [(key, heard)]
        heard = "\n".join(said for _, said in read)
        # His own words by message, so that one he edits later is found again.
        his_messages = {str(i["message_id"]): str(i.get("text") or "") for k, _ in read if (i := by_key[k]).get("message_id") is not None}
        # No typing sign while she reads and decides: he sees it only once she has a reply to send.
        self._feel_about_message(heard, context, is_dry)
        reply, model = generator.generate_operator_reply(heard, context, directive=directive, read_before=min(read_at, default=None))
        reacted = reply if model == REACTED else ""
        if reacted:
            reply = ""
        # An order is never put off: then her choice is only not to write back, and the order goes ahead.
        later = model == ANSWER_LATER and not directive.get("is_order") and not directive.get("needs_clarification")
        left = model == LEFT_UNANSWERED or (model == ANSWER_LATER and not later and not reply)
        if later:
            if not is_dry:
                # Put off first: a crash while the line goes out must not make her read it afresh.
                self._answer_later(read, getattr(generator, "answer_later_minutes", None) or 5)
                if reply:
                    self._tell_him_later(channel, key, heard, reply, his_messages)
            waiting.clear()
            read_at.clear()
            return "continue", None
        if not reply and not left and not reacted:
            return "break", None
        # Left unanswered: nothing goes out, and the turn is settled as if her reply had.
        row = {
            "inbound": heard,
            "his_messages": his_messages,
            "directive": directive,
            "reply": reply,
            "stage": "prepared",
            "ack_sent": left,
            **({"left_unanswered": True} if left else {}),
            **({"reacted": reacted} if reacted else {}),
            "created_at": datetime.now(timezone.utc).isoformat(),
            **({"answers": [k for k, _ in waiting]} if waiting else {}),
        }
        if not is_dry:
            channel.update(key, **row)
            if waiting:
                self._forget_queued(row["answers"])
        waiting.clear()
        read_at.clear()
        return "ready", row

    def _send_operator_ack(self, channel, key: str, item: dict, row: dict, is_dry: bool) -> str:
        """Send her reaction or reply bubbles for a prepared turn. Returns ``'sent'``, ``'break'``, or ``'abandoned'``."""
        if row.get("ack_sent"):
            return "sent"
        if row.get("reacted"):
            if self._react(item.get("message_id"), row["reacted"], dry_run=is_dry):
                row["ack_sent"] = True
            elif not self.last_refused:
                return "break"
            else:  # Telegram takes only some emoji as a reaction; any other is a message of its own
                row.update(reply=row["reacted"], reacted="")
                if not is_dry:
                    channel.update(key, reply=row["reply"], reacted="")
        if not row.get("ack_sent") and not self.send_telegram_bubbles(row["reply"], dry_run=is_dry):
            if is_dry or True not in (self.last_abandoned, self.last_refused):
                return "break"
            self._close_abandoned(channel, key, row)
            return "abandoned"
        row["ack_sent"] = True
        if not is_dry:
            channel.update(key, ack_sent=True)
        return "sent"

    @staticmethod
    def _format_life_answer(directive: dict, is_dry: bool) -> str:
        """Format the ``/life`` summary or undo the most recent public life change."""
        from . import her_people
        from .life import LIFE_FACTS, journal
        from .memory_store import memory_store
        from .mind_state import mind_store

        j = journal()
        if directive["topic_hint"] == "undo" and not is_dry:
            return j.undo_change()
        ident = memory_store.get_identity()
        lines = [f"{what}: {ident.get(key) or 'not decided'}" for what, key in LIFE_FACTS.items()]
        lines.extend(j.format_details(everything=True))
        lines.extend(f"{line} (private)" for line in j.private_lines(everything=True))
        lines.extend("going on: " + t["about"] for t in j.load()["threads"])
        lines.extend(j.question_lines())
        lines.extend(her_people.lines(mind_store()))
        return "\n".join(lines)

    def _run_operator_order(
        self,
        channel,
        key: str,
        directive: dict,
        context,
        actions_available: bool,
        ensure_bluesky,
        is_dry: bool,
    ) -> dict:
        """Execute an authorized operator directive once and return its outcome dict."""
        from .operator_channel import BLUESKY_ACTIONS, LIFE_CAPABILITIES

        if not is_dry:
            channel.update(key, stage="running")
        action_type = directive.get("action_type")
        if action_type == "SET_CHECKINS":
            if not is_dry:
                channel.setting(directive["topic_hint"])
            result = {"success": True, "action_type": "SET_CHECKINS"}
            self.send_telegram_message("Check-ins: " + directive["topic_hint"], dry_run=is_dry)
        elif action_type == "LIFE":
            result = {"success": True, "action_type": "LIFE"}
            self.send_telegram_message(self._format_life_answer(directive, is_dry), dry_run=is_dry)
        elif not actions_available and action_type not in LIFE_CAPABILITIES:
            result = {"success": False, "action_type": action_type}
        elif action_type in BLUESKY_ACTIONS and not is_dry and ensure_bluesky is not None and not ensure_bluesky():
            result = {"success": False, "action_type": action_type}
        else:
            result = self.execute_operator_directive(directive, context, dry_run=is_dry)
        if result.get("needs_answer"):
            # She asked him which one he means; his next message may continue this order.
            directive["pending_action"] = action_type
            if not is_dry:
                channel.update(key, directive=directive)
        elif not result.get("success"):
            self.operational_alert("operator_command_unconfirmed", dry_run=is_dry)
        return result

    def _finalize_operator_turn(self, channel, key: str, row: dict, turn_started: float, is_dry: bool) -> None:
        """Record continuity learning, clear queue state, and record reply latency."""
        import time
        from . import diagnostics

        if is_dry:
            return
        from .continuity import learn_interaction
        outcome = row.get("result") or {}
        # A picture she sent is what keeps a promise to send one; the words alone don't show it.
        sent_photo = worded("\n[she sent him a photo]") if outcome.get("success") and outcome.get("photo_shows") else ""
        learned = "\n".join(p for p in (channel.corrections(), row["inbound"]) if p)
        learn_interaction("telegram:" + key, learned, row["reply"] + sent_photo, "operator", scope="operator")
        self._forget_queued([key])
        diagnostics.record_latency("telegram_reply", (time.monotonic() - turn_started) * 1000.0)

    def process_operator_inbox(self, context, dry_run=None, actions_available=True, ensure_bluesky=None):
        """Freeze each response and command stage before sending. Never rerun an interrupted command."""
        import time
        from .runtime import may_publish
        from .operator_channel import OperatorChannel
        from .bsky_client import bsky_client
        is_dry = bool(dry_run) or not may_publish()
        channel = OperatorChannel()
        incoming = self.get_operator_messages(dry_run=is_dry)
        processed = 0
        actions_available = actions_available and not any(r.get("stage") == "running" for r in channel.load()["turns"].values())
        previous_identity = getattr(self, "action_identity", "")
        previous_bsky = getattr(bsky_client, "action_identity", "")
        item_key = lambda item: str(item.get("update_id", item.get("message_id", "")))
        incoming = sorted(incoming, key=lambda x: x.get("update_id", 0))
        incoming = self._answer_from_records(incoming, item_key, is_dry)
        turns = {} if is_dry else channel.load()["turns"]
        # Already answered together with a later message.
        covered = {k for r in turns.values() for k in r.get("answers", [])}
        if covered & {item_key(i) for i in incoming}:
            self._forget_queued(covered)
            incoming = [i for i in incoming if item_key(i) not in covered]
        unread = [item_key(i) for i in incoming if item_key(i) not in turns]
        by_key = {item_key(i): i for i in incoming}
        latest = by_key.get(unread[-1]) if unread else None
        if latest is not None and _not_yet(latest):
            # She is answering these later, and he has not written since: they wait, unread, until her time.
            incoming = [i for i in incoming if item_key(i) not in unread]
            unread = []
        waiting = []  # earlier chat, answered with the next message
        read_at = []  # when she first read the ones she put off
        try:
            for item in incoming:
                if processed >= 3 or shutdown.requested():
                    break
                key = item_key(item)
                row = {} if is_dry else channel.load()["turns"].get(key, {})
                if row.get("stage") == "running":
                    self.operational_alert("operator_command_interrupted", dry_run=is_dry)
                    continue
                self.action_identity = "operator:" + key
                bsky_client.action_identity = self.action_identity
                turn_started = time.monotonic()
                if not row:
                    status, row = self._prepare_operator_turn(
                        channel, key, item, unread, waiting, read_at, by_key, context, actions_available, is_dry
                    )
                    if status == "continue":
                        continue
                    if status == "break":
                        break
                if row.get("stage") != "done":
                    ack_status = self._send_operator_ack(channel, key, item, row, is_dry)
                    if ack_status == "break":
                        break
                    if ack_status == "abandoned":
                        continue
                    directive = row["directive"]
                    result = (
                        self._run_operator_order(channel, key, directive, context, actions_available, ensure_bluesky, is_dry)
                        if directive.get("is_order")
                        else {}
                    )
                    row.update(stage="done", result={k: result.get(k) for k in ("success", "action_type", "uri", "photo_shows", "did", "told") if k in result})
                    if not is_dry:
                        channel.update(key, stage="done", result=row["result"])
                self._finalize_operator_turn(channel, key, row, turn_started, is_dry)
                processed += 1
        finally:
            self.action_identity = previous_identity
            bsky_client.action_identity = previous_bsky
        return processed

    def tell_life_changes(self, changed) -> None:
        """Note public changes she made to her life. Nothing is sent to him (his choice, 2026-12-21): /life shows them
        and /life undo takes back the latest."""
        print(worded(f"[Life] ⟦{len(changed or [])}⟧ public change(s) to her life; /life shows them."))

    @staticmethod
    def _feel_about_message(text, context, is_dry):
        """Let his message move her feelings before she answers (live only; never blocks the reply)."""
        from .runtime import may_publish
        if is_dry or not may_publish():
            return
        try:
            from .generator import generator
            from .state_manager import state_manager
            feelings, cause = generator.appraise_operator_message(text, context)
            print(worded(f"[Feelings] His message stirred ⟦{len(feelings)}⟧ feeling(s)."))  # count only: logs are public
            if feelings:
                state_manager.record_feelings(feelings, cause, scope="private")
            noticed = getattr(generator, "last_sense_of_him", None)
            own = getattr(generator, "last_own_answer", None) or {}
            from .operator_channel import OperatorChannel
            OperatorChannel().record_appraisal(
                update_sense=isinstance(noticed, dict),
                sense=noticed.get("sense") if isinstance(noticed, dict) else None,
                look_again_minutes=noticed.get("look_again_minutes") if isinstance(noticed, dict) else None,
                his_dates=noticed.get("his_dates") if isinstance(noticed, dict) else None,
                open_items=noticed.get("open_between_you") if isinstance(noticed, dict) else None,
                thoughts=[own.get("i_think"), own.get("i_feel_like")],
                reading_him=True,
            )
            moment = getattr(generator, "last_operator_moment", None)
            if isinstance(moment, dict) and moment.get("location") and moment.get("activity"):
                from .mind_state import mind_store
                mind_store().set_right_now(moment["location"], moment["activity"], "", private=True)
            if isinstance(getattr(generator, "last_put_on", None), str):
                from .mind_state import mind_store
                mind_store().put_on(generator.last_put_on, private=True)
            changes = getattr(generator, "last_life_changes", None)
            if isinstance(changes, list) and changes:
                from .life import checked_changes, journal
                applied = []
                for c in checked_changes(changes):
                    is_pub = not c["private"] and (c["remove"] or generator.is_public_safe({"life_change": [c["what"], c["now"]]}))
                    if journal().change_life(context.date_display, c["what"], c["now"], private=not is_pub, remove=c["remove"]):
                        if is_pub and not c["remove"]:
                            applied.append(c)
                if applied:
                    from .notifier import notifier
                    notifier.tell_life_changes(applied)
        except Exception as exc:
            print(f"[Feelings] Appraisal skipped: {type(exc).__name__}")
