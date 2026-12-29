"""Private chat: waiting messages answered together, feelings that can settle, and his words kept apart from hers."""

import contextlib
import datetime as dt
from datetime import datetime, timedelta, timezone
import json
import pathlib
import tempfile
import threading
import time
import unittest
from unittest.mock import DEFAULT, patch

from agent import emotions
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode
from agent.storage import read_json, write_json

CHAT = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
NOW = dt.datetime(2026, 12, 16, 3, 0, tzinfo=dt.timezone.utc)


class TestHerOwnOlderTexts(unittest.TestCase):
    def test_an_older_reply_over_160_characters_goes_back_as_its_opening(self):
        from agent.private_writing import _without_her_habits
        long = "that was a good one. " + "and then it went on for a while " * 6
        shown = _without_her_habits([{"inbound": "a", "reply": long}, {"inbound": "b", "reply": long}])
        self.assertTrue(160 < len(long) < 280)
        self.assertEqual([r["reply"] for r in shown], ["that was a good one", long.strip()])


    def rows(self, *ago):
        return [{"when": when, "inbound": f"HIS-{n}", "reply": f"HER-{n}", "result": {"success": True} if n == 0 else {}}
                for n, when in enumerate(ago)]

    def test_only_the_chat_they_are_in_is_shown_in_her_own_words(self):
        from agent.private_writing import _chat_now
        now, earlier = _chat_now(self.rows("2 days ago", "3 hours ago", "9 minutes ago", "8 minutes ago", "7 minutes ago", "2 minutes ago", "just now"))
        self.assertEqual([r["reply"] for r in now], ["HER-3", "HER-4", "HER-5", "HER-6"])
        self.assertNotIn("HER-", json.dumps(earlier))
        self.assertEqual([r["he_said"] for r in earlier], ["HIS-0", "HIS-1", "HIS-2"])
        self.assertEqual(earlier[0]["what_you_did"], {"success": True})

    def test_after_a_pause_she_still_knows_what_he_answers_to(self):
        from agent.private_writing import _chat_now
        now, earlier = _chat_now(self.rows("3 days ago", "2 days ago", "5 hours ago"))
        self.assertEqual([r["reply"] for r in now], ["HER-1", "HER-2"])
        self.assertEqual([r["he_said"] for r in earlier], ["HIS-0"])

    def test_her_messages_he_did_not_answer_stay_hers_and_not_his(self):
        from agent.operator_channel import SPONTANEOUS_INBOUND_MARKER
        from agent.private_writing import _chat_now
        _, earlier = _chat_now([{"when": "2 days ago", "inbound": SPONTANEOUS_INBOUND_MARKER, "reply": "HER", "spontaneous": True},
                                {"when": "1 day ago", "inbound": "hey", "reply": "hi"}])
        self.assertEqual(earlier, [])

    def test_the_way_she_told_him_something_earlier_is_left_out_too(self):
        from agent.private_writing import _chat_now
        rows = self.rows("2 weeks ago", "2 days ago", "just now")
        rows[0]["result"] = {"success": True, "did": ["looked up: ferry times"], "told": "HER-WORDS"}
        _, earlier = _chat_now(rows)
        self.assertEqual(earlier[0]["what_you_did"], {"success": True, "did": ["looked up: ferry times"]})

    def test_every_message_to_him_gets_only_the_chat_they_are_in(self):
        import agent.operator_channel as oc
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        rows = self.rows("2 days ago", "1 day ago", "8 hours ago", "just now")
        writes = {
            "reply": lambda: generator.generate_operator_reply("hey", ctx, {"is_order": False}),
            "found": lambda: generator.tell_what_she_found("q", [{"url": "https://a.test", "title": "t", "text": "x"}], ctx),
            "note": lambda: generator.generate_operator_note("posted", ctx),
        }
        for name, write in writes.items():
            with self.subTest(name), patch.object(oc.OperatorChannel, "history", return_value=rows), \
                 patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
                 patch("agent.continuity.ContinuityStore.context", return_value=[]), \
                 patch.object(generator, "_call_operator_llm", return_value=("ok then", "m")) as call:
                write()
                sent = call.call_args_list[0].args[1]
                self.assertIn("HER-3", sent)
                self.assertNotIn("HER-0", sent)
                self.assertNotIn("HER-1", sent)

    def test_she_may_change_the_subject(self):
        from agent.voice import PRIVATE_TEXTING_VOICE
        self.assertIn("change the subject", PRIVATE_TEXTING_VOICE)


class TestTypingWhileSheWrites(unittest.TestCase):
    def setUp(self):
        self.notifier = OperatorNotifier()
        self.typed = []
        self.enough = threading.Event()

    def note(self, *_):
        self.typed.append(1)
        if len(self.typed) >= 3:
            self.enough.set()

    def test_it_is_renewed_until_the_reply_is_there_and_then_stops(self):
        with patch("agent.telegram_transport.TYPING_EVERY_SECONDS", 0.01), patch("agent.runtime.may_publish", return_value=True), \
             patch.object(self.notifier, "bot_token", "t"), patch.object(self.notifier, "chat_id", "c"), \
             patch.object(self.notifier, "_send_typing_action", side_effect=self.note):
            with self.notifier.typing(False):
                self.assertTrue(self.enough.wait(5))
            count = len(self.typed)
            time.sleep(0.05)
        self.assertEqual(len(self.typed), count)

    def test_a_dry_run_shows_nothing(self):
        with patch.object(self.notifier, "bot_token", "t"), patch.object(self.notifier, "chat_id", "c"), \
             patch.object(self.notifier, "_send_typing_action", side_effect=self.note):
            with self.notifier.typing(True):
                time.sleep(0.02)
        self.assertEqual(self.typed, [])


class TestWaitingMessages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.queue = self.dir / "telegram_inbox.json"
        self.channel = OperatorChannel(self.dir / "operator.json", persist=lambda: None)
        self.notifier = OperatorNotifier()
        self.context = build_environment_context()

    def run_inbox(self, texts, reply="ok", sent=True, model="mock", on_send=None, queued=None, minutes=None):
        """Process ``texts`` ({update_id: text}); texts starting with "do " are orders. Returns (draft, send, execute).

        ``queued`` adds stored fields to a queued message ({update_id: {...}}); ``minutes`` is her answer-later choice.
        """
        write_json(self.queue, {str(k): {"update_id": k, "text": t, **(queued or {}).get(k, {})} for k, t in texts.items()})

        def parse(text):
            if text.startswith("do "):
                return {**CHAT, "is_order": True, "action_type": "PUBLISH_TEXT_POST", "topic_hint": text}
            return dict(CHAT)
        with contextlib.ExitStack() as stack:
            on = stack.enter_context
            on(execution_mode("live"))
            on(patch("agent.operator_channel.OperatorChannel", return_value=self.channel))
            on(patch("agent.vault.vault.vault_dir", self.dir))
            on(patch("agent.delivery.checkpoint"))
            on(patch("agent.continuity.learn_interaction"))
            on(patch.object(self.notifier, "get_operator_messages", side_effect=lambda **k: list(read_json(self.queue, {}).values())))
            on(patch.object(self.notifier, "_feel_about_message"))
            on(patch.object(self.notifier, "operational_alert"))
            on(patch.object(generator, "parse_operator_directive", side_effect=parse))
            on(patch.object(generator, "answer_later_minutes", minutes, create=True))
            draft = on(patch.object(generator, "generate_operator_reply", return_value=(reply, model)))
            send = on(patch.object(self.notifier, "send_telegram_message", side_effect=on_send) if on_send
                      else patch.object(self.notifier, "send_telegram_message", return_value=sent))
            execute = on(patch.object(self.notifier, "execute_operator_directive", return_value={"success": True}))
            self.notifier.process_operator_inbox(self.context)
        return draft, send, execute

    def watch_typing(self, reply, model="mock"):
        """What he sees, in order: the typing sign and her message. Drafting shows him nothing."""
        seen = []

        @contextlib.contextmanager
        def typing(_):
            seen.append("typing while she decides")
            yield
        with patch("agent.runtime.may_publish", return_value=True), \
             patch.object(self.notifier, "bot_token", "t"), patch.object(self.notifier, "chat_id", "c"), \
             patch.object(self.notifier, "typing", typing), \
             patch.object(self.notifier, "_send_typing_action", side_effect=lambda *a: seen.append("typing")), \
             patch("agent.telegram_transport.time.sleep"):
            self.run_inbox({1: "hi"}, reply=reply, model=model, on_send=lambda *a, **k: seen.append("message") or True)
        return seen

    def test_he_sees_her_typing_only_once_she_has_something_to_send(self):
        self.assertEqual(self.watch_typing("ok then"), ["typing", "message"])

    def test_no_typing_sign_when_she_leaves_it_unanswered(self):
        from agent.private_writing import LEFT_UNANSWERED
        self.assertEqual(self.watch_typing("", LEFT_UNANSWERED), [])

    def test_a_stop_finishes_the_current_order_and_leaves_the_next_one_waiting(self):
        from agent import shutdown
        self.addCleanup(shutdown.reset)
        with patch.object(self.channel, "update", wraps=self.channel.update) as update:
            update.side_effect = lambda key, **row: (shutdown.request() if row.get("stage") == "done" else None) or DEFAULT
            _, _, execute = self.run_inbox({1: "do one", 2: "do two"})
        self.assertEqual([c.args[0]["topic_hint"] for c in execute.call_args_list], ["do one"])
        self.assertEqual(self.channel.load()["turns"]["1"]["stage"], "done")
        self.assertEqual(list(read_json(self.queue, {})), ["2"])

    def test_chat_waiting_together_gets_one_answer(self):
        draft, send, _ = self.run_inbox({1: "i was out", 2: "you never ask me anything", 3: "you know me?"})
        self.assertEqual([c.args[0] for c in draft.call_args_list], ["i was out\nyou never ask me anything\nyou know me?"])
        send.assert_called_once()
        self.assertEqual(read_json(self.queue, {}), {})
        self.assertEqual(list(self.channel.load()["turns"]), ["3"])

    def test_every_order_is_still_handled_on_its_own_words(self):
        draft, _, execute = self.run_inbox({1: "hey", 2: "do one", 3: "do two", 4: "thanks"})
        self.assertEqual([c.args[0] for c in draft.call_args_list], ["hey\ndo one", "do two", "thanks"])
        self.assertEqual([c.args[0]["topic_hint"] for c in execute.call_args_list], ["do one", "do two"])

    def test_nothing_is_lost_when_no_answer_comes_back(self):
        self.run_inbox({1: "a", 2: "b"}, reply="")
        self.assertEqual(set(read_json(self.queue, {})), {"1", "2"})
        self.assertEqual(self.channel.load()["turns"], {})

    def test_a_restart_does_not_answer_a_covered_message_again(self):
        self.run_inbox({1: "a", 2: "b"}, sent=False)
        self.assertEqual(self.channel.load()["turns"]["2"]["answers"], ["1"])
        draft, send, _ = self.run_inbox({1: "a", 2: "b"})  # message 1 is still queued, as after a crash
        draft.assert_not_called()
        send.assert_called_once()
        self.assertEqual(read_json(self.queue, {}), {})


class TestLeavingHisMessageUnanswered(TestWaitingMessages):
    """Like anyone, she can leave a message of his unanswered; she is not made to type something to every one."""

    def test_nothing_is_sent_and_the_message_is_settled(self):
        from agent.private_writing import LEFT_UNANSWERED
        with patch.object(self.notifier, "send_telegram_bubbles") as bubbles:
            _, send, _ = self.run_inbox({1: "you can't"}, reply="", model=LEFT_UNANSWERED)
        bubbles.assert_not_called()
        send.assert_not_called()
        self.assertEqual(read_json(self.queue, {}), {})
        row = self.channel.load()["turns"]["1"]
        self.assertEqual((row["stage"], row["reply"], row["left_unanswered"]), ("done", "", True))

    def test_she_knows_afterwards_that_she_left_it_unanswered(self):
        from agent.private_writing import LEFT_UNANSWERED
        self.run_inbox({1: "you can't"}, reply="", model=LEFT_UNANSWERED)
        self.assertEqual([(h["inbound"], h["reply"], h.get("left_unanswered")) for h in self.channel.history()],
                         [("you can't", "", True)])

    def test_an_order_still_goes_ahead(self):
        from agent.private_writing import LEFT_UNANSWERED
        _, _, execute = self.run_inbox({1: "do one"}, reply="", model=LEFT_UNANSWERED)
        execute.assert_called_once()
        self.assertEqual(self.channel.load()["turns"]["1"]["stage"], "done")

    def test_a_failed_draft_is_still_tried_again_later(self):
        self.run_inbox({1: "a"}, reply="", model="failed")
        self.assertEqual(set(read_json(self.queue, {})), {"1"})
        self.assertEqual(self.channel.load()["turns"], {})


def _in(minutes):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


class TestAnsweringLater(TestWaitingMessages):
    """She may answer when she wants: a message waits, unread, until the time she chose or until he writes again."""

    def waiting(self, include_later=False):
        with patch("agent.operator_channel.OperatorChannel", return_value=self.channel), \
             patch("agent.vault.vault.vault_dir", self.dir):
            return self.notifier.waiting_messages(include_later=include_later)

    def test_nothing_is_sent_and_the_message_waits_for_her_time(self):
        from agent.private_writing import ANSWER_LATER
        before = datetime.now(timezone.utc)
        _, send, _ = self.run_inbox({1: "hey"}, reply="", model=ANSWER_LATER, minutes=40)
        send.assert_not_called()
        self.assertEqual(self.channel.load()["turns"], {})
        item = read_json(self.queue, {})["1"]
        due = datetime.fromisoformat(item["answer_after"]) - before
        self.assertTrue(timedelta(minutes=39) < due < timedelta(minutes=41))
        self.assertEqual(item["heard"], "hey")
        self.assertIn("first_read_at", item)
        self.assertEqual(self.waiting(), [])  # the daemon does not keep trying it
        self.assertEqual(self.waiting(include_later=True), ["1"])  # but she does not write to him as if nothing came

    def test_before_her_time_it_is_not_read_again(self):
        draft, send, _ = self.run_inbox({1: "hey"}, queued={1: {"answer_after": _in(20), "first_read_at": _in(-5)}})
        draft.assert_not_called()
        send.assert_not_called()
        self.assertEqual(set(read_json(self.queue, {})), {"1"})

    def test_at_her_time_she_reads_it_again_knowing_she_put_it_off(self):
        draft, send, _ = self.run_inbox({1: "hey"}, reply="sorry, was busy",
                                        queued={1: {"answer_after": _in(-1), "first_read_at": _in(-41), "heard": "hey"}})
        self.assertEqual(draft.call_args.args[0], "hey")
        self.assertTrue(draft.call_args.kwargs["read_before"])
        send.assert_called_once()
        self.assertEqual(read_json(self.queue, {}), {})

    def test_when_he_writes_again_she_reads_both_at_once(self):
        draft, send, _ = self.run_inbox({1: "hey", 2: "you there?"}, reply="here",
                                        queued={1: {"answer_after": _in(30), "first_read_at": _in(-3), "heard": "hey"}})
        self.assertEqual(draft.call_args.args[0], "hey\nyou there?")
        send.assert_called_once()
        self.assertEqual(read_json(self.queue, {}), {})

    def put_off(self, line="can't talk, on the bus", **more):
        from agent.private_writing import ANSWER_LATER
        return self.run_inbox({1: "hey"}, reply=line, model=ANSWER_LATER, minutes=40, **more)

    def test_a_short_line_goes_out_at_once_and_his_message_still_waits_for_her_time(self):
        _, send, _ = self.put_off()
        self.assertEqual([c.args[0] for c in send.call_args_list], ["can't talk, on the bus"])
        self.assertIn("answer_after", read_json(self.queue, {})["1"])
        self.assertNotIn("1", self.channel.load()["turns"])  # the real answer is still to come
        self.assertEqual(self.waiting(), [])

    def test_she_remembers_the_line_she_sent(self):
        self.put_off()
        self.assertEqual([(h["inbound"], h["reply"], h.get("you_put_off_answering")) for h in self.channel.history()],
                         [("hey", "can't talk, on the bus", True)])

    def test_a_line_that_did_not_arrive_is_not_repeated_or_remembered_as_said(self):
        _, send, _ = self.put_off(sent=False)
        send.assert_called_once()
        self.assertEqual(self.channel.history(), [])
        draft, send, _ = self.run_inbox({1: "hey"}, queued={1: read_json(self.queue, {})["1"]})
        draft.assert_not_called()
        send.assert_not_called()

    def test_his_message_is_put_off_before_the_line_goes_out(self):
        """A crash while sending must not make her read it afresh and send a second line."""
        seen = []
        self.put_off(on_send=lambda *a, **k: seen.append("answer_after" in read_json(self.queue, {})["1"]) or True)
        self.assertEqual(seen, [True])

    def test_the_same_line_on_another_day_is_a_delivery_of_its_own(self):
        seen = []
        for _ in range(2):
            self.put_off(on_send=lambda *a, **k: seen.append(self.notifier.action_identity) or True)
        self.assertEqual(len(set(seen)), 2)
        self.assertNotIn("operator:1", seen)  # nor is it taken for the answer itself

    def test_her_real_answer_still_comes_after_the_line(self):
        self.put_off()
        _, send, _ = self.run_inbox({1: "hey"}, reply="ok home now", queued={1: {"answer_after": _in(-1), "first_read_at": _in(-41), "heard": "hey"}})
        self.assertEqual([c.args[0] for c in send.call_args_list], ["ok home now"])
        self.assertEqual([h["reply"] for h in self.channel.history()], ["can't talk, on the bus", "ok home now"])
        self.assertEqual(read_json(self.queue, {}), {})

    def test_a_line_to_an_order_is_simply_her_reply_to_it(self):
        from agent.private_writing import ANSWER_LATER
        _, send, execute = self.run_inbox({1: "do one"}, reply="in a bit", model=ANSWER_LATER, minutes=40)
        self.assertEqual([c.args[0] for c in send.call_args_list], ["in a bit"])
        execute.assert_called_once()
        self.assertFalse(self.channel.load()["turns"]["1"].get("left_unanswered"))

    def test_an_order_is_never_put_off(self):
        from agent.private_writing import ANSWER_LATER
        _, _, execute = self.run_inbox({1: "do one"}, reply="", model=ANSWER_LATER, minutes=40)
        execute.assert_called_once()
        self.assertEqual(read_json(self.queue, {}), {})


class TestMadeUpMarkers(unittest.TestCase):
    """A local model ended a text with [PHOTO_SENT] when a photo was due (operator, 2026-12-29). Nobody types that."""

    def drafts(self, *texts, directive=None):
        with patch.object(OperatorChannel, "history", return_value=[]), \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_operator_llm", side_effect=[(t, "m") for t in texts]) as call:
            return generator.generate_operator_reply("send me one", build_environment_context(), directive or dict(CHAT)), call

    ORDER = {**CHAT, "is_order": True, "action_type": "SEND_PRIVATE_PHOTO", "topic_hint": "x"}

    def test_the_marker_never_goes_out(self):
        for marker in ("[PHOTO_SENT]", "[Photo sent]", "[image: her on the sofa]", "**[SELFIE_ATTACHED]**", "[SEND_PRIVATE_PHOTO]", "[selfie]"):
            for between in ("\n\n", " ", "\n||\n"):
                with self.subTest(marker=marker, between=between):
                    (text, _), _ = self.drafts(f"One second...{between}{marker}", directive=self.ORDER)
                    self.assertEqual(text, "One second...")

    def test_brackets_she_types_herself_stay(self):
        for text in ("[edit: typo]", "he said [quote] and left", "it's [OK]", "arr[0] is wrong", "i took a photo [badly]", "[] <3"):
            self.assertEqual(self.drafts(text)[0][0], text)

    def test_only_a_marker_for_a_photo_that_is_due_means_no_words(self):
        from agent.private_writing import LEFT_UNANSWERED
        self.assertEqual(self.drafts("[PHOTO_SENT]", directive=self.ORDER)[0], ("", LEFT_UNANSWERED))

    def test_without_a_photo_coming_she_writes_it_again(self):
        (text, _), call = self.drafts("here you go\n\n[PHOTO_SENT]", "not now, i look terrible")
        self.assertEqual(text, "not now, i look terrible")
        self.assertIn("none is being made", call.call_args.args[0])
        self.assertEqual(self.drafts("[PHOTO_SENT]", "nah")[0][0], "nah")

    def test_one_that_went_out_before_is_not_shown_to_her_again(self):
        from agent.private_writing import _without_her_habits
        rows = [{"inbound": "a", "reply": "One second...\n\n[PHOTO_SENT]"}, {"inbound": "b", "reply": "[PHOTO_SENT]"}]
        self.assertEqual([r["reply"] for r in _without_her_habits(rows)], ["One second...", ""])


class TestHerChoiceNotToAnswer(unittest.TestCase):
    def draft(self, text, directive=None):
        with patch.object(OperatorChannel, "history", return_value=[]), \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=(text, "m")) as call:
            out = generator.generate_operator_reply("you can't", build_environment_context(), directive or dict(CHAT))
        return out, call.call_args.args[0]

    def test_the_choice_is_offered_as_something_anyone_can_do(self):
        from agent.private_writing import NO_REPLY
        _, system = self.draft("fine")
        self.assertIn(NO_REPLY, system)

    def test_her_choice_comes_back_as_silence_and_is_never_sent_as_text(self):
        from agent.private_writing import LEFT_UNANSWERED, NO_REPLY
        for text in (NO_REPLY, f" {NO_REPLY.lower()}. ", f"{NO_REPLY}\n"):
            with self.subTest(text=text):
                self.assertEqual(self.draft(text)[0], ("", LEFT_UNANSWERED))

    def test_every_way_she_may_write_later_is_her_choice_and_never_sent_as_text(self):
        from agent.private_writing import _later_minutes
        for text, minutes in (("LATER 40", 40), ("LATER", 60), ("LATER 1h", 60), ("LATER: in 30", 30),
                              ("later, 2 hours", 120), ("LATER 90 minutes.", 90), ("LATER 2", 5), ("LATER 99999", 1440)):
            self.assertEqual(_later_minutes(text), minutes, text)
        for text in ("later", "Later babe, at work", "talk later 5", "see you later"):
            self.assertIsNone(_later_minutes(text), text)

    def test_answering_later_is_offered_only_when_he_asks_for_nothing(self):
        from agent.private_writing import LATER
        self.assertIn(LATER, self.draft("fine")[1])
        order = {**CHAT, "is_order": True, "action_type": "PUBLISH_TEXT_POST", "topic_hint": "x"}
        self.assertNotIn(f"only {LATER}", self.draft("fine", order)[1])

    def test_her_later_choice_comes_back_with_the_minutes_and_is_never_sent(self):
        from agent.private_writing import ANSWER_LATER, LATER
        for text, minutes in ((f"{LATER} 40", 40), (f" {LATER.lower()} 90 minutes.", 90), (f"{LATER} 2", 5), (f"{LATER} 99999", 1440)):
            with self.subTest(text=text):
                self.assertEqual(self.draft(text)[0], ("", ANSWER_LATER))
                self.assertEqual(generator.answer_later_minutes, minutes)

    def test_she_may_put_a_line_to_him_after_the_minutes(self):
        from agent.private_writing import ANSWER_LATER, LATER
        for text, minutes, line in ((f"{LATER} 40 can't talk, on the bus", 40, "can't talk, on the bus"),
                                    (f"{LATER} 2 hours: in a meeting", 120, "in a meeting"),
                                    (f"{LATER} 90\nmom's here", 90, "mom's here"),
                                    (f"{LATER}: 30 - driving", 30, "driving"),
                                    (f"{LATER}: phone's dying", 60, "phone's dying")):
            with self.subTest(text=text):
                self.assertEqual(self.draft(text)[0], (line, ANSWER_LATER))
                self.assertEqual(generator.answer_later_minutes, minutes)

    def test_the_line_is_offered_and_not_asked_for(self):
        from agent.private_writing import LATER
        system = self.draft("fine")[1]
        self.assertIn("If you want him to know", system)
        self.assertIn(f"only {LATER}", system)

    def test_a_line_that_may_not_be_sent_leaves_her_silent_until_later(self):
        from agent.private_writing import ANSWER_LATER, LATER
        with patch("agent.private_writing.validator.validate_outgoing_text", return_value=(False, "", "no")):
            self.assertEqual(self.draft(f"{LATER} 40 something")[0], ("", ANSWER_LATER))
        self.assertEqual(generator.answer_later_minutes, 40)

    def test_when_she_reads_it_again_she_knows_what_she_told_him(self):
        row = {"when": "50 minutes ago", "inbound": "hey", "reply": "on the bus", "result": {}, "you_put_off_answering": True}
        with patch.object(OperatorChannel, "history", return_value=[row]), \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=("hi", "m")) as call:
            generator.generate_operator_reply("hey", build_environment_context(), dict(CHAT), read_before=_in(-50))
        self.assertIn("on the bus", json.loads(call.call_args.args[1])["you_read_it_before"])

    def test_she_knows_when_she_first_read_it(self):
        with patch.object(OperatorChannel, "history", return_value=[]), \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=("hi", "m")) as call:
            generator.generate_operator_reply("hey", build_environment_context(), dict(CHAT), read_before=_in(-50))
        self.assertIn("50 minutes ago", json.loads(call.call_args.args[1])["you_read_it_before"])

    def test_a_message_that_only_mentions_it_is_an_ordinary_reply(self):
        from agent.private_writing import NO_REPLY
        reply, model = self.draft(f"i almost wrote {NO_REPLY} at you")[0]
        self.assertIn("almost", reply)
        self.assertEqual(model, "m")


class TestBubbles(unittest.TestCase):
    def test_any_line_of_bars_splits_and_no_words_are_lost(self):
        split = OperatorNotifier._split_bubbles
        self.assertEqual(split("a\n||\nb"), ["a", "b"])
        self.assertEqual(split("a\n|||\nb\n |||| \nc"), ["a", "b", "c"])
        self.assertEqual(split("a\n|||\nb\n|||\nc\n|||\nd\n|||\ne"), ["a", "b", "c", "d", "e"])
        self.assertEqual(split("\n||\n".join("abcdefgh")), ["a", "b", "c", "d", "e", "f\ng\nh"])
        self.assertEqual(split("a\n||\n||\nb\n||"), ["a", "b"])
        self.assertEqual(split("this || that"), ["this || that"])

    def test_bars_in_front_of_a_bubble_split_it_too(self):
        split = OperatorNotifier._split_bubbles
        self.assertEqual(split("night. sleep well\n\n|| don't be a stranger\n||i'll be here"),
                         ["night. sleep well", "don't be a stranger", "i'll be here"])

    def test_a_blank_line_splits_bubbles_and_a_single_line_break_does_not(self):
        split = OperatorNotifier._split_bubbles
        self.assertEqual(split("just woke up\n\nwhat are you doing"), ["just woke up", "what are you doing"])
        self.assertEqual(split("a\n \n\nb\n||\nc"), ["a", "b", "c"])
        self.assertEqual(split("one line\nand the next"), ["one line\nand the next"])
        self.assertEqual(split("\n\n".join("abcdefgh")), ["a", "b", "c", "d", "e", "f\ng\nh"])
        self.assertEqual(split("  \n\n "), [])

    def test_chunk_telegram_text_preserves_content_under_limit(self):
        chunk = OperatorNotifier._chunk_telegram_text
        self.assertEqual(chunk("short text", limit=50), ["short text"])

        text = "first paragraph words here\n\nsecond paragraph stays intact\nline two\n\nthird line with extra words"
        parts = chunk(text, limit=40)
        self.assertTrue(len(parts) >= 3)
        self.assertTrue(all(part and len(part) <= 40 for part in parts))
        self.assertEqual(" ".join(parts).split(), text.split())

        solid = "x" * 95
        solid_parts = chunk(solid, limit=40)
        self.assertEqual(solid_parts, ["x" * 40, "x" * 40, "x" * 15])

    def test_oversized_telegram_message_chunks_into_outbox_under_limit(self):
        from agent.config import config
        notifier = OperatorNotifier()
        notifier.action_identity = "op:77"
        long_text = "\n\n".join(f"paragraph {i}: " + ("word " * 120) for i in range(10))
        self.assertGreater(len(long_text), 4096)

        calls = []

        def fake_send(self_outbox, key, endpoint, payload, transport, lookup=None, *, idempotent=False):
            calls.append((key, endpoint, payload["text"]))
            return {"id": len(calls)}

        with execution_mode("live"), \
                patch.object(config, "telegram_bot_token", "tok"), \
                patch.object(config, "telegram_chat_id", "123"), \
                patch.object(notifier, "_log_to_outbox"), \
                patch("agent.delivery.Outbox.send", autospec=True, side_effect=fake_send):
            ok = notifier.send_telegram_message(long_text, dry_run=False)

        self.assertTrue(ok)
        self.assertGreater(len(calls), 1)
        self.assertEqual(len({key for key, _, _ in calls}), len(calls))
        self.assertTrue(all(endpoint == "telegram.sendMessage" and len(txt) <= OperatorNotifier.TELEGRAM_MAX_CHARS for _, endpoint, txt in calls))
        self.assertEqual(" ".join(txt for _, _, txt in calls).split(), long_text.split())
        self.assertEqual(notifier.action_identity, "op:77")


class TestFeelingsAreHers(unittest.TestCase):
    def appraise(self, answer):
        with patch.object(generator, "_call_operator_llm", return_value=(answer, "m")) as call:
            return generator.appraise_operator_message("stop it", build_environment_context()), call

    def test_feeling_nothing_is_an_answer_and_not_asked_again(self):
        result, call = self.appraise('{"feelings": {}}')
        self.assertEqual(result, ({}, ""))
        call.assert_called_once()

    def test_she_can_end_a_feeling(self):
        (feelings, cause), _ = self.appraise('{"feelings": {"jealous": 0}, "because": "he told me to stop"}')
        self.assertEqual((feelings, cause), ({"jealous": 0.0}, "he told me to stop"))
        state = emotions.feel({}, "jealous", 0.8, "he was out", "private", NOW)
        self.assertEqual(emotions.apply_appraisal(state, feelings, cause, "private", NOW), {})
        raw = json.dumps({"feelings": [{"feeling": "bored", "level": 0, "about": "life"}]})
        with patch.object(generator, "_call_llm", return_value=(raw, "m")):
            self.assertEqual(generator.appraise_moment({"world": "snow"}, build_environment_context()), [({"bored": 0.0}, "", "public")])

    def test_the_prompt_prescribes_no_reaction(self):
        _, call = self.appraise('{"feelings": {}}')
        task = call.call_args.args[0].split("TASK:")[-1]
        self.assertIn("entirely yours to decide", task)
        for scripted in ("1 to 4", "breakup", "jealous", "coolness", "0.7"):
            self.assertNotIn(scripted, task)


class TestHisWordsAreHis(unittest.TestCase):
    def test_prompts_separate_what_he_said_from_what_she_imagined(self):
        context = build_environment_context()
        answer = json.dumps({"feelings": {"calm": 0.2}, "because": "he said hi"})
        with patch.object(generator, "_call_operator_llm", return_value=(answer, "m")) as call:
            generator.appraise_operator_message("hi", context)
        self.assertIn("no guesses", call.call_args.args[0])
        self.assertIn("how strong it is now", call.call_args.args[0])
        with patch.object(generator, "_call_operator_llm", return_value=("hey", "m")) as call:
            generator.generate_operator_reply("hi", context, dict(CHAT))
        self.assertIn("is not something he said or did", call.call_args_list[0].args[0])


if __name__ == "__main__":
    unittest.main()
