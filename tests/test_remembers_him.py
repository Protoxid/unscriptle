"""What is coming up in his life stays with her until its day, and a small emoji on his message can be the whole answer."""

import contextlib
import datetime as dt
import io
import json
import pathlib
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from agent import privacy_guard
from agent.config import config
from agent.context_engine import build_environment_context, home_now
from agent.generator import generator
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode

CHAT = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
UTC = dt.timezone.utc


class ChannelCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.channel = OperatorChannel(pathlib.Path(folder.name) / "operator_channel.json", persist=lambda: None)
        patcher = patch("agent.operator_channel.OperatorChannel", side_effect=lambda *a, **k: self.channel)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.context, self.notifier = build_environment_context(), OperatorNotifier()


class TestHisDates(ChannelCase):
    def setUp(self):
        super().setUp()
        self.today = home_now().date()
        patcher = patch("agent.operator_channel.his_today", return_value=self.today)
        patcher.start()
        self.addCleanup(patcher.stop)

    def day(self, days):
        return (self.today + dt.timedelta(days=days)).isoformat()

    def he_mentions(self, *dates):
        answer = json.dumps({"feelings": {}, "his_dates": list(dates)})
        with execution_mode("live"), patch.object(generator, "_call_operator_llm", return_value=(answer, "m")) as call, \
                contextlib.redirect_stdout(io.StringIO()):
            OperatorNotifier._feel_about_message("HIS-MESSAGE", self.context, False)
        return call

    def test_a_day_he_mentions_is_there_when_she_writes(self):
        self.he_mentions({"id": None, "what": "job interview", "day": self.day(1)})
        prompt = generator._build_private_system_prompt(self.context)
        self.assertIn("job interview", prompt)
        self.assertIn("tomorrow", prompt)

    def test_it_can_move_or_be_called_off_without_being_kept_twice(self):
        self.he_mentions({"id": None, "what": "job interview", "day": self.day(1)})
        known = self.channel.his_dates(self.today)[0]
        self.assertIn(known["id"], self.he_mentions({"id": known["id"], "what": "job interview", "day": self.day(4)}).call_args.args[1])
        self.assertEqual([d["day"] for d in self.channel.his_dates(self.today)], [self.day(4)])
        self.he_mentions({"id": known["id"], "over": True})
        self.assertEqual(self.channel.his_dates(self.today), [])

    def test_a_day_long_gone_and_odd_answers_are_not_kept(self):
        self.he_mentions({"what": "old trip", "day": self.day(-30)}, {"what": "x", "day": "soon"}, "nonsense", {"day": self.day(1)})
        self.assertEqual(self.channel.his_dates(self.today), [])
        self.he_mentions({"what": "exam", "day": self.day(1)})
        self.assertEqual(self.channel.his_dates(self.today + dt.timedelta(days=2))[0]["when"], "yesterday")
        self.assertEqual(self.channel.his_dates(self.today + dt.timedelta(days=30)), [])

    def test_her_planning_only_learns_that_there_is_something(self):
        self.he_mentions({"what": "job interview", "day": self.day(0)})
        facts = self.notifier.bond_facts()
        self.assertEqual(facts["something_he_told_you_about_is"], "today")
        self.assertNotIn("interview", json.dumps(facts))
        self.channel.record("outreach", "o", {"sent": True, "sent_at": dt.datetime.now(UTC).isoformat(), "date": self.today.isoformat()})
        self.assertNotIn("something_he_told_you_about_is", self.notifier.bond_facts())

    def test_far_away_days_do_not_press(self):
        self.he_mentions({"what": "job interview", "day": self.day(9)})
        self.assertNotIn("something_he_told_you_about_is", self.notifier.bond_facts())

    def test_it_never_goes_public_and_goes_with_the_chat(self):
        self.he_mentions({"what": "knee surgery at the old hospital", "day": self.day(1)})
        self.assertTrue(privacy_guard.find("thinking about knee surgery at the old hospital"))
        self.channel.forget_conversation()
        self.assertEqual(self.channel.his_dates(self.today), [])


class TestReactions(ChannelCase):
    def answer(self, text, directive=CHAT):
        with patch.object(generator, "_call_operator_llm", return_value=(text, "m")):
            return generator.generate_operator_reply("lol", self.context, dict(directive))

    def test_she_can_answer_with_an_emoji_on_his_message(self):
        from agent.private_writing import REACTED
        self.assertEqual(self.answer("REACT 😂"), ("😂", REACTED))
        self.assertEqual(self.answer("react: ❤️"), ("❤", REACTED))

    def test_words_about_reacting_stay_words(self):
        for text in ("react how you want", "i didn't react 😂 at all"):
            self.assertEqual(self.answer(text)[0], text)

    def test_an_order_gets_words_and_never_the_bare_command(self):
        self.assertEqual(self.answer("REACT 👍", {**CHAT, "is_order": True, "action_type": "POST"})[0], "👍")

    def inbox(self, *sent):
        """His message comes in, she reacts with 😂; ``sent`` is what each Telegram call answers."""
        self.calls = []

        def post(method, body):
            self.calls.append((method, body))
            return sent[len(self.calls) - 1]
        item = {"update_id": 7, "message_id": 70, "text": "lol"}
        with execution_mode("live"), patch.object(config, "dry_run", False), patch("agent.runtime.may_publish", return_value=True), \
             patch.object(config, "telegram_bot_token", "t"), patch.object(config, "telegram_chat_id", "1"), \
             patch.object(self.notifier, "get_operator_messages", return_value=[item]), \
             patch.object(self.notifier, "_feel_about_message"), patch.object(self.notifier, "_forget_queued") as self.settled, \
             patch.object(self.notifier, "send_telegram_bubbles", return_value=True) as self.words, \
             patch.object(self.notifier, "_post", side_effect=post), patch("agent.continuity.learn_interaction"), \
             patch.object(generator, "parse_operator_directive", return_value=dict(CHAT)), \
             patch.object(generator, "_call_operator_llm", return_value=("REACT 😂", "m")) as self.asked, contextlib.redirect_stdout(io.StringIO()):
            self.notifier.process_operator_inbox(self.context, dry_run=False)
        return self.channel.load()["turns"]["7"]

    def test_the_emoji_goes_on_his_message(self):
        row = self.inbox(({"id": "set"}, None))
        self.assertEqual(self.calls, [("setMessageReaction", {"chat_id": "1", "message_id": 70, "reaction": [{"type": "emoji", "emoji": "😂"}]})])
        self.words.assert_not_called()
        self.assertEqual((row["stage"], row["reply"], row["reacted"]), ("done", "", "😂"))
        self.assertEqual(self.channel.history()[-1]["you_reacted_with"], "😂")

    def test_an_emoji_telegram_does_not_take_is_sent_as_a_message(self):
        from agent.delivery import NOT_SENT

        def refused(*_):
            self.notifier.last_refused = True
            return NOT_SENT, None
        with patch.object(self.notifier, "_react", side_effect=lambda *a, **k: bool(refused()) and False):
            row = self.inbox()
        self.words.assert_called_once()
        self.assertEqual((self.words.call_args.args[0], row["reply"], row["stage"]), ("😂", "😂", "done"))

    def test_without_a_connection_it_waits_and_is_not_chosen_again(self):
        row = self.inbox(({}, None))
        self.assertEqual((row["stage"], row["ack_sent"]), ("prepared", False))
        self.settled.assert_not_called()
        self.inbox(({"id": "set"}, None))
        self.asked.assert_not_called()
        self.assertEqual(self.channel.load()["turns"]["7"]["stage"], "done")

    def test_she_later_knows_that_she_only_reacted(self):
        from agent.llm_transport import _as_chat
        self.inbox(({"id": "set"}, None))
        system, turns, _ = _as_chat("S", json.dumps({"message": "so?", "recent_private_conversation": self.channel.history()}, ensure_ascii=False))
        self.assertIn("😂", system)
        self.assertNotIn("😂", json.dumps(turns, ensure_ascii=False))


class TestOneRequest(unittest.TestCase):
    def test_telegram_true_counts_as_received_and_a_refusal_is_known(self):
        notifier = OperatorNotifier()

        class Answer(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False
        with patch.object(config, "telegram_bot_token", "t"), contextlib.redirect_stdout(io.StringIO()):
            with patch("agent.telegram_transport.urllib.request.urlopen", return_value=Answer(b'{"ok":true,"result":true}')):
                self.assertTrue(notifier._post("setMessageReaction", {})[0].get("id"))
            error = urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b'{"ok":false,"description":"REACTION_INVALID"}'))
            with patch("agent.telegram_transport.urllib.request.urlopen", side_effect=error):
                self.assertTrue(notifier._post("setMessageReaction", {})[0].get("not_sent"))
            self.assertTrue(notifier.last_refused)


if __name__ == "__main__":
    unittest.main()
