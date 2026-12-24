"""What people do in a chat and language models do not: see it their own way, say little, and come back to what was left open.

The research behind it is in docs/HOW_IT_WORKS.md.
"""
import contextlib
import datetime as dt
import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent import health, privacy_guard
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode

UTC = dt.timezone.utc
CHAT = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
LONG = " ".join(f"word{n}" for n in range(30))


class ChatCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.channel = OperatorChannel(pathlib.Path(folder.name) / "operator_channel.json", persist=lambda: None)
        for patcher in (patch("agent.operator_channel.OperatorChannel", side_effect=lambda *a, **k: self.channel),
                        patch("agent.private_writing._memories_for", return_value=[]),
                        patch("agent.memory_index.recall_private", return_value=[])):
            patcher.start()
            self.addCleanup(patcher.stop)
        generator.last_own_answer = None
        self.addCleanup(setattr, generator, "last_own_answer", None)
        self.context = build_environment_context()

    def said(self, number, inbound, reply, **more):
        at = (dt.datetime.now(UTC) - dt.timedelta(minutes=60 - number)).isoformat()
        self.channel.update(str(number), inbound=inbound, reply=reply, ack_sent=True, stage="done", created_at=at, **more)

    def she_reads(self, message="HIS-MESSAGE", **noticed):
        answer = json.dumps({"feelings": {}, **noticed})
        with execution_mode("live"), patch.object(generator, "_call_operator_llm", return_value=(answer, "m")) as call, \
                contextlib.redirect_stdout(io.StringIO()):
            OperatorNotifier._feel_about_message(message, self.context, False)
        return call

    def she_answers(self, *drafts, message="HIS-MESSAGE", directive=CHAT):
        with patch.object(generator, "_call_operator_llm", side_effect=[(d, "m") for d in drafts]) as call:
            self.reply = generator.generate_operator_reply(message, self.context, dict(directive))[0]
        return call


class TestHerOwnView(ChatCase):
    def test_what_she_thinks_is_settled_before_she_writes(self):
        self.she_reads(i_think="the ending was the weak part, whatever he says")
        prompt = json.loads(self.she_answers("nah").call_args.args[1])
        self.assertEqual(prompt["what_you_think"], "the ending was the weak part, whatever he says")

    def test_a_view_on_one_message_is_not_taken_into_the_next(self):
        self.she_reads(i_think="OLD-VIEW")
        call = self.she_answers(LONG, message="ANOTHER-MESSAGE")
        self.assertNotIn("OLD-VIEW", str(call.call_args))
        self.assertEqual(self.reply, LONG)

    def test_no_view_and_odd_answers_leave_nothing(self):
        for odd in ({}, {"i_think": None}, {"i_think": "null"}, {"i_think": 5}, {"i_think": "  "}):
            self.she_reads(**odd)
            self.assertNotIn("what_you_think", json.loads(self.she_answers("ok").call_args.args[1]))


class TestHerOwnEar(ChatCase):
    """Whether her texts have begun to sound alike, and how, is hers to notice. The code names no habit."""

    def test_what_she_notices_about_her_texts_is_the_last_thing_she_reads(self):
        self.she_reads(my_last_texts="they all close like a door")
        prompt = json.loads(self.she_answers("nah").call_args.args[1])
        self.assertTrue(prompt["now"].endswith("What you noticed about your own last texts to him: they all close like a door"))

    def test_she_is_asked_in_the_open_without_a_list_of_habits(self):
        asked = self.she_reads().call_args.args[0]
        said = asked[asked.index('"my_last_texts"'):].split('>"')[0].lower()
        for named in ("full stop", "period", "question", "short", "long", "emoji", "lowercase", "sentence"):
            self.assertNotIn(named, said)

    def test_nothing_noticed_or_another_message_leaves_nothing(self):
        for odd in ({}, {"my_last_texts": None}, {"my_last_texts": "null"}, {"my_last_texts": 5}, {"my_last_texts": " "}):
            self.she_reads(**odd)
            self.assertNotIn("noticed", json.loads(self.she_answers("ok").call_args.args[1])["now"])
        self.she_reads(my_last_texts="OLD-EAR")
        self.assertNotIn("OLD-EAR", str(self.she_answers("ok", message="ANOTHER-MESSAGE").call_args))


class TestHerFeelingsDecide(ChatCase):
    """How she answers comes from how she feels. The code sets no length and never sends a draft back for one."""

    def test_what_her_feelings_make_her_want_is_there_when_she_writes(self):
        self.she_reads(i_feel_like="one word and then back under the blanket")
        prompt = json.loads(self.she_answers("nope").call_args.args[1])
        self.assertEqual(prompt["what_you_feel_like"], "one word and then back under the blanket")

    def test_it_belongs_to_that_message_only_and_may_be_nothing(self):
        self.she_reads(i_feel_like="OLD-WISH")
        self.assertNotIn("OLD-WISH", str(self.she_answers("ok", message="ANOTHER-MESSAGE").call_args))
        for odd in ({}, {"i_feel_like": None}, {"i_feel_like": "null"}, {"i_feel_like": 5}, {"i_feel_like": "  "}):
            self.she_reads(**odd)
            self.assertNotIn("what_you_feel_like", json.loads(self.she_answers("ok").call_args.args[1]))

    def test_no_length_is_set_for_her_and_no_draft_comes_back_for_it(self):
        for number in range(4):
            self.said(number, "hm ok", f"reply {number}")
        self.she_reads(i_feel_like="tell him everything")
        call = self.she_answers(LONG)
        self.assertEqual((call.call_count, self.reply), (1, LONG))
        self.assertNotIn("This one is small", str(call.call_args))


class TestLeftOpen(ChatCase):
    def prompt(self):
        return generator._build_private_system_prompt(self.context)

    def test_what_was_left_open_is_there_days_later_until_it_is_settled(self):
        self.she_reads(open_between_you=[{"id": None, "what": "he never said why he quit the band"}])
        (known,) = self.channel.open_between()
        self.assertIn("he never said why he quit the band", self.prompt())
        self.assertIn(known["id"], self.she_reads().call_args.args[1])
        self.she_reads(open_between_you=[{"id": known["id"], "what": "he quit the band, still not why"}])
        self.assertEqual([o["what"] for o in self.channel.open_between()], ["he quit the band, still not why"])
        self.she_reads(open_between_you=[{"id": known["id"], "over": True}])
        self.assertEqual(self.channel.open_between(), [])
        self.assertNotIn("quit the band", self.prompt())

    def test_the_same_thing_is_not_kept_twice_and_odd_rows_are_ignored(self):
        self.she_reads(open_between_you=[{"what": "the bet"}, {"what": "The bet"}, {"what": 4}, "nonsense", {"id": "made-up", "over": True}, {"what": " "}])
        self.assertEqual([o["what"] for o in self.channel.open_between()], ["The bet"])  # as she put it last
        self.she_reads(open_between_you="nothing")
        self.assertEqual(len(self.channel.open_between()), 1)

    def test_it_wears_off_and_the_oldest_makes_room(self):
        from agent.operator_channel import OPEN_DAYS, OPEN_KEPT
        self.channel.keep_open([{"what": f"thing {n}"} for n in range(OPEN_KEPT + 2)])
        self.assertEqual([o["what"] for o in self.channel.open_between()], [f"thing {n}" for n in range(2, OPEN_KEPT + 2)])
        self.assertEqual(self.channel.open_between(dt.datetime.now(UTC) + dt.timedelta(days=OPEN_DAYS + 1)), [])

    def test_it_never_goes_public_and_goes_with_the_chat(self):
        self.she_reads(open_between_you=[{"what": "whether his brother pays back the harbour loan"}])
        self.assertTrue(privacy_guard.find("wondering whether his brother pays back the harbour loan"))
        self.channel.forget_conversation()
        self.assertEqual(self.channel.open_between(), [])

    def test_forgetting_since_a_time_takes_only_what_came_after(self):
        from agent import forget
        self.channel.keep_open([{"what": "before"}])
        data = self.channel.load()
        data["open_between"][0]["at"] = "2026-12-01T00:00:00+00:00"
        self.channel.path.write_text(json.dumps(data), encoding="utf-8")
        self.channel.keep_open([{"what": "after"}])
        forget.chat(self.channel, dt.datetime(2026, 12, 10, tzinfo=UTC))
        self.assertEqual([o["what"] for o in self.channel.load()["open_between"]], ["before"])


class TestNothingIsForced(ChatCase):
    def test_no_rule_tells_her_how_to_take_a_goodbye(self):
        self.assertNotIn("hold him back", generator._build_private_system_prompt(self.context))


class TestHowItGoes(ChatCase):
    def test_health_shows_the_shape_of_the_chat_and_none_of_its_words(self):
        self.said(1, "so tired today", LONG)
        self.said(2, "ok", "come here you")
        self.said(3, "haha", "", reacted="😂")
        self.said(4, "[you messaged him on your own]", "SECRETWORD", spontaneous=True)
        report = health.report()
        self.assertIn("her texts to you, last 7 days: 3, usually 3 words (yours 1), 2 of 3 at most 5 words", report)
        self.assertIn("only an emoji 1, left unanswered 0", report)
        self.assertNotIn("SECRETWORD", report)

    def test_health_without_a_chat(self):
        self.assertIn("her texts to you, last 7 days: 0", health.report())


if __name__ == "__main__":
    unittest.main()
