"""Before she writes to him on her own she thinks it through, and a message goes out only when it is for something.

Without that step the writer had only the scene she was in and described it. What she wants, and whether she wants anything, is hers.
"""
import contextlib
import datetime as dt
import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent import forget
from agent.config import config
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.notifier import OperatorNotifier
from agent.operator_channel import THOUGHTS_KEPT, OperatorChannel
from agent.runtime import execution_mode

UTC = dt.timezone.utc
MOMENT = {"location": "THE-RIVERBANK", "activity": "SKIPPING-STONES", "inner_thought": "INNER"}
THOUGHT = {"thoughts": ["the stone sank", "he went quiet when I asked about his brother", "I let it go too fast"],
           "want": "to know how it is with his brother"}


class ThoughtCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.channel = OperatorChannel(self.root / "operator_channel.json", persist=lambda: None)
        for patcher in (patch("agent.operator_channel.OperatorChannel", side_effect=lambda *a, **k: self.channel),
                        patch("agent.private_writing._memories_for", return_value=[]), patch("agent.memory_index.recall_private", return_value=[]),
                        patch("agent.continuity.learn_interaction"), patch("agent.vault.vault.vault_dir", self.root),
                        patch.object(config, "dry_run", False)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(setattr, generator, "last_own_answer", None)
        self.notifier = OperatorNotifier()
        self.context = build_environment_context()

    def he_wrote(self, key, text="HIS-WORDS", minutes=0):
        self.channel.update(key, inbound=text, reply="hm", ack_sent=True, stage="done",
                            created_at=(dt.datetime.now(UTC) - dt.timedelta(minutes=minutes)).isoformat())

    def reach(self, *answers, impulse="a stone sank", delivered=True):
        """Her wakeup reaches the point where she may write; ``answers`` are the model's, in order."""
        said = [(a if isinstance(a, str) else json.dumps(a), "m") for a in answers]
        self.log = io.StringIO()
        with execution_mode("live"), patch.object(generator, "_call_operator_llm", side_effect=said) as self.call, \
                patch.object(self.notifier, "send_telegram_message", return_value=delivered) as self.send, contextlib.redirect_stdout(self.log):
            return self.notifier.reach_out(self.context, dict(MOMENT), impulse)

    def asked(self, number):
        """(instructions, data) of the model call with this number."""
        return self.call.call_args_list[number].args[:2]


class TestThinkingFirst(ThoughtCase):
    def test_what_she_wants_is_settled_before_she_writes_and_reaches_the_writer(self):
        self.assertTrue(self.reach(THOUGHT, "how's your brother, really?"))
        self.assertEqual(self.call.call_count, 2)
        self.assertIn(THOUGHT["want"], json.loads(self.asked(1)[1])["chat_turn_prompt"])
        self.send.assert_called_once()

    def test_a_thought_that_leads_nowhere_near_him_stays_hers(self):
        for nothing in (None, "", "null", " None ", 5):
            with self.subTest(nothing):
                self.assertFalse(self.reach({**THOUGHT, "want": nothing}))
                self.assertEqual(self.call.call_count, 1)  # nobody writes a message that is for nothing
                self.send.assert_not_called()
        self.assertEqual(self.channel.load()["outreach"], {})

    def test_the_scene_goes_into_the_thinking_not_into_the_message(self):
        with patch.object(generator, "_build_private_system_prompt", return_value="SYS"):
            self.reach(THOUGHT, "how's your brother?")
        for part in ("THE-RIVERBANK", "SKIPPING-STONES", "a stone sank"):
            self.assertIn(part, self.asked(0)[1])
            self.assertNotIn(part, "".join(self.asked(1)))
        for thought in THOUGHT["thoughts"]:  # how she got there is hers; he gets what she makes of it
            self.assertNotIn(thought, "".join(self.asked(1)))

    def test_she_thinks_with_their_conversation_in_view(self):
        self.he_wrote("1", "my brother called again")
        self.reach({**THOUGHT, "want": None})
        self.assertIn("my brother called again", self.asked(0)[1])

    def test_an_unusable_answer_is_asked_once_more_and_then_nothing_is_sent(self):
        self.assertTrue(self.reach("not json", THOUGHT, "how's your brother?"))
        self.assertFalse(self.reach("not json", {"want": "x"}))
        self.assertFalse(self.reach({"thoughts": "a string"}, {"thoughts": []}))
        self.send.assert_not_called()

    def test_she_may_still_change_her_mind_while_writing(self):
        self.assertFalse(self.reach(THOUGHT, "SKIP"))
        self.assertEqual(self.channel.earlier_thoughts()[-1]["what_came_of_it"], "you kept it to yourself")

    def test_the_log_carries_no_thought(self):
        self.reach(THOUGHT, "how's your brother?")
        for private in ("brother", "stone"):
            self.assertNotIn(private, self.log.getvalue())

    def test_the_question_sets_no_topic_quota_or_sample(self):
        with patch.object(generator, "_build_private_system_prompt", return_value=""):
            self.reach({**THOUGHT, "want": None})
        said = self.asked(0)[0].lower()
        for scripted in ("for example", "such as", "e.g.", "at least", "must", "always", "miss him", "love"):
            self.assertNotIn(scripted, said)


class TestThoughtsGoOn(ThoughtCase):
    def test_the_next_one_goes_on_from_the_ones_before(self):
        self.reach({**THOUGHT, "want": None})
        self.reach({**THOUGHT, "want": None})
        before = json.loads(self.asked(0)[1])["your_earlier_thoughts"]
        self.assertEqual([row["thoughts"] for row in before], [THOUGHT["thoughts"]])
        self.assertEqual(before[0]["what_came_of_it"], "you kept it to yourself")

    def test_she_knows_whether_he_came_back_to_what_she_wrote(self):
        self.he_wrote("1", minutes=60)
        self.reach(THOUGHT, "how's your brother?")
        self.assertEqual(self.channel.earlier_thoughts()[-1]["what_came_of_it"], "you wrote to him; nothing from him since")
        self.he_wrote("2")
        self.assertEqual(self.channel.earlier_thoughts()[-1]["what_came_of_it"], "you wrote to him; he has written since")

    def test_a_message_that_did_not_arrive_does_not_count_as_written(self):
        self.assertFalse(self.reach(THOUGHT, "how's your brother?", delivered=False))
        self.assertEqual(self.channel.earlier_thoughts()[-1]["what_came_of_it"], "you kept it to yourself")

    def test_what_she_thought_about_his_message_is_part_of_it(self):
        answer = json.dumps({"feelings": {}, "i_think": "he is dodging", "i_feel_like": "ask again another day"})
        with execution_mode("live"), patch.object(generator, "_call_operator_llm", return_value=(answer, "m")), contextlib.redirect_stdout(io.StringIO()):
            OperatorNotifier._feel_about_message("all fine", self.context, False)
        self.assertEqual(self.channel.earlier_thoughts()[-1]["thoughts"], ["he is dodging", "ask again another day"])
        self.assertEqual(self.channel.earlier_thoughts()[-1]["what_came_of_it"], "you thought it while reading a message of his")

    def test_only_the_latest_are_kept_and_old_ones_wear_off(self):
        for number in range(THOUGHTS_KEPT + 3):
            self.channel.keep_thought([f"t{number}"])
        kept = [row["thoughts"][0] for row in self.channel.earlier_thoughts()]
        self.assertEqual((len(kept), kept[-1]), (THOUGHTS_KEPT, f"t{THOUGHTS_KEPT + 2}"))
        self.assertEqual(self.channel.earlier_thoughts(now=dt.datetime.now(UTC) + dt.timedelta(days=60)), [])


class TestHisAnswer(ThoughtCase):
    """When he answers a message of hers she still knows what she had wanted with it."""

    def test_she_reads_and_answers_him_knowing_why_she_had_written(self):
        self.reach(THOUGHT, "how's your brother?")
        with execution_mode("live"), patch.object(generator, "_call_operator_llm", return_value=('{"feelings": {}}', "m")) as read, \
                contextlib.redirect_stdout(io.StringIO()):
            OperatorNotifier._feel_about_message("better", self.context, False)
        self.assertEqual(json.loads(read.call_args.args[1])["you_had_written_him_because"], THOUGHT["want"])
        with patch.object(generator, "_call_operator_llm", return_value=("good", "m")) as wrote:
            generator.generate_operator_reply("better", self.context, {})
        self.assertEqual(json.loads(wrote.call_args.args[1])["you_had_written_him_because"], THOUGHT["want"])

    def test_it_is_gone_once_they_have_talked(self):
        self.reach(THOUGHT, "how's your brother?")
        self.he_wrote("2")
        self.assertEqual(self.channel.why_she_wrote(), "")
        with patch.object(generator, "_call_operator_llm", return_value=("good", "m")) as wrote:
            generator.generate_operator_reply("and you?", self.context, {})
        self.assertNotIn("you_had_written_him_because", json.loads(wrote.call_args.args[1]))


class TestTheyStayPrivate(ThoughtCase):
    def test_a_public_text_is_compared_with_them(self):
        from agent import privacy_guard
        self.reach(THOUGHT, "hey")
        found = str(privacy_guard._collect(False, False).texts)
        for private in (*THOUGHT["thoughts"], THOUGHT["want"]):
            self.assertIn(private, found)

    def test_a_fresh_start_forgets_them(self):
        self.reach(THOUGHT, "hey")
        self.channel.forget_conversation()
        self.assertNotIn("brother", json.dumps(self.channel.load()))

    def test_forgetting_since_a_moment_takes_only_the_later_ones(self):
        self.channel.keep_thought(["EARLIER"])
        cutoff = dt.datetime.now(UTC)
        self.reach(THOUGHT, "hey")
        forget.chat(self.channel, cutoff)
        left = json.dumps(self.channel.load())
        self.assertIn("EARLIER", left)
        self.assertNotIn("brother", left)


if __name__ == "__main__":
    unittest.main()
