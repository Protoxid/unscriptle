"""Her own sense of how he is: private, replaced with each message, there when she writes, and a reason to look sooner."""

import datetime as dt
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode
from agent.storage import read_json, write_json

CHAT = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
UTC = dt.timezone.utc


class SenseCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = pathlib.Path(folder.name) / "operator_channel.json"
        self.channel = OperatorChannel(self.path, persist=lambda: None)
        patcher = patch("agent.operator_channel.OperatorChannel", side_effect=lambda *a, **k: self.channel)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.context = build_environment_context()

    def he_writes(self, answer):
        with execution_mode("live"), patch.object(generator, "_call_operator_llm", return_value=(answer, "m")) as call, \
                patch("agent.state_manager.state_manager.record_feelings"):
            OperatorNotifier._feel_about_message("HIS-MESSAGE", self.context, False)
        return call


class TestSenseOfHim(SenseCase):
    def test_she_is_asked_about_him_and_not_only_about_herself(self):
        prompt = self.he_writes('{"feelings": {}}').call_args.args[0]
        self.assertIn('"him"', prompt)
        self.assertIn("leaves unsaid", prompt)

    def test_what_she_notices_is_there_when_she_writes_to_him(self):
        self.he_writes(json.dumps({"feelings": {}, "him": "SENSE-MARKER"}))
        with patch.object(generator, "_call_operator_llm", return_value=("hey", "m")) as call:
            generator.generate_operator_reply("HIS-MESSAGE", self.context, dict(CHAT))
            self.assertIn("SENSE-MARKER", call.call_args.args[0])
            self.assertIn("he did not say it", call.call_args.args[0])
            generator.draft_outreach(self.context, {"location": "home", "activity": "reading"}, "", {})
            self.assertIn("SENSE-MARKER", call.call_args.args[0])

    def test_each_message_is_read_anew(self):
        self.he_writes(json.dumps({"feelings": {}, "him": "SENSE-MARKER", "look_again_minutes": 25}))
        self.he_writes(json.dumps({"feelings": {}, "him": None}))
        self.assertEqual(self.channel.sense_of_him(), {})
        self.assertIsNone(self.channel.look_for_him_at())

    def test_an_unusable_answer_keeps_what_she_had_noticed(self):
        self.he_writes(json.dumps({"feelings": {}, "him": "SENSE-MARKER"}))
        self.he_writes("not json")
        self.assertEqual(self.channel.sense_of_him()["sense"], "SENSE-MARKER")

    def test_a_misshapen_sense_is_left_out(self):
        for odd in ({"x": 1}, ["a"], 3, "  ", "null"):
            self.he_writes(json.dumps({"feelings": {}, "him": odd, "look_again_minutes": "soon"}))
            self.assertEqual(self.channel.sense_of_him(), {})
            self.assertIsNone(self.channel.look_for_him_at())

    def test_when_she_wants_to_look_again_is_hers_within_the_usual_bounds(self):
        for asked, kept in ((40, 40), (1, 5), (99999, 1440)):
            self.he_writes(json.dumps({"feelings": {}, "him": "SENSE-MARKER", "look_again_minutes": asked}))
            minutes = (self.channel.look_for_him_at() - dt.datetime.now(UTC)).total_seconds() / 60
            self.assertAlmostEqual(minutes, kept, delta=0.5)

    def test_a_channel_from_before_still_loads(self):
        write_json(self.path, {"turns": {}, "checkins": "daily", "notes": {}, "alerts": {}})
        self.assertEqual(self.channel.sense_of_him(), {})
        self.assertIsNone(self.channel.look_for_him_at())
        self.assertNotIn("HOW HE SEEMED", generator._build_private_system_prompt(self.context))

    def test_a_fresh_start_forgets_it(self):
        self.he_writes(json.dumps({"feelings": {}, "him": "SENSE-MARKER", "look_again_minutes": 25}))
        self.channel.forget_conversation()
        self.assertNotIn("SENSE-MARKER", json.dumps(read_json(self.path, {})))
        self.assertIsNone(self.channel.look_for_him_at())


if __name__ == "__main__":
    unittest.main()
