"""The phone taking a selfie is out of frame, except when a mirror reflects it."""

import re
import unittest
from unittest.mock import patch

from agent.image_engine import ImageEngine
from agent.visual_identity import build_image_prompt

PHONE = re.compile(r"(?i)\b\w*phone\b")


class TestSelfiePhoneVisibility(unittest.TestCase):


    def test_scene_writer_is_told_when_the_phone_is_visible(self):
        from agent.context_engine import build_environment_context
        from agent.generator import generator
        with patch.object(generator, "_call_llm", return_value=("{}", "mock")) as call, \
             patch("agent.life.LifeJournal.snapshot", return_value={}):
            generator.determine_image_scene("just woke up", build_environment_context(), image_kind="selfie")
        self.assertIn("phone only in a mirror selfie", call.call_args.args[0])

    def test_scene_writer_is_asked_for_the_time_of_day_and_not_for_a_lamp(self):
        from agent.context_engine import build_environment_context
        from agent.generator import generator
        with patch.object(generator, "_call_llm", return_value=("{}", "mock")) as call, \
             patch("agent.life.LifeJournal.snapshot", return_value={}):
            generator.determine_image_scene("can't sleep", build_environment_context(), image_kind="selfie")
        sys_prompt = call.call_args.args[0]
        self.assertIn("where the light comes from at this hour", sys_prompt)
        self.assertIn("real ambient light", sys_prompt.lower())
        self.assertIn("avoid ai photography buzzwords", sys_prompt.lower())


if __name__ == "__main__":
    unittest.main()
