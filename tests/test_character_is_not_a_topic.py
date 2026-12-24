"""Her character text says who she is. What it mentions most is not all she talks about."""
import json
import unittest
from unittest.mock import patch

from agent import private_prompts
from agent.generator import generator
from agent.private_prompts import NOT_A_TOPIC

TEXTS = {"personality": "You love old trains.", "public_personality": "You love old trains in public."}


class TestCharacterIsNotATopic(unittest.TestCase):
    def setUp(self):
        for module in ("mind", "private_writing", "public_writing"):
            fake = patch(f"agent.{module}.private_prompt", side_effect=lambda name, default="": TEXTS.get(name, default), create=True)
            fake.start()
            self.addCleanup(fake.stop)
        fake = patch.object(private_prompts, "private_prompt", side_effect=lambda name, default="": TEXTS.get(name, default))
        fake.start()
        self.addCleanup(fake.stop)

    def follows(self, text, character):
        self.assertIn(character, text)
        self.assertIn(NOT_A_TOPIC, text[text.index(character):])

    def test_in_the_private_chat_and_in_public(self):
        from agent.context_engine import build_environment_context
        from agent.private_writing import _private_persona
        self.follows(_private_persona(), TEXTS["personality"])
        self.follows(generator._build_system_prompt(build_environment_context()), TEXTS["public_personality"])

    def test_when_she_decides_and_when_she_carries_out_an_order(self):
        from agent import mind
        seen = []
        with patch.object(generator, "call_orchestrator_llm", side_effect=lambda system, *a, **k: (seen.append(system), ("{}", "mock"))[1]), \
             patch.object(generator, "_call_operator_llm", side_effect=lambda system, *a, **k: (seen.append(system), ("{}", "mock"))[1]):
            mind.decide({})
            mind.choose_for_him("post something", {}, [])
        self.follows(seen[0], TEXTS["personality"])
        self.follows(seen[1], TEXTS["public_personality"])

    def test_it_names_no_subject_and_forbids_none(self):
        self.assertNotRegex(NOT_A_TOPIC.lower(), r"never|must|do not|don't|avoid|at most|per day")

    def test_without_a_character_nothing_is_added(self):
        from agent.private_writing import _private_persona
        with patch.dict(TEXTS, clear=True):
            self.assertNotIn(NOT_A_TOPIC, _private_persona())


if __name__ == "__main__":
    unittest.main()
