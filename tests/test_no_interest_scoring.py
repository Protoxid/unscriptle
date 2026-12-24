"""Nothing scores her subjects from likes and replies; what she talks about is hers."""

import pathlib
import unittest

from agent.generator import generator

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestNoInterestScoring(unittest.TestCase):
    def test_the_learning_feature_is_gone(self):
        self.assertFalse((ROOT / "agent/self_model.py").exists())
        for path in (ROOT / "agent").glob("*.py"):
            text = path.read_text(encoding="utf-8")
            for gone in ("self_model", "interest_weights", "habits_you_noticed", "[learning]"):
                self.assertNotIn(gone, text, path.name)

    def test_the_old_command_orders_nothing(self):
        self.assertNotEqual(generator.parse_operator_directive("/learning undo").get("action_type"), "LEARNING")


if __name__ == "__main__":
    unittest.main()
