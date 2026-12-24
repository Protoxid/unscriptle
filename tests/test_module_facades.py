"""The large modules are split into parts; their old import paths must keep working, also for replacing a name."""
import ast
import pathlib
import sys
import types
import unittest
from unittest.mock import patch

from agent.facade import share


class TestFacade(unittest.TestCase):
    def setUp(self):
        self.part, self.whole = types.ModuleType("facade_part"), types.ModuleType("facade_whole")
        exec("limit = 1\nother = 'its own'\ndef read():\n    return limit, other", self.part.__dict__)
        self.whole.limit, self.whole.read, self.whole.other = self.part.limit, self.part.read, "different"
        for module in (self.part, self.whole):
            sys.modules[module.__name__] = module
            self.addCleanup(sys.modules.pop, module.__name__)
        share("facade_whole", self.part)

    def test_a_name_replaced_on_the_old_path_is_replaced_where_it_is_used_and_put_back(self):
        with patch("facade_whole.limit", 5):
            self.assertEqual(self.whole.read()[0], 5)
            with patch("facade_whole.limit", 9):
                self.assertEqual(self.whole.read()[0], 9)
            self.assertEqual(self.whole.read()[0], 5)
        self.assertEqual(self.whole.read()[0], 1)

    def test_a_different_value_under_the_same_name_is_left_alone(self):
        self.whole.other = "changed"
        self.assertEqual(self.part.other, "its own")

    def test_a_new_name_stays_on_the_old_path(self):
        self.whole.brand_new = 1
        self.assertFalse(hasattr(self.part, "brand_new"))


class TestSplitModules(unittest.TestCase):
    def test_a_name_replaced_in_the_runner_reaches_every_part_that_uses_it(self):
        from agent import runner, social_actions, tick, wakeup
        original = runner.memory_store
        with patch.object(runner, "memory_store") as replaced:
            for part in (social_actions, tick, wakeup):
                self.assertIs(part.memory_store, replaced)
        for part in (social_actions, tick, wakeup):
            self.assertIs(part.memory_store, original)

    def test_public_writing_does_not_import_private_writing(self):
        from agent import public_writing
        tree = ast.parse(pathlib.Path(public_writing.__file__).read_text(encoding="utf-8"))
        imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertNotIn("private_writing", imported)
        self.assertNotIn("operator_channel", imported)


if __name__ == "__main__":
    unittest.main()
