"""
tests/test_state_manager.py — her saved state keeps feelings she decided, and nothing fills or drains by itself.
"""

import json
import tempfile
import pathlib
import unittest

from agent.state_manager import StateManager


class TestStateManager(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.state_file = pathlib.Path(self.tmp_dir.name) / "test_state.json"
        self.manager = StateManager(self.state_file)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_default_state_has_no_preset_mood_or_energy(self):
        st = self.manager.get_state()
        self.assertEqual(st.mood_descriptor, "")
        self.assertTrue(self.state_file.exists())
        saved = json.loads(self.state_file.read_text(encoding="utf-8"))
        for gone in ("social_battery", "physical_fatigue", "financial_awareness", "creative_drive"):
            self.assertNotIn(gone, saved)

    def test_old_saved_energy_values_are_ignored(self):
        self.state_file.write_text(json.dumps({"social_battery": 0.1, "physical_fatigue": 0.9,
                                               "mood_descriptor": "", "emotions": {}}), encoding="utf-8")
        line = StateManager(self.state_file).format_prompt_state()
        self.assertNotIn("tired", line)
        self.assertNotIn("energy", line)

    def test_feelings_she_records_set_her_mood(self):
        self.manager.record_feelings({"amused": 0.7}, "a good reply", scope="public")
        self.assertIn("amused", self.manager.get_state().mood_descriptor)
        self.assertIn("amused", self.manager.format_prompt_state())


if __name__ == "__main__":
    unittest.main()
