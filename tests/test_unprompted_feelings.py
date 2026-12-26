"""Now and then a feeling comes over her that nothing brought on. Dice say when and how strongly; which one follows from who she is and
how things stand between them. It never says why, never replaces a feeling she has a reason for, and never leaves the private side."""
import contextlib
import datetime as dt
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent import unprompted, wakeup
from agent.config import config
from agent.generator import generator
from agent.state_manager import StateManager

NOW = dt.datetime(2026, 12, 26, 12, tzinfo=dt.timezone.utc)


class WithState(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "state.json"
        self.state = StateManager(self.file)

    def looked(self, hours):
        state = self.state.get_state()
        state.unprompted = {**state.unprompted, "at": (NOW - dt.timedelta(hours=hours)).isoformat()}

    def come(self, answer, strength=0.4, now=NOW):
        gen = MagicMock()
        gen._build_private_system_prompt.return_value = "WHO SHE IS AND HOW THINGS STAND."
        gen._call_operator_llm.return_value = (answer if isinstance(answer, (str, type(None))) else json.dumps(answer), "model")
        with contextlib.redirect_stdout(io.StringIO()) as out, patch.object(unprompted, "chance", return_value=strength):
            unprompted.come_over_her(object(), self.state, gen, now)
        self.printed = out.getvalue()
        return gen


class TestWhenOneComes(WithState):
    def test_dice_decide_and_zero_turns_it_off(self):
        with patch.object(config, "unprompted_feelings_per_day", 1.0), patch("agent.unprompted.random.random", return_value=0.3):
            self.assertIsNone(unprompted.chance(1))
            strength = unprompted.chance(24)
        self.assertTrue(0.05 < strength < 1)
        with patch.object(config, "unprompted_feelings_per_day", 0.0), patch("agent.unprompted.random.random", return_value=0.0):
            self.assertIsNone(unprompted.chance(1000))

    def test_the_first_look_only_starts_the_clock(self):
        gen = self.come({"feeling": "restless"})
        gen._call_operator_llm.assert_not_called()
        self.assertEqual(self.state.get_state().unprompted["at"], NOW.isoformat())

    def test_most_looks_bring_nothing_and_cost_nothing(self):
        self.looked(2)
        gen = self.come({"feeling": "restless"}, strength=None)
        gen._call_operator_llm.assert_not_called()
        self.assertEqual(self.state.get_state().emotions, {})
        self.assertEqual(self.state.get_state().unprompted["at"], NOW.isoformat())

    def test_the_clock_survives_a_restart(self):
        self.looked(2)
        self.come({"feeling": "restless"})
        again = StateManager(self.file).get_state().unprompted
        self.assertEqual((again["at"], again["before"]), (NOW.isoformat(), ["restless"]))


class TestWhichOne(WithState):
    def test_it_is_picked_from_who_she_is_and_how_things_stand(self):
        self.looked(5)
        gen = self.come({"feeling": "wistful"})
        system = gen._call_operator_llm.call_args.args[0]
        self.assertTrue(system.startswith("WHO SHE IS AND HOW THINGS STAND."))
        self.assertIn("0.4", system)

    def test_it_has_the_rolled_strength_and_no_made_up_reason(self):
        self.looked(5)
        self.come({"feeling": "Wistful", "level": 1, "because": "he left me", "lasts_hours": 3})
        felt = self.state.get_state().emotions["wistful"]
        self.assertEqual((felt["level"], felt["cause"]), (0.4, unprompted.NO_REASON))
        self.assertIn("half_life_hours", felt)

    def test_any_feeling_can_come_and_a_private_one_stays_private(self):
        self.looked(5)
        self.come({"feeling": "aroused"})
        self.assertIn("aroused", self.state.feelings_text("private"))
        self.assertNotIn("aroused", self.state.feelings_text("public"))
        self.assertNotIn("aroused", self.printed)

    def test_its_reason_is_never_given_in_public(self):
        self.looked(5)
        self.come({"feeling": "sad"})
        self.assertNotIn(unprompted.NO_REASON, self.state.feelings_text("public"))

    def test_a_feeling_she_has_a_reason_for_is_left_alone(self):
        self.state.record_feelings({"sad": 0.8}, "the shop closed", scope="public")
        before = dict(self.state.get_state().emotions["sad"])
        self.looked(5)
        self.come({"feeling": "sad"}, now=dt.datetime.now(dt.timezone.utc))
        self.assertEqual(self.state.get_state().emotions["sad"], before)

    def test_the_last_ones_are_shown_so_that_it_does_not_repeat(self):
        for feeling in ("a", "restless", "wistful", "giddy", "sad", "calm", "proud"):
            self.looked(5)
            gen = self.come({"feeling": feeling})
        self.assertEqual(json.loads(gen._call_operator_llm.call_args.args[1])["came_before"], ["restless", "wistful", "giddy", "sad", "calm"])

    def test_nothing_usable_changes_nothing_and_is_not_asked_again(self):
        for answer in (None, "no json", [], {"feeling": None}, {"feeling": "12 !!"}, {"feeling": ["sad"]}):
            self.looked(5)
            gen = self.come(answer)
            self.assertEqual(gen._call_operator_llm.call_count, 1, answer)
            self.assertEqual(self.state.get_state().emotions, {}, answer)
            self.assertEqual(self.state.get_state().unprompted["at"], NOW.isoformat())

    def test_a_failure_does_not_stop_her(self):
        self.looked(5)
        gen = MagicMock()
        gen._build_private_system_prompt.side_effect = RuntimeError("secret words")
        with contextlib.redirect_stdout(io.StringIO()) as out, patch.object(unprompted, "chance", return_value=0.4):
            unprompted.come_over_her(object(), self.state, gen, NOW)
        self.assertNotIn("secret words", out.getvalue())


class TestInHerDay(unittest.TestCase):
    def background(self, is_dry):
        context = MagicMock(circadian_phase="day")
        today = wakeup.home_now().date().isoformat()
        with patch("agent.state_manager.state_manager") as state, patch("agent.mind_state.mind_store") as store, \
             patch("agent.consolidator.consolidator"), patch.object(wakeup, "notifier"), patch.object(unprompted, "come_over_her") as come:
            state.get_state.return_value.last_consolidation_date = today
            store.return_value.load.return_value = {}
            wakeup._mind_background(context, is_dry)
            return come, context, state

    def test_it_can_come_whether_or_not_she_picks_up_her_phone(self):
        come, context, state = self.background(False)
        come.assert_called_once_with(context, state, generator)

    def test_a_dry_run_leaves_her_feelings_alone(self):
        self.background(True)[0].assert_not_called()


if __name__ == "__main__":
    unittest.main()
