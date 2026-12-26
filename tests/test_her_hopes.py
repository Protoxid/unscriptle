"""Her own long hopes: hers to form, change or let go; she starts with none and nothing is preset."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.mind_state import MindStateStore


class HerHopesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MindStateStore(Path(self.tmp.name) / "mind_state.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_she_starts_with_none(self):
        self.assertEqual(self.store.hopes(), [])

    def test_she_forms_changes_and_lets_go_of_her_hopes(self):
        self.store.change_hopes([{"id": None, "hope": "open a small studio one day", "over": False},
                                 {"id": None, "hope": "learn to draw hands", "over": False}])
        studio, hands = self.store.hopes()
        self.assertEqual(studio["hope"], "open a small studio one day")
        self.assertTrue(studio["id"] and studio["since"])

        self.store.change_hopes([{"id": studio["id"], "hope": "teach in someone else's studio first", "over": False},
                                 {"id": hands["id"], "over": True}])

        (now,) = self.store.hopes()
        self.assertEqual((now["id"], now["hope"], now["since"]), (studio["id"], "teach in someone else's studio first", studio["since"]))
        self.assertEqual([h["hope"] for h in self.store.load()["old_hopes"]], ["learn to draw hands"])

    def test_an_empty_hope_or_ending_an_unknown_one_changes_nothing(self):
        self.store.change_hopes([{"id": "made_up", "over": True}, {"id": None, "hope": "  ", "over": False},
                                 {"id": None, "hope": 5}])
        self.assertEqual(self.store.hopes(), [])

    def test_a_new_hope_with_an_id_she_made_up_is_still_kept(self):
        self.store.change_hopes([{"id": "new", "hope": "see the sea in winter", "over": False}])
        (hope,) = self.store.hopes()
        self.assertEqual(hope["hope"], "see the sea in winter")
        self.assertNotEqual(hope["id"], "new")

    def test_her_telegram_side_sees_her_hopes(self):
        from agent.generator import generator
        self.store.change_hopes([{"id": None, "hope": "open a small studio one day", "over": False}])
        with patch("agent.mind_state.mind_store", return_value=self.store):
            text = generator._private_life_block([])
        self.assertIn("open a small studio one day", text)


class HopesInHerWakeupTest(unittest.TestCase):
    def test_the_wakeup_asks_for_her_hopes_and_keeps_him_out_of_them(self):
        from agent import mind
        self.assertIn("hopes:[{id:", mind.FORMAT)
        self.assertIn("keep him out of right_now.location, right_now.activity, right_now.wearing, thread_notes, hopes,", " ".join(mind.HIM.split()))

    def test_only_public_safe_new_hopes_are_kept_and_letting_go_needs_no_check(self):
        from agent import mind
        store = MagicMock()
        gen = MagicMock()
        gen.is_public_safe.side_effect = lambda d: "secret" not in str(d)
        rows = [{"id": None, "hope": "open a studio", "over": False}, {"id": None, "hope": "a secret one", "over": False},
                {"id": "h1", "over": True}]
        mind._keep_hopes(rows, store, gen)
        store.change_hopes.assert_called_once_with([rows[0], rows[2]])


if __name__ == "__main__":
    unittest.main()
