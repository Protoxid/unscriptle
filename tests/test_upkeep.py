"""Upkeep: her feed is saved once per look, old unread posts go, hidden problems are counted, spending has readable names."""

import contextlib
import datetime as dt
import io
import pathlib
import re
import tempfile
import unittest
from unittest.mock import patch

from agent import diagnostics, health
from agent.continuity import ContinuityStore

ROOT = pathlib.Path(__file__).resolve().parent.parent


def post(n, text=None):
    return {"post": {"uri": f"at://p/{n}", "record": {"text": text or f"post number {n}"}, "author": {"did": f"did:{n}"}}}


class TestFeedMemory(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.saves = []
        self.store = ContinuityStore(pathlib.Path(folder.name) / "continuity.json", checkpoint=lambda: self.saves.append(1))
        patcher = patch("agent.continuity.ContinuityStore", return_value=self.store)
        patcher.start()
        self.addCleanup(patcher.stop)

    def look(self, *items):
        from agent.wakeup import _remember_observations
        with contextlib.redirect_stdout(io.StringIO()):
            _remember_observations(list(items))

    def texts(self):
        return {e["text"] for e in self.store.load()["events"].values()}

    def age(self, days):
        data = self.store.load()
        for event in data["events"].values():
            event["occurred_at"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat()
        self.store._save(data)
        self.saves.clear()

    def test_ten_new_posts_are_one_save_and_nothing_new_is_none(self):
        self.look(*[post(n) for n in range(10)])
        self.assertEqual((len(self.texts()), len(self.saves)), (10, 1))
        self.look(*[post(n) for n in range(10)])
        self.assertEqual(len(self.saves), 1)

    def test_one_odd_post_does_not_lose_the_others(self):
        self.look(post(1, "first wording"))
        self.look(post(1, "other wording"), post(2), post(3, "x" * 20000))
        self.assertEqual(self.texts(), {"first wording", "post number 2"})

    def test_an_old_post_nothing_relies_on_goes(self):
        self.look(post(1), post(2))
        kept = self.store.observe("at://p/1", "post number 1", kind="external_observation")
        data = self.store.load()
        data["memories"]["m"] = {"scope": "public", "subject": "self", "text": "t", "source_ids": [kept]}
        self.store._save(data)
        self.age(400)
        self.look(post(3))
        self.assertEqual(self.texts(), {"post number 1", "post number 3"})

    def test_what_people_and_she_said_stays(self):
        self.store.observe("s", "he likes tea", kind="user_statement", scope="public")
        self.store.observe("o", "i like tea", kind="published_statement", scope="public")
        self.age(400)
        self.look(post(3))
        self.assertEqual(self.texts(), {"he likes tea", "i like tea", "post number 3"})


class TestHiddenProblems(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patcher = patch("agent.vault.vault.vault_dir", pathlib.Path(folder.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_swallowed_error_is_counted_without_its_text(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            diagnostics.hidden("memory", ValueError("SECRET"))
            diagnostics.hidden("memory", KeyError("SECRET"))
            diagnostics.hidden("weather", OSError("SECRET"))
        self.assertNotIn("SECRET", out.getvalue())
        self.assertIn("ValueError", out.getvalue())
        self.assertIn("hidden problems: 3 (memory 2, weather 1)", "\n".join(health._checks(dt.datetime.now(dt.timezone.utc))))

    def test_a_file_that_is_not_there_yet_is_no_problem(self):
        diagnostics.hidden("memory", FileNotFoundError("x"))
        self.assertEqual(diagnostics.totals(1), {})

    def test_every_area_used_in_the_code_is_known(self):
        used = {a for f in (ROOT / "agent").glob("*.py") for a in re.findall(r'\bhidden\("(\w+)"', f.read_text(encoding="utf-8"))}
        self.assertTrue(used)
        self.assertEqual({f"hidden_{a}" for a in used} - diagnostics.NAMES, set())


class TestPinnedVersions(unittest.TestCase):
    def test_the_server_gets_the_versions_that_were_tested(self):
        lines = [line.split("#")[0].strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
        for line in filter(None, lines):
            self.assertRegex(line.split(";")[0].strip(), r"^[\w-]+==[\d.]+$")


class TestSpendingNames(unittest.TestCase):
    def test_a_draft_is_booked_under_what_it_was_for(self):
        from agent import llm_transport
        names = []

        def _say():
            names.append(llm_transport._purpose())

        def _post():
            names.append(llm_transport._purpose())

        def generate_reply():
            _say()

        def generate_post():
            _post()
        generate_reply()
        generate_post()
        self.assertEqual(names, ["generate_reply", "generate_post"])


if __name__ == "__main__":
    unittest.main()
