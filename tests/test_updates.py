"""Versions: what the changelog says, and Studio's look at GitHub for a newer one, which never gets in the way."""
import base64
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent import version
from studio import updates

ROOT = pathlib.Path(updates.__file__).resolve().parents[1]
OLD = "# Changelog\n\nWords before it.\n\n## 0.9.0 - 2026-01-02\n\n- First\n"
NEW = OLD.replace("## 0.9.0", "## Unreleased\n\n- Not out yet\n\n## 0.10.0 - 2026-02-03\n\n- Photos: a new thing\n- Another\n\n## 0.9.1 - 2026-01-09\n\n- A fix\n\n## 0.9.0")
WHO = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}


def online(text):
    return {"encoding": "base64", "content": base64.encodebytes(text.encode()).decode()}


class TestChangelog(unittest.TestCase):
    def test_each_version_has_its_date_and_changes(self):
        self.assertEqual(version.releases(NEW)[0], {"version": "0.10.0", "date": "2026-02-03", "changes": ["Photos: a new thing", "Another"]})
        self.assertEqual([one["version"] for one in version.releases(NEW)], ["0.10.0", "0.9.1", "0.9.0"])  # what is not out yet is no version

    def test_ours_can_be_read_and_counts_up(self):
        ours = version.releases((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
        numbers = [version.number(one["version"]) for one in ours]
        self.assertEqual(numbers, sorted(set(numbers), reverse=True))
        self.assertEqual([one["date"] for one in ours], sorted((one["date"] for one in ours), reverse=True))
        self.assertTrue(all(one["changes"] for one in ours))
        self.assertEqual(version.current(), ours[0]["version"])

    def test_a_change_is_one_line_so_none_is_shown_in_half(self):
        after = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8").split("\n## ", 1)[1]
        for line in after.splitlines()[1:]:
            self.assertRegex(line, r"^(- \S.*|## .*|)$")

    def test_the_program_says_its_version_without_a_character(self):
        with tempfile.TemporaryDirectory() as empty:
            done = subprocess.run([sys.executable, str(ROOT / "agent_runner.py"), "--version"], capture_output=True, text=True, timeout=60,
                                  env={**os.environ, "UNSCRIPTLE_FOLDER": empty})
        self.assertEqual((done.returncode, done.stdout.strip()), (0, f"Unscriptle {version.current()}"))


class TestLook(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.holds(OLD)

    def holds(self, text):
        (self.root / "CHANGELOG.md").write_text(text, encoding="utf-8")

    def git(self, *command):
        return subprocess.run(["git", "-C", str(self.root), *command], check=True, capture_output=True, text=True, env={**os.environ, **WHO}).stdout.strip()

    def cloned(self, address="https://github.com/Protoxid/unscriptle.git"):
        """A copy as ``git clone`` leaves it."""
        self.git("init", "-q", "-b", "main")
        self.git("commit", "-q", "--allow-empty", "-m", "First")
        self.git("remote", "add", "origin", address)
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("branch", "-q", "--set-upstream-to=origin/main")

    def look(self, answer=None):
        answer = online(NEW) if answer is None else answer
        with patch.object(updates, "ask", **({"side_effect": answer} if isinstance(answer, Exception) else {"return_value": answer})) as self.asked:
            return updates.look(self.root)

    def test_an_older_copy_hears_every_version_since(self):
        found = self.look()
        self.assertEqual((found["status"], found["version"]), ("new", "0.9.0"))
        self.assertEqual([one["version"] for one in found["releases"]], ["0.10.0", "0.9.1"])
        self.assertEqual(found["releases"][1]["changes"], ["A fix"])

    def test_the_newest_or_an_even_newer_copy_hears_nothing_new(self):
        self.assertEqual((self.look(online(OLD))["status"], self.look(online(OLD))["releases"]), ("latest", []))
        self.holds(NEW)
        self.assertEqual(self.look(online(OLD))["status"], "latest")

    def test_the_steps_fit_how_the_copy_came_here(self):
        self.assertEqual(self.look()["how"], "zip")
        self.cloned()
        self.assertEqual(self.look()["how"], "git")
        self.git("remote", "set-url", "origin", "git@github.com:Protoxid/unscriptle.git")
        self.assertEqual(self.look()["how"], "git")
        self.git("checkout", "-q", "-b", "mine")
        self.assertEqual(self.look()["how"], "other")

    def test_a_copy_from_elsewhere_is_compared_too(self):
        self.cloned("https://github.com/somebody/unscriptle.git")
        self.assertEqual((self.look()["status"], self.look()["how"]), ("new", "other"))

    def test_no_answer_or_a_strange_one_is_no_error(self):
        for answer in (OSError("offline"), {"message": "rate limit"}, {"content": 5}, online("no versions in here"), [], {}):
            self.assertEqual(self.look(answer), {"status": "unknown", "how": "zip", "version": "0.9.0", "releases": []})

    def test_a_copy_without_a_changelog_is_not_compared(self):
        (self.root / "CHANGELOG.md").unlink()
        self.assertEqual((self.look()["status"], self.look()["version"]), ("unknown", ""))
        self.asked.assert_not_called()

    def test_the_question_says_nothing_about_this_copy(self):
        self.look()
        self.asked.assert_called_once_with(updates.CHANGELOG)
        self.assertNotIn("0.9.0", updates.CHANGELOG)


if __name__ == "__main__":
    unittest.main()
