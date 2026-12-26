"""Studio's look at GitHub for a newer version: what it compares, what it asks, and that it never gets in the way."""
import os
import pathlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from studio import updates

NEW, OLD = "a" * 40, "b" * 40
ONLINE = [{"sha": NEW, "commit": {"message": "Photos: a new thing\n\nThe long story."}}, {"sha": OLD, "commit": {"message": "First"}}]
WHO = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}


class WithFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)

    def git(self, *command):
        return subprocess.run(["git", "-C", str(self.root), *command], check=True, capture_output=True, text=True, env={**os.environ, **WHO}).stdout.strip()

    def cloned(self, address="https://github.com/Protoxid/unscriptle.git") -> str:
        """A copy as ``git clone`` leaves it; the name of its newest commit."""
        self.git("init", "-q", "-b", "main")
        self.git("commit", "-q", "--allow-empty", "-m", "First")
        self.git("remote", "add", "origin", address)
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("branch", "-q", "--set-upstream-to=origin/main")
        return self.git("rev-parse", "HEAD")

    def unpacked(self, version):
        (self.root / "studio").mkdir()
        (self.root / "studio/version.txt").write_text(version + "\n", encoding="utf-8")

    def look(self, online=ONLINE):
        with patch.object(updates, "ask", **({"side_effect": online} if isinstance(online, Exception) else {"return_value": online})) as self.asked:
            return updates.look(self.root)


class TestLook(WithFolder):
    def test_a_clone_that_is_behind_hears_what_changed(self):
        mine = self.cloned()
        self.assertEqual(self.look([ONLINE[0], {"sha": mine, "commit": {"message": "First"}}]),
                         {"status": "new", "how": "git", "changes": ["Photos: a new thing"], "more": 0})

    def test_a_clone_that_is_up_to_date_or_ahead_hears_nothing_new(self):
        mine = self.cloned()
        online = [{"sha": mine, "commit": {"message": "First"}}]
        self.assertEqual(self.look(online)["status"], "latest")
        self.git("commit", "-q", "--allow-empty", "-m", "my own change")
        self.assertEqual(self.look(online)["status"], "latest")

    def test_a_copy_from_elsewhere_or_on_another_branch_is_not_compared(self):
        self.cloned("https://github.com/somebody/unscriptle.git")
        self.assertEqual((self.look()["status"], self.look()["how"]), ("unknown", "other"))
        self.asked.assert_not_called()
        self.git("remote", "set-url", "origin", "git@github.com:Protoxid/unscriptle.git")
        self.assertEqual(self.look()["how"], "git")
        self.git("checkout", "-q", "-b", "mine")
        self.assertEqual(self.look()["how"], "other")

    def test_an_unpacked_zip_knows_its_version(self):
        self.unpacked(OLD)
        self.assertEqual((self.look()["status"], self.look()["how"]), ("new", "zip"))
        (self.root / "studio/version.txt").write_text(NEW, encoding="utf-8")
        self.assertEqual(self.look()["status"], "latest")

    def test_a_folder_without_a_version_is_not_compared(self):
        self.assertEqual(self.look()["how"], "other")
        self.unpacked("$Format:%H$")  # copied from a clone, without its history
        self.assertEqual(self.look()["how"], "other")
        self.asked.assert_not_called()

    def test_no_answer_or_a_strange_one_is_no_error(self):
        self.unpacked(OLD)
        for online in (OSError("offline"), {"message": "rate limit"}, [{"sha": None}], ["x"], []):
            self.assertEqual(self.look(online), {"status": "unknown", "how": "zip", "changes": [], "more": 0})

    def test_a_version_too_old_to_be_on_the_list_is_still_behind(self):
        self.unpacked("c" * 40)
        self.assertEqual(self.look()["status"], "new")

    def test_a_long_list_is_cut(self):
        self.unpacked(OLD)
        found = self.look([{"sha": f"{i:040x}", "commit": {"message": "x" * 500}} for i in range(1, 15)] + [ONLINE[1]])
        self.assertEqual((len(found["changes"]), found["more"], len(found["changes"][0])), (8, 6, 120))

    def test_the_question_says_nothing_about_this_copy(self):
        self.unpacked(OLD)
        self.look()
        self.asked.assert_called_once_with(updates.COMMITS)
        self.assertNotIn(OLD, updates.COMMITS)

    def test_github_writes_the_version_into_a_zip(self):
        root = pathlib.Path(updates.__file__).resolve().parents[1]
        self.assertEqual((root / "studio/version.txt").read_text(encoding="utf-8").strip(), "$Format:%H$")


if __name__ == "__main__":
    unittest.main()
