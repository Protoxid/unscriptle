"""Each character lives in a folder of its own, apart from the program's code and from every other character."""
import contextlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent import git_checkpoint, places
from studio.characters import INSIDE, Characters
from studio.store import Refused, Store

ROOT = pathlib.Path(places.__file__).resolve().parents[1]
WHERE = ("PERSONA_HOME", "PERSONA_DIR", "PERSONA_DATA_DIR")
GOOD = {"full_name": "Noa Lind", "given_name": "Noa", "pronouns": "she/her", "birthday": "2000-05-05", "languages": ["en"], "home_timezone": "Europe/Oslo",
        "operator": {"pronouns": "they/them", "language": "English", "timezone": ""}}


class WithFolders(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name).resolve()
        self.shelf, self.program = self.root / "people", self.root / "program"
        self.program.mkdir()
        kept = {k: v for k, v in os.environ.items() if k not in WHERE}
        for change in (patch.dict(os.environ, {**kept, "UNSCRIPTLE_FOLDER": str(self.shelf)}, clear=True), patch.object(places, "ROOT", self.program)):
            change.start()
            self.addCleanup(change.stop)

    def have(self, *names):
        for name in names:
            (self.shelf / name / "persona").mkdir(parents=True)

    def choose(self, *words):
        """What is left of the command line, and the folder it leads to."""
        with patch.object(sys, "argv", ["agent_runner.py", *words]):
            left = places.choose()
            self.assertEqual(sys.argv[1:], left)
        return left, places.home()


class TestChoosing(WithFolders):
    def test_characters_lie_in_a_folder_of_their_own_that_git_never_takes(self):
        with patch.dict(os.environ, {"UNSCRIPTLE_FOLDER": ""}):
            self.assertEqual(places.shelf(), self.program / "characters")
        self.assertIn("/characters/", (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())
        subprocess.run(["git", "init", "-q", str(self.program)], check=True)
        (self.program / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
        for name in ("persona/persona.json", ".env", "data/.vault/chat.json"):
            path = self.program / "characters/noa" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("private")
        seen = subprocess.run(["git", "status", "--porcelain", "-uall"], cwd=self.program, check=True, capture_output=True, text=True).stdout
        self.assertEqual(seen.split(), ["??", ".gitignore"])

    def test_a_character_is_chosen_by_name(self):
        self.have("mio", "noa")
        self.assertEqual(self.choose("--daemon", "--persona", "noa"), (["--daemon"], self.shelf / "noa"))
        self.assertEqual(self.choose("--persona=Mio", "--status"), (["--status"], self.shelf / "mio"))

    def test_the_only_one_needs_no_name(self):
        self.have("noa")
        self.assertEqual(self.choose("--status"), (["--status"], self.shelf / "noa"))

    def test_with_several_nothing_is_guessed(self):
        self.have("mio", "noa")
        with contextlib.redirect_stdout(io.StringIO()) as said, self.assertRaises(SystemExit) as stop:
            self.choose("--daemon")
        self.assertEqual(stop.exception.code, places.DO_NOT_RESTART)
        self.assertIn("--persona mio", said.getvalue())
        self.assertIn("--persona noa", said.getvalue())

    def test_an_unknown_name_or_a_path_starts_nobody(self):
        self.have("noa")
        for name in ("mio", "../noa", "", "."):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit, msg=name):
                self.choose("--daemon", "--persona", name)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            self.choose("--daemon", "--persona")

    def test_one_made_inside_the_program_folder_earlier_stays_the_one_without_a_name(self):
        (self.program / "persona").mkdir()
        self.have("noa")
        self.assertEqual(self.choose("--daemon"), (["--daemon"], self.program))
        self.assertEqual(self.choose("--daemon", "--persona", "noa")[1], self.shelf / "noa")

    def test_a_name_wins_over_folders_set_by_hand(self):
        self.have("noa")
        with patch.dict(os.environ, {"PERSONA_DIR": "elsewhere", "PERSONA_DATA_DIR": "elsewhere"}):
            self.choose("--persona", "noa")
            self.assertNotIn("PERSONA_DIR", os.environ)
            self.assertNotIn("PERSONA_DATA_DIR", os.environ)


class TestKeptApart(WithFolders):
    def test_the_program_reads_only_the_files_of_its_own_character(self):
        self.have("noa")
        (self.shelf / "noa/.env").write_text("MARK_OWN=yes\n", encoding="utf-8")
        (self.program / ".env").write_text("MARK_OTHER=yes\n", encoding="utf-8")  # lies where the command is run
        env = {k: v for k, v in os.environ.items() if k not in ("ENV", "PERSONA_MODE")}
        code = ("import sys, os; sys.path.insert(0, sys.argv[1]); from agent import config, persona; "
                "print(os.environ.get('MARK_OWN'), os.environ.get('MARK_OTHER'), config.DATA_DIR, persona.HOME, sep='|')")
        done = subprocess.run([sys.executable, "-c", code, str(ROOT)], cwd=self.program, env={**env, "PERSONA_HOME": str(self.shelf / "noa"), "PYTHONUTF8": "1"},
                              capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(done.stdout.strip(), f"yes|None|{self.shelf / 'noa' / 'data'}|{self.shelf / 'noa' / 'persona'}", done.stderr)

    def test_each_has_its_own_backup(self):
        git = lambda cwd, *args: subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()
        remote = self.root / "remote.git"
        git(self.root, "init", "-q", "--bare", str(remote))
        git(self.program, "init", "-q")
        for row in (("remote", "add", "origin", str(remote)), ("config", "user.name", "t"), ("config", "user.email", "t@example.invalid")):
            git(self.program, *row)
        self.have("mio", "noa")
        for name in ("mio", "noa"):
            data = self.shelf / name / "data"
            data.mkdir()
            (data / "vault.enc").write_text(name)
            (data / ".state_base").write_text("")
            with patch.dict(os.environ, {"PERSONA_HOME": str(self.shelf / name)}):
                git_checkpoint.publish_state(self.program)
                self.assertIs(git_checkpoint.state_moved(self.program), False)
        self.assertEqual([git(remote, "show", f"state-{name}:vault.enc") for name in ("mio", "noa")], ["mio", "noa"])


class TestCharacters(WithFolders):
    def setUp(self):
        super().setUp()
        self.inside = Store(self.program / "persona", self.program / ".env", self.program / "data")
        self.people = Characters(self.inside)

    def ids(self):
        return [row["id"] for row in self.people.list()]

    def test_a_new_one_gets_its_own_folder_and_nothing_lands_in_the_program(self):
        name = self.people.create("Noa Lind")
        store = self.people.open(name)
        self.assertEqual(store.save_persona(GOOD), {})
        store.save_keys({"KIE_API_KEY": "k"})
        self.assertEqual(name, "noa-lind")
        self.assertEqual({p.name for p in (self.shelf / name).iterdir()}, {"persona", ".env"})
        self.assertEqual(list(self.program.iterdir()), [])
        self.assertEqual((self.ids(), self.people.list()[0]["name"]), (["noa-lind"], "Noa Lind"))
        self.assertEqual((store.state()["name"], store.state()["folder"]), (name, str(self.shelf / name)))

    def test_its_first_memory_is_made_in_its_folder(self):
        store = self.people.open(self.people.create("Noa"))
        store.save_persona(GOOD)
        self.assertEqual(store.begin_life(), "")
        self.assertTrue((self.shelf / "noa/data/vault.enc").exists())
        self.assertFalse((self.program / "data").exists())

    def test_a_taken_or_impossible_name_makes_no_folder(self):
        self.people.create("Noa")
        for name in ("noa", "NOA ", "", "...", "../../x/..", "con", "x" * 60, None):
            with self.subTest(name=name):
                if name == "../../x/..":  # only its letters count
                    self.assertEqual(self.people.create(name), "x")
                    continue
                with self.assertRaises(Refused):
                    self.people.create(name)
        self.assertEqual(self.ids(), ["noa", "x"])

    def test_a_folder_gets_another_name_with_everything_in_it(self):
        store = self.people.open(self.people.create("Old Name"))
        store.save_persona(GOOD)
        store.save_keys({"KIE_API_KEY": "k"})
        self.people.first = "old-name"
        self.assertEqual(self.people.rename("old-name", "Noa Lind"), "noa-lind")
        self.assertEqual((self.ids(), self.people.first), (["noa-lind"], "noa-lind"))
        moved = self.people.open("noa-lind")
        self.assertEqual((moved.env()["KIE_API_KEY"], moved.state()["persona"]["full_name"], moved.name), ("k", "Noa Lind", "noa-lind"))
        with self.assertRaises(Refused):
            self.people.open("old-name")
        self.assertEqual(self.people.rename("noa-lind", " noa lind "), "noa-lind")

    def test_a_name_that_cannot_be_used_changes_nothing(self):
        self.people.create("Noa")
        self.people.create("Mira")
        for old, new in (("noa", "Mira"), ("noa", "..."), ("noa", None), ("gone", "Ida"), ("../noa", "Ida"), (".", "Ida")):
            with self.subTest(old=old, new=new), self.assertRaises(Refused):
                self.people.rename(old, new)
        with patch("pathlib.Path.rename", side_effect=PermissionError), self.assertRaises(Refused) as why:
            self.people.rename("noa", "Ida")
        self.assertIn("another program", str(why.exception))
        self.assertEqual(self.ids(), ["mira", "noa"])

    def test_names_in_other_scripts_work(self):
        self.assertEqual(self.people.create("미라"), "미라")
        self.assertEqual(self.ids(), ["미라"])

    def test_the_one_inside_the_program_is_listed_only_when_it_is_there(self):
        self.assertEqual(self.ids(), [])
        with self.assertRaises(Refused):
            self.people.open(INSIDE)
        self.inside.save_persona(GOOD)
        self.people.create("Mio")
        self.assertEqual(self.ids(), [INSIDE, "mio"])
        self.assertIs(self.people.open(INSIDE), self.inside)
        self.assertEqual(self.inside.state()["name"], "")

    def test_only_a_listed_character_opens(self):
        (self.root / "else/persona").mkdir(parents=True)
        for name in ("mio", "../else", "", str(self.root / "else")):
            with self.assertRaises(Refused, msg=name):
                self.people.open(name)

    def test_two_characters_cannot_share_a_bot_or_a_bluesky_account(self):
        one, two = (self.people.open(self.people.create(n)) for n in ("One", "Two"))
        one.save_keys({"TELEGRAM_BOT_TOKEN": "12:ab"})
        one.save_persona({**GOOD, "handle": "noa.bsky.social"})
        with self.assertRaisesRegex(Refused, "Noa Lind uses"):
            self.people.keep_apart(two, bot="12:ab")
        with self.assertRaisesRegex(Refused, "Noa Lind uses"):
            self.people.keep_apart(two, handle="Noa.bsky.social")
        self.people.keep_apart(one, bot="12:ab", handle="noa.bsky.social")  # its own
        self.people.keep_apart(two, bot="", handle="")


if __name__ == "__main__":
    unittest.main()
