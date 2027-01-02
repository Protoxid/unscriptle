"""Keys lie encrypted on the disk and never travel to another host; the persona's own files can be read and edited by its account."""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from unittest.mock import patch

from agent import config, persona, private_prompts, sealed
from studio.store import Refused, Store
from tests.test_studio import GOOD, WithStore, picture

ROOT = pathlib.Path(__file__).resolve().parents[1]
KEYS = {"OPENROUTER_API_KEY": "sk-plain-key", "BSKY_APP_PASSWORD": "abcd-plain-key", "TELEGRAM_CHAT_ID": "4242424242"}


class TestSealing(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        kept = patch.dict(os.environ, {"PERSONA_SEAL_KEY_FILE": str(self.root / "own" / "seal.key")})
        kept.start()
        self.addCleanup(kept.stop)

    def test_both_ways_of_sealing_hide_the_text_and_give_it_back(self):
        for windows in {False, os.name == "nt"}:
            with patch.object(sealed, "WINDOWS", windows):
                closed = sealed.seal(b"a private text")
                self.assertTrue(sealed.is_sealed(closed))
                self.assertNotIn(b"private", closed)
                self.assertEqual(sealed.unseal(closed), b"a private text")
                value = sealed.seal_value("sk-plain-key")
                self.assertNotIn("plain", value)
                self.assertNotIn("\n", value)
                self.assertEqual(sealed.unseal_value(value), "sk-plain-key")

    def test_what_was_never_sealed_is_read_as_it_is(self):
        self.assertEqual((sealed.unseal(b"{}"), sealed.unseal_value("sk-1")), (b"{}", "sk-1"))

    def test_damage_or_another_computer_is_said_and_makes_no_new_key(self):
        with patch.object(sealed, "WINDOWS", False):
            closed = sealed.seal(b"text")
            with self.assertRaises(sealed.SealError):
                sealed.unseal(closed[:-4] + b"AAAA")
            (self.root / "own" / "seal.key").unlink()
            with self.assertRaises(sealed.SealError):
                sealed.unseal(closed)
            self.assertFalse((self.root / "own" / "seal.key").exists())

    def test_only_this_account_may_open_a_folder_and_what_is_in_it(self):
        folder = self.root / "mine"
        folder.mkdir()
        (folder / "old.txt").write_text("x")
        sealed.only_me(folder)
        (folder / "new.txt").write_text("x")
        for path in (folder, folder / "old.txt", folder / "new.txt"):
            if os.name == "nt":
                shown = subprocess.run(["icacls", str(path), "/save", str(self.root / "acl"), "/q"], capture_output=True)
                self.assertEqual(shown.returncode, 0)
                rules = (self.root / "acl").read_text(encoding="utf-16-le")
                for everyone in (";BU)", ";AU)", ";WD)"):  # Users, Authenticated Users, Everyone
                    self.assertNotIn(everyone, rules, path)
        if os.name != "nt":
            self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        self.assertEqual((folder / "old.txt").read_text(), "x")


class TestStudioFiles(WithStore):
    def fill(self):
        self.store.save_persona(GOOD)
        self.store.save_prompts({"personality": "very dry", "who_he_is": "a secret friend"})
        self.store.save_picture("portrait", "front", picture())
        self.store.save_picture("room", "kitchen", picture())
        self.store.save_keys(KEYS)

    def seal_the_persona(self):
        """As an older version left it: every file of the persona sealed."""
        for path in self.store._files().values():
            path.write_bytes(sealed.seal(sealed.read(path)))

    def test_keys_never_lie_readable_on_the_disk(self):
        self.fill()
        files = [p for p in self.root.rglob("*") if p.is_file()]
        self.assertEqual(len(files), 5)
        for path in files:
            for word in (b"plain-key", b"4242424242"):
                self.assertNotIn(word, path.read_bytes(), path.name)
        again = Store(self.root / "persona", self.root / ".env", self.root / "data")
        self.assertEqual(again.state()["persona"]["full_name"], GOOD["full_name"])
        self.assertEqual(again.state()["prompts"]["personality"], "very dry")
        self.assertEqual({k: again.env()[k] for k in KEYS}, KEYS)
        self.assertEqual(again.picture("portrait", "front")[:4], b"\x89PNG")

    def test_the_persona_can_be_read_and_edited_by_hand(self):
        self.fill()
        self.assertEqual(json.loads((self.root / "persona/persona.json").read_text(encoding="utf-8"))["full_name"], GOOD["full_name"])
        for path in (self.root / "persona/pictures").rglob("*.png"):
            self.assertEqual(path.read_bytes()[:4], b"\x89PNG", path.name)
        (self.root / "persona/prompts.json").write_text('{"personality": "warmer now"}', encoding="utf-8")
        self.assertEqual(self.store.state()["prompts"]["personality"], "warmer now")

    def test_a_sealed_persona_from_before_is_opened_and_its_keys_stay_sealed(self):
        self.fill()
        before = {name: path.read_bytes() for name, path in self.store._files().items()}
        self.seal_the_persona()
        (self.root / "data").mkdir()
        (self.root / "data/vault.enc").write_bytes(b"the memory")
        keys = (self.root / ".env").read_bytes()
        self.assertEqual(self.store.unlock(), len(before))
        self.assertEqual({name: path.read_bytes() for name, path in self.store._files().items()}, before)
        self.assertEqual((self.root / ".env").read_bytes(), keys)
        self.assertEqual((self.root / "data/vault.enc").read_bytes(), b"the memory")
        self.assertEqual(self.store.unlock(), 0)

    def test_when_one_file_cannot_be_opened_none_is_changed(self):
        self.fill()
        self.seal_the_persona()
        damaged = self.root / "persona/prompts.json"
        damaged.write_bytes(sealed.MARK + b"damaged")
        before = {path: path.read_bytes() for path in self.store._files().values()}
        with self.assertRaisesRegex(Refused, "prompts.json"):
            self.store.unlock()
        self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_readable_keys_from_before_are_sealed_and_all_else_stays(self):
        (self.root / ".env").write_text("# mine\nMY_OWN=1\nKIE_API_KEY='sk-plain-key'\nDAILY_AI_BUDGET=3\n", encoding="utf-8")
        (self.root / "persona").mkdir()
        (self.root / "persona/prompts.json").write_text('{"personality": "very dry"}', encoding="utf-8")
        self.store.lock()
        written = (self.root / ".env").read_text(encoding="utf-8")
        self.assertNotIn("plain-key", written)
        self.assertTrue(written.startswith("# mine\nMY_OWN=1\n") and "DAILY_AI_BUDGET=3" in written)
        self.assertEqual(self.store.env()["KIE_API_KEY"], "sk-plain-key")
        self.assertEqual((self.root / "persona/prompts.json").read_text(encoding="utf-8"), '{"personality": "very dry"}')

    def test_the_key_file_is_for_this_account_only(self):
        self.fill()
        if os.name == "nt":
            shown = subprocess.run(["icacls", str(self.root / ".env"), "/save", str(self.root / "acl"), "/q"], capture_output=True)
            self.assertEqual(shown.returncode, 0)
            self.assertIn("D:P", (self.root / "acl").read_text(encoding="utf-16-le"))  # nothing inherited from the folder above
        else:
            self.assertEqual((self.root / ".env").stat().st_mode & 0o777, 0o600)

    def test_a_persona_sealed_elsewhere_is_never_taken_for_a_new_one(self):
        self.fill()
        self.seal_the_persona()
        with (
            patch.object(sealed, "unseal", side_effect=sealed.SealError("made elsewhere")),
            self.assertRaisesRegex(Refused, "made elsewhere"),
        ):
            self.store.state()

    def test_a_copy_for_another_computer_can_be_read_there(self):
        self.fill()
        self.store.unlocked_copy(self.root / "move")
        self.assertEqual(json.loads((self.root / "move/persona/persona.json").read_text(encoding="utf-8"))["full_name"], GOOD["full_name"])
        self.assertIn("OPENROUTER_API_KEY=sk-plain-key", (self.root / "move/.env").read_text(encoding="utf-8"))
        self.assertEqual((self.root / "move/persona/pictures/portraits/front.png").read_bytes()[:4], b"\x89PNG")
        with self.assertRaises(Refused):
            self.store.unlocked_copy(self.root / "move")

    def test_the_program_still_reads_sealed_files(self):
        self.fill()
        self.seal_the_persona()
        self.assertEqual(persona.read(self.root / "persona")["full_name"], GOOD["full_name"])
        self.addCleanup(private_prompts.reload)
        with patch.object(private_prompts, "LOCAL_FILE", self.root / "persona/prompts.json"), patch.dict(os.environ, {"PRIVATE_PROMPTS": ""}):
            private_prompts.reload()
            self.assertEqual(private_prompts.private_prompt("personality", ""), "very dry")
        with patch.object(config, "PROJECT_ROOT", self.root), patch.dict(os.environ, {"ENV": "", "PERSONA_MODE": ""}):
            for name in (*KEYS, "DATA_ENCRYPTION_KEY"):
                os.environ.pop(name, None)
            config._load_env_files()
            self.assertEqual({k: os.environ[k] for k in KEYS}, KEYS)

    def test_the_photo_service_gets_the_picture_not_the_sealed_file(self):
        import base64

        from agent import image_engine
        self.fill()
        self.seal_the_persona()
        sent = {}

        def urlopen(request, timeout=None):
            sent.update(json.loads(request.data))
            raise OSError("offline")
        with patch("urllib.request.urlopen", urlopen):
            image_engine.get_or_upload_reference(self.root / "persona/pictures/portraits/front.png", "k")
        self.assertEqual(base64.b64decode(sent["base64Data"].split(",")[1])[:4], b"\x89PNG")


class TestCommands(WithStore):
    def run_it(self, *words):
        import contextlib
        import io

        from scripts import maintain
        out = io.StringIO()
        with patch.object(Store, "here", return_value=self.store), patch.object(sys, "argv", ["maintain.py", *words]), contextlib.redirect_stdout(out):
            return maintain.main(), out.getvalue()

    def test_the_memory_key_is_shown_only_when_asked_for(self):
        self.assertEqual(self.run_it("show-memory-key")[0], 1)
        self.store.save_keys(KEYS)
        code, said = self.run_it("show-memory-key")
        self.assertEqual(code, 0)
        self.assertIn(self.store.env()["DATA_ENCRYPTION_KEY"], said)
        self.assertNotIn("plain-key", said)

    def test_a_persona_moves_to_another_computer_and_is_locked_there(self):
        self.store.save_persona(GOOD)
        self.store.save_keys(KEYS)
        self.assertEqual(self.run_it("copy-for-another-computer", str(self.root / "move"))[0], 0)
        there = Store(self.root / "move/persona", self.root / "move/.env", self.root / "move/data")
        self.store = there
        code, said = self.run_it("lock-files")
        self.assertEqual(code, 0)
        self.assertNotIn("plain-key", said + (self.root / "move/.env").read_text(encoding="utf-8"))
        self.assertEqual(there.env()["OPENROUTER_API_KEY"], "sk-plain-key")


    def test_the_files_of_a_persona_are_unlocked_on_request(self):
        self.store.save_persona(GOOD)
        path = self.root / "persona/persona.json"
        path.write_bytes(sealed.seal(path.read_bytes()))
        code, said = self.run_it("unlock-files")
        self.assertEqual(code, 0)
        self.assertNotIn(GOOD["full_name"], said)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["full_name"], GOOD["full_name"])


class TestHosts(unittest.TestCase):
    def test_a_redirect_to_another_host_or_to_plain_http_loses_the_keys(self):
        from agent.safe_http import KeepKeysHome
        first = urllib.request.Request("https://api.example/v1", headers={"Authorization": "Bearer sk-plain-key", "User-Agent": "x"})
        for there, kept in (("https://api.example/v2", True), ("https://evil.example/v1", False), ("http://api.example/v1", False)):
            second = KeepKeysHome().redirect_request(first, None, 302, "Found", {}, there)
            self.assertEqual(second.has_header("Authorization"), kept, there)
            self.assertTrue(second.has_header("User-agent"))

    def test_the_program_uses_it_for_every_request(self):
        code = ("import agent.config, urllib.request as u; from agent.safe_http import KeepKeysHome; "
                "raise SystemExit(not any(isinstance(h, KeepKeysHome) for h in u._opener.handlers))")
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode, 0)


if __name__ == "__main__":
    unittest.main()
