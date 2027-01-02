"""The test chat in Studio: the character's own program talks to a stand-in for Telegram, with a memory of its own, and nothing gets out."""
import io
import json
import os
import pathlib
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

from agent import places
from agent.config import AgentConfig, config
from agent.notifier import OperatorNotifier
from agent.runtime import execution_mode
from studio import chat
from studio.running import Running
from studio.store import Refused, Store

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Plays the character: writes down what it was given, says it started, lives until its line to Studio closes.
STAND_IN = '''import json, os, pathlib, sys
data = pathlib.Path(os.environ["PERSONA_DATA_DIR"])
names = ("UNSCRIPTLE_TEST_CHAT", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "DATA_ENCRYPTION_KEY", "PERSONA_BACKUP_MINUTES", "PERSONA_GIT_CHECKPOINT", "PERSONA_DIR")
pathlib.Path(sys.argv[1]).write_text(json.dumps({**{n: os.environ.get(n) for n in names}, "memory": (data / "vault.enc").read_text(), "base": (data / ".state_base").read_text()}))
print("[Daemon] Started.", flush=True)
while os.read(0, 1): pass
'''


def picture():
    out = io.BytesIO()
    Image.new("RGB", (60, 80), "teal").save(out, "JPEG")
    return out.getvalue()


def until(true, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if true():
            return True
        time.sleep(0.03)
    return False


class TestTheStandIn(unittest.TestCase):
    """What the character's real Telegram code gets from it."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.room = chat.Room()
        self.addCleanup(self.room.close)
        self.notifier, self.last = OperatorNotifier(), 0
        self.notifier.action_identity = "test"
        receipts = {}

        class Outbox:
            def send(self, key, endpoint, body, transport):
                return receipts.setdefault(key, transport(endpoint, body))
            abandoned = staticmethod(lambda key: False)
            read_status = staticmethod(lambda key: "")
        # The tests have no network; this one goes to the stand-in in this process.
        for p in (patch.object(socket.socket, "connect", socket._socket.socket.connect), patch.object(config, "test_chat", self.room.address),
                  patch.object(config, "telegram_bot_token", self.room.token), patch.object(config, "telegram_chat_id", chat.YOU),
                  patch("agent.memory_store.memory_store.get_telegram_last_update_id", side_effect=lambda: self.last),
                  patch("agent.memory_store.memory_store.set_telegram_last_update_id", side_effect=lambda n: setattr(self, "last", n)),
                  patch("agent.vault.vault.vault_dir", pathlib.Path(folder.name)), patch("agent.delivery.checkpoint"),
                  patch("agent.delivery.Outbox", Outbox), patch.object(self.notifier, "_log_to_outbox")):
            p.start()
            self.addCleanup(p.stop)
        live = execution_mode("live")
        live.__enter__()
        self.addCleanup(live.__exit__, None, None, None)

    def shown(self):
        return self.room.view()["messages"]

    def test_what_you_write_arrives_as_from_telegram(self):
        self.room.say("hi")
        self.assertFalse(self.shown()[0]["read"])
        self.assertEqual(self.notifier.wait_for_updates(5), "message")
        (item,) = self.notifier.get_operator_messages(dry_run=False)
        self.assertEqual((item["text"], item["message_id"]), ("hi", self.shown()[0]["id"]))
        self.assertTrue(self.shown()[0]["read"])
        self.assertEqual(self.notifier.wait_for_updates(0), "quiet")  # confirmed: it does not come twice

    def test_waiting_ends_the_moment_you_write(self):
        threading.Timer(0.2, lambda: self.room.say("now")).start()
        began = time.monotonic()
        self.assertEqual(self.notifier.wait_for_updates(10), "message")
        self.assertLess(time.monotonic() - began, 5)

    def test_answers_bubbles_typing_and_reactions_show_up(self):
        self.room.say("hi")
        self.notifier.send_telegram_bubbles("hey\n\nyou up?", sleep=lambda _: self.assertTrue(self.room.view()["typing"]))
        self.assertEqual([(m["mine"], m["text"]) for m in self.shown()], [(True, "hi"), (False, "hey"), (False, "you up?")])
        self.assertFalse(self.room.view()["typing"])
        self.assertTrue(self.notifier._react(self.shown()[0]["id"], "❤️", dry_run=False))
        self.assertEqual(self.shown()[0]["reaction"], "❤")

    def test_an_emoji_telegram_does_not_take_as_a_reaction_is_refused_here_too(self):
        self.room.say("hi")
        self.assertFalse(self.notifier._react(self.shown()[0]["id"], "🥐", dry_run=False))
        self.assertTrue(self.notifier.last_refused)

    def test_photos_go_both_ways(self):
        self.room.say("look", photo=picture())
        (item,) = self.notifier.get_operator_messages(dry_run=False)
        self.assertEqual(item["text"], "look")
        self.assertTrue(self.notifier._download_telegram_file(item["photo_file_id"]).startswith(b"\xff\xd8"))
        self.assertTrue(self.notifier.send_telegram_photo(picture(), caption="me", dry_run=False))
        hers = self.shown()[-1]
        self.assertEqual((hers["mine"], hers["text"], hers["photo"]), (False, "me", True))
        with Image.open(io.BytesIO(self.room.photo(hers["id"]))) as seen:
            self.assertEqual(seen.size, (60, 80))

    def test_a_reply_and_an_edit_arrive_like_on_telegram(self):
        self.notifier.send_telegram_message("tea or coffee?", dry_run=False)
        self.room.say("tea", reply_to=self.shown()[0]["id"])
        (item,) = self.notifier.get_operator_messages(dry_run=False)
        self.assertIn("tea or coffee?", item["reply_to"])
        self.room.edit(item["message_id"], "coffee")
        (item,) = self.notifier.get_operator_messages(dry_run=False)
        self.assertEqual(item["text"], "coffee")
        self.assertEqual((self.shown()[1]["text"], self.shown()[1]["edited"]), ("coffee", True))

    def test_a_whole_turn_runs_through_the_program_as_on_telegram(self):
        from agent.context_engine import build_environment_context
        from agent.generator import generator
        from agent.operator_channel import OperatorChannel
        chat_only = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
        channel = OperatorChannel(pathlib.Path(self.folder) / "operator_channel.json", persist=lambda: None)
        self.room.say("how was work?")
        with patch("agent.operator_channel.OperatorChannel", return_value=channel), patch.object(self.notifier, "_feel_about_message"), \
             patch.object(generator, "answer_later_minutes", None, create=True), patch.object(generator, "parse_operator_directive", return_value=chat_only), \
             patch("agent.continuity.learn_interaction"), patch("time.sleep"), patch.object(generator, "generate_operator_reply", return_value=("long\n\nyours?", "mock")) as draft:
            self.notifier.process_operator_inbox(build_environment_context())
        self.assertIn("how was work?", str(draft.call_args))
        self.assertEqual([m["text"] for m in self.shown()], ["how was work?", "long", "yours?"])

    def test_only_your_own_words_can_be_edited_and_nothing_empty_is_sent(self):
        self.notifier.send_telegram_message("hey", dry_run=False)
        for wrong in (lambda: self.room.edit(self.shown()[0]["id"], "x"), lambda: self.room.say("  "), lambda: self.room.say("x" * 4097),
                      lambda: self.room.say("x", photo=b"not a picture"), lambda: self.room.edit(1, "x")):
            with self.assertRaises(Refused):
                wrong()

    def test_nobody_else_on_this_computer_can_read_it_without_its_pass(self):
        import urllib.error
        import urllib.request
        for path in ("/botwrong/getUpdates", "/file/botwrong/1", "/"):
            with self.assertRaises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(self.room.address + path, timeout=5)
            self.assertEqual(refused.exception.code, 404)


class TestTheProgram(unittest.TestCase):
    def test_a_test_leaves_bluesky_out_and_never_calls_telegram(self):
        with patch.dict(os.environ, {"BSKY_HANDLE": "noa.example.com", "BSKY_APP_PASSWORD": "x", places.TEST_CHAT: "http://127.0.0.1:4444"}):
            testing = AgentConfig()
        self.assertEqual((testing.uses_bluesky, testing.bsky_app_password, testing.telegram_api), (False, "", "http://127.0.0.1:4444"))
        with patch.dict(os.environ, {places.TEST_CHAT: ""}):
            self.assertEqual(AgentConfig().telegram_api, "https://api.telegram.org")

    def test_the_stand_in_can_only_be_on_this_computer(self):
        for elsewhere in ("https://evil.example", "http://127.0.0.1.evil.example:80", "http://127.0.0.1:80@evil.example", "http://10.0.0.2:80", "yes"):
            with patch.dict(os.environ, {places.TEST_CHAT: elsewhere}), self.assertRaises(SystemExit):
                AgentConfig()

    def test_the_program_has_one_address_for_telegram(self):
        for file in (ROOT / "agent").glob("*.py"):
            if file.name != "config.py":
                self.assertNotIn("api.telegram.org", file.read_text(encoding="utf-8"), file.name)


class TestTheFolderDuringATest(unittest.TestCase):
    def test_the_folder_stays_while_a_test_or_the_character_runs(self):
        for busy in ("test", "real"):
            with self.subTest(busy=busy), tempfile.TemporaryDirectory() as folder:
                store = Store.at(pathlib.Path(folder) / "noa")
                runs = Running()
                chats = chat.TestChats(runs)
                on = chats._apart(store).data if busy == "test" else store.data
                with (
                    patch.object(runs, "state", side_effect=lambda s, _on=on: {"now": "on" if s.data == _on else "off", "said": ""}),
                    self.assertRaises(chat.Refused),
                ):
                    chats.while_off(store, lambda: self.fail("it was moved while in use"))
                with patch.object(runs, "state", return_value={"now": "off", "said": ""}):
                    self.assertEqual(chats.while_off(store, lambda: "done"), "done")


class TestTryingOut(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.store = Store(self.root / "noa" / "persona", self.root / "noa" / ".env", self.root / "noa" / "data", "noa")
        self.store.data.mkdir(parents=True)
        self.store._save_env({"DATA_ENCRYPTION_KEY": "real-key", "OPENROUTER_API_KEY": "k", "TELEGRAM_BOT_TOKEN": "real-token", "TELEGRAM_CHAT_ID": "42"})
        (self.store.data / "vault.enc").write_text("REAL MEMORY")
        self.given = self.root / "given.json"
        self.done = {"persona", "character", "openrouter"}
        rows = lambda *a: [{"id": i, "needed": True, "done": i in self.done, "label": i} for i in ("persona", "character", "telegram", "openrouter")]

        def new_life(data, key):
            (data / "vault.enc").write_text("EMPTY")
            (data / ".state_base").write_text("")
            return ""
        for p in (patch.object(Store, "ready", side_effect=rows), patch.object(Store, "_new_life", side_effect=new_life)):
            p.start()
            self.addCleanup(p.stop)
        self.running = Running()
        self.chats = chat.TestChats(self.running, command=[sys.executable, "-c", STAND_IN, str(self.given)])
        self.addCleanup(self.chats.end)
        self.addCleanup(self.running.stop_all)

    def now(self):
        return self.chats.view(self.store)["now"]

    def start(self, memory="fresh"):
        self.chats.start(self.store, memory)
        self.assertTrue(until(lambda: self.now() == "on"))
        return json.loads(self.given.read_text())

    def test_it_needs_no_telegram_and_gets_a_memory_and_a_key_of_its_own(self):
        given = self.start()
        self.assertEqual((given["memory"], given["base"]), ("EMPTY", ""))
        self.assertNotIn(given["DATA_ENCRYPTION_KEY"], ("", "real-key", None))
        self.assertNotEqual(given["TELEGRAM_BOT_TOKEN"], "real-token")
        self.assertEqual(given["TELEGRAM_CHAT_ID"], chat.YOU)
        self.assertTrue(given[places.TEST_CHAT].startswith("http://127.0.0.1:"))
        self.assertEqual((given["PERSONA_BACKUP_MINUTES"], given["PERSONA_GIT_CHECKPOINT"]), ("", "0"))
        self.assertEqual(given["PERSONA_DIR"], str(self.store.home))
        self.assertEqual(self.store.env()["DATA_ENCRYPTION_KEY"], "real-key")

    def test_it_can_know_what_the_character_knows_now_and_the_real_memory_stays(self):
        given = self.start("copy")
        self.assertEqual((given["memory"], given["DATA_ENCRYPTION_KEY"]), ("REAL MEMORY", "real-key"))
        self.assertEqual((self.store.data / "vault.enc").read_text(), "REAL MEMORY")

    def test_after_the_end_nothing_of_it_is_left_and_the_chat_can_still_be_read(self):
        self.start()
        self.chats.say(self.store, "hi")
        self.assertTrue((self.store.data / "test_chat").exists())
        self.chats.stop(self.store)
        self.assertTrue(until(lambda: self.now() == "off"))
        self.assertFalse((self.store.data / "test_chat").exists())
        self.assertEqual([m["text"] for m in self.chats.view(self.store)["messages"]], ["hi"])
        self.assertTrue((self.store.data / "vault.enc").exists())
        with self.assertRaises(Refused):
            self.chats.say(self.store, "still there?")
        self.start()
        self.assertEqual(self.chats.view(self.store)["messages"], [])

    def test_the_real_one_can_run_meanwhile_and_is_not_touched(self):
        self.start()
        self.assertEqual(self.running.state(self.store)["now"], "off")
        self.assertIn("noa (test chat)", self.running.names())

    def test_what_is_missing_is_named_and_a_second_start_is_refused(self):
        self.done.discard("openrouter")
        self.assertEqual(self.chats.view(self.store)["missing"], ["openrouter"])
        with self.assertRaises(Refused):
            self.chats.start(self.store, "fresh")
        self.done.add("openrouter")
        self.start()
        with self.assertRaises(Refused):
            self.chats.start(self.store, "fresh")

    def test_without_a_memory_there_is_none_to_take(self):
        (self.store.data / "vault.enc").unlink()
        self.assertFalse(self.chats.view(self.store)["can_copy"])
        with self.assertRaises(Refused):
            self.chats.start(self.store, "copy")

    def test_one_that_broke_says_why_and_leaves_nothing_either(self):
        self.chats.command = [sys.executable, "-c", 'print("[Daemon] Not started: no key.", flush=True); raise SystemExit(78)']
        self.chats.start(self.store, "copy")
        self.assertTrue(until(lambda: self.now() == "off"))
        self.assertFalse((self.store.data / "test_chat").exists())
        for _ in range(2):
            self.assertIn("no key", self.chats.view(self.store)["said"])
        self.chats.command = [sys.executable, "-c", STAND_IN, str(self.given)]
        self.start()
        self.assertEqual(self.chats.view(self.store)["said"], "")

    def test_closing_studio_ends_it_and_clears_up(self):
        self.start()
        self.running.stop_all()
        self.chats.end()
        self.assertFalse((self.store.data / "test_chat").exists())


if __name__ == "__main__":
    unittest.main()
