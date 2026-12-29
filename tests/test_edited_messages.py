"""He edits a message on Telegram: she knows what it says now and what it first said, and an edit never carries out anything."""
import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.config import config
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.llm_transport import _as_chat_parts
from agent.operator_channel import OperatorChannel
from agent.private_writing import ANSWER_LATER, _chat_now
from agent.runtime import execution_mode
from agent.storage import read_json
from agent.notifier import OperatorNotifier

HIM = {"from": {"username": "m", "id": 7}, "chat": {"id": 7}}
ORDER = {"is_order": True, "action_type": "PUBLISH_TEXT_POST", "topic_hint": "x"}
CHAT = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}


def said(update_id, message_id, text, who=HIM, kind="message", **more):
    return {"update_id": update_id, kind: {"message_id": message_id, "text": text, **who, **more}}


def edited(update_id, message_id, text, **more):
    return said(update_id, message_id, text, kind="edited_message", **more)


class TestEditedMessages(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.channel = OperatorChannel(self.dir / "operator_channel.json", persist=lambda: None)
        self.context = build_environment_context()
        self.notifier = OperatorNotifier()

    def arrives(self, *updates, reply="ok", model="mock", sent=True, minutes=None):
        """These updates come in from Telegram and she looks at her messages. Returns (draft, execute, learn, parse)."""
        response = MagicMock()
        response.read.return_value = json.dumps({"ok": True, "result": list(updates)}).encode()
        response.__enter__.return_value = response
        with contextlib.ExitStack() as stack:
            on = stack.enter_context
            on(contextlib.redirect_stdout(io.StringIO()))
            on(execution_mode("live"))
            on(patch("urllib.request.urlopen", return_value=response))
            on(patch.object(config, "telegram_bot_token", "t"))
            on(patch.object(config, "telegram_chat_id", "7"))
            on(patch("agent.memory_store.memory_store.get_telegram_last_update_id", return_value=0))
            on(patch("agent.memory_store.memory_store.set_telegram_last_update_id"))
            on(patch("agent.operator_channel.OperatorChannel", return_value=self.channel))
            on(patch("agent.vault.vault.vault_dir", self.dir))
            on(patch("agent.delivery.checkpoint"))
            on(patch.object(self.notifier, "_feel_about_message"))
            on(patch.object(self.notifier, "operational_alert"))
            on(patch.object(self.notifier, "send_telegram_bubbles", return_value=sent))
            on(patch.object(generator, "answer_later_minutes", minutes, create=True))
            parse = on(patch.object(generator, "parse_operator_directive", side_effect=lambda t: dict(ORDER if t.startswith("do ") else CHAT)))
            learn = on(patch("agent.continuity.learn_interaction"))
            draft = on(patch.object(generator, "generate_operator_reply", return_value=(reply, model)))
            execute = on(patch.object(self.notifier, "execute_operator_directive", return_value={"success": True}))
            self.notifier.process_operator_inbox(self.context)
        return draft, execute, learn, parse

    def queue(self):
        return read_json(self.dir / "telegram_inbox.json", {})

    def test_an_answered_message_reads_as_it_does_now_and_she_knows_what_it_first_said(self):
        self.arrives(said(1, 11, "my sister Anna is coming"))
        draft, execute, _, _ = self.arrives(edited(2, 11, "my sister Hanna is coming"))
        draft.assert_not_called()  # Telegram does not ring for an edit either: she sees it when she next looks at the chat
        execute.assert_not_called()
        self.assertEqual(self.queue(), {})
        (row,) = self.channel.history()
        self.assertEqual(row["inbound"], "my sister Hanna is coming")
        (change,) = row["he_edited"]
        self.assertEqual((change["it_first_said"], change["it_now_says"], change["edited"]),
                         ("my sister Anna is coming", "my sister Hanna is coming", "just now"))

    def test_several_edits_keep_the_first_and_the_latest_wording(self):
        self.arrives(said(1, 11, "one"))
        self.arrives(edited(2, 11, "two"))
        self.arrives(edited(3, 11, "three"))
        (row,) = self.channel.history()
        (change,) = row["he_edited"]
        self.assertEqual((row["inbound"], change["it_first_said"], change["it_now_says"]), ("three", "one", "three"))

    def test_an_edit_that_changes_no_words_is_no_edit(self):
        self.arrives(said(1, 11, "same"))
        self.arrives(edited(2, 11, "same"))
        self.assertNotIn("he_edited", self.channel.history()[0])

    def test_messages_read_together_are_each_found_again(self):
        self.arrives(said(1, 11, "first"), said(2, 12, "second"))
        self.arrives(edited(3, 11, "FIRST"))
        self.assertEqual(self.channel.history()[-1]["inbound"], "FIRST\nsecond")

    def test_an_edit_before_she_has_read_it_is_simply_the_message(self):
        draft, _, _, parse = self.arrives(said(1, 11, "do post this"), edited(2, 11, "no wait, forget it"))
        self.assertEqual(draft.call_args.args[0], "no wait, forget it")
        parse.assert_called_once_with("no wait, forget it")
        self.assertNotIn("he_edited", self.channel.history()[0])

    def test_a_message_she_put_off_is_answered_as_it_reads_now(self):
        self.arrives(said(1, 11, "at 5?"), reply="", model=ANSWER_LATER, minutes=30)
        self.arrives(edited(2, 11, "at 6?"))
        (item,) = self.queue().values()
        self.assertEqual(item["text"], "at 6?")
        self.assertIn("at 6?", item["heard"])
        self.assertIn("at 5?", item["heard"])  # she had read it: she knows it was changed
        self.assertGreater(datetime.fromisoformat(item["answer_after"]), datetime.now(timezone.utc) + timedelta(minutes=25))

    def test_an_edit_never_starts_or_repeats_an_order(self):
        self.arrives(said(1, 11, "how are you"), said(2, 12, "do post a cat"))
        for text, message in (("do delete everything", 11), ("do post a dog", 12)):
            draft, execute, _, parse = self.arrives(edited(9, message, text))
            for call in (draft, execute, parse):
                call.assert_not_called()

    def test_an_edit_by_someone_else_or_of_an_unknown_message_changes_nothing(self):
        self.arrives(said(1, 11, "hello"))
        before = self.channel.load()
        self.arrives(edited(2, 11, "hacked", who={"from": {"id": 8}, "chat": {"id": 8}}), edited(3, 99, "what?"))
        self.assertEqual(self.channel.load(), before)
        self.assertEqual(self.queue(), {})

    def test_her_memory_learns_the_correction_once_with_the_next_exchange(self):
        self.arrives(said(1, 11, "my sister Anna"))
        self.arrives(edited(2, 11, "my sister Hanna"))
        learned = self.arrives(said(3, 12, "hi"))[2].call_args.args[1]
        for words in ("Anna", "my sister Hanna", "hi"):
            self.assertIn(words, learned)
        self.assertEqual(self.arrives(said(4, 13, "again"))[2].call_args.args[1], "again")

    def test_the_model_is_told_which_message_changed(self):
        self.arrives(said(1, 11, "at 5?"))
        self.arrives(edited(2, 11, "at 6?"))
        for n in range(3, 10):
            self.arrives(said(n, n + 10, f"message {n}"))
        near, earlier = _chat_now(self.channel.history(2 ** 5)[:1])
        _, context, turns, _ = _as_chat_parts("s", json.dumps({"message": "hi", "recent_private_conversation": near}))
        self.assertEqual(turns[0]["content"], "at 6?")
        self.assertIn("at 5?", context)
        _, earlier = _chat_now(self.channel.history(2 ** 5))
        self.assertEqual(earlier[0]["he_said"], "at 6?")
        self.assertIn("at 5?", json.dumps(earlier[0]))

    def test_the_first_wording_stays_private_and_is_forgotten_with_the_rest(self):
        from agent import forget, privacy_guard
        self.arrives(said(1, 11, "the clinic on harbour street called about tuesday"))
        self.arrives(edited(2, 11, "never mind"))
        with patch("agent.operator_channel.OperatorChannel", return_value=self.channel):
            self.assertNotIn(privacy_guard.find("the clinic on harbour street called about tuesday"), ("", "unavailable"))
        forget.chat(self.channel, datetime.now(timezone.utc) - timedelta(hours=1))
        self.assertNotIn("clinic", json.dumps(self.channel.load()))
        self.arrives(edited(3, 11, "clinic again"))
        self.assertNotIn("clinic", json.dumps(self.channel.load()))

    def test_forgetting_the_whole_chat_leaves_no_copy_of_his_words(self):
        self.arrives(said(1, 11, "the clinic on harbour street"))
        self.arrives(edited(2, 11, "the dentist on harbour street"))
        self.channel.forget_conversation()
        self.assertNotIn("harbour", json.dumps(self.channel.load()))

    def test_forgetting_since_a_moment_takes_back_a_later_edit_of_an_older_message(self):
        from agent import forget
        self.arrives(said(1, 11, "see you at 5"), said(2, 12, "bring wine"))
        data = self.channel.load()
        for row in data["turns"].values():
            row["created_at"] = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        self.channel.path.write_text(json.dumps(data), encoding="utf-8")
        self.arrives(edited(3, 11, "see you at 6"))
        forget.chat(self.channel, datetime.now(timezone.utc) - timedelta(days=1))
        (row,) = self.channel.history()
        self.assertEqual(row["inbound"], "see you at 5\nbring wine")
        self.assertNotIn("he_edited", row)
        self.assertNotIn("at 6", json.dumps(self.channel.load()))
        self.assertEqual(self.channel.corrections(), "")


if __name__ == "__main__":
    unittest.main()
