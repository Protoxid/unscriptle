import contextlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent.config import config
from agent.delivery import Outbox
from agent.generator import generator
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode
from agent.storage import read_json, write_json
from agent.vault import vault
from scripts import maintain



class TestOperatorRecovery(unittest.TestCase):
    """An interrupted order can be found and closed from GitHub without exposing or repeating it."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / ".vault").mkdir()
        for name, value in (("vault_dir", root / ".vault"), ("enc_file", root / "vault.enc"),
                            ("data_dir", root), ("digest_file", root / "digest"), ("_state_restored", False), ("_opened", False)):
            patcher = patch.object(vault, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.channel = OperatorChannel(persist=lambda: None)
        self.channel.update("41", stage="done", inbound="PRIVATE-A", reply="PRIVATE-B", ack_sent=True)
        self.channel.update("42", stage="running", inbound="PRIVATE-C", reply="PRIVATE-D", ack_sent=True,
                            directive={"action_type": "PRIVATE-E"})
        Outbox(persist=lambda: None).prepare("k", "PRIVATE-ENDPOINT", {"text": "PRIVATE-F"})

    def run_tool(self, *args):
        out = io.StringIO()
        with patch.object(sys, "argv", ["maintain.py", *args]), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            try:
                code = maintain.main()
            except SystemExit as stop:
                code = stop.code
            if vault.enc_file.exists():  # no command leaves a readable copy; the tests look inside as the next start would
                self.assertEqual([p.name for p in vault.vault_dir.iterdir() if p.suffix != ".lock"], [])
                self.assertTrue(vault.load_vault())
        return code, out.getvalue()

    def test_list_prints_numbers_only(self):
        code, out = self.run_tool("interrupted-orders")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.strip().splitlines()[-1]),
                         {"interrupted_orders": ["42"], "unconfirmed_deliveries": 1})
        self.assertNotIn("PRIVATE", out)

    def test_pending_deliveries_prints_ids_and_status_only(self):
        code, out = self.run_tool("pending-deliveries")
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(out),
            {"deliveries": {"k": {"endpoint": "PRIVATE-ENDPOINT", "status": "prepared"}}},
        )
        self.assertNotIn("PRIVATE-F", out)

    def test_resolve_delivery_abandon_and_receipt_clear_pending_without_exposing_text(self):
        code, out = self.run_tool("resolve-delivery", "k", "--abandon", "--evidence", "run 1")
        self.assertEqual(code, 0)
        self.assertIn("abandoned", out)
        self.assertNotIn("PRIVATE", out)
        self.assertEqual(Outbox(persist=lambda: None).pending(), {})

        Outbox(persist=vault.save_vault).prepare("k2", "telegram.sendMessage", {"text": "PRIVATE-G"})
        code, out = self.run_tool("resolve-delivery", "k2", "--receipt", "12345", "--evidence", "run 2")
        self.assertEqual(code, 0)
        self.assertIn("delivered", out)
        self.assertNotIn("PRIVATE", out)
        self.assertEqual(Outbox(persist=lambda: None).pending(), {})

    def test_close_ends_only_that_order_and_does_not_run_it(self):
        with patch("agent.notifier.OperatorNotifier.execute_operator_directive") as execute:
            code, out = self.run_tool("resolve-operator", "42", "--evidence", "run 1")
        self.assertEqual(code, 0)
        execute.assert_not_called()
        self.assertNotIn("PRIVATE", out)
        row = self.channel.load()["turns"]["42"]
        self.assertEqual((row["stage"], row["result"]["status"]), ("done", "operator_reviewed_no_retry"))
        self.assertIn('"interrupted_orders": []', self.run_tool("interrupted-orders")[1])

    def test_a_finished_or_unknown_order_is_refused(self):
        for key in ("41", "99"):
            code, out = self.run_tool("resolve-operator", key, "--evidence", "run 1")
            self.assertNotEqual(code, 0)
            self.assertNotIn("PRIVATE", out)

    def test_forgetting_the_chat_clears_its_words_and_keeps_its_times(self):
        self.channel.update("43", stage="done", inbound="my name is Tobiasz", reply="PRIVATE-H", ack_sent=True,
                            created_at="2026-12-16T10:00:00+00:00", directive={"pending_action": "PUBLISH_TEXT_POST"})
        self.channel.update("44", stage="done", inbound="PRIVATE-I", reply="", ack_sent=False)  # its answer was never sent
        self.channel.record("notes", "daily:2026-12-16", {"text": "PRIVATE-J", "sent": True})
        self.channel.record("outreach", "o1", {"sent": True, "sent_at": "2026-12-16T09:00:00+00:00", "message": "PRIVATE-K",
                                               "photo_scene": "PRIVATE-L"})
        write_json(vault.vault_dir / "mind_state.json", {"public_chapters": [{"period": "p", "summary": "her public weeks"}],
                                                         "operator_chapters": [{"period": "p", "summary": "PRIVATE-M"}]})
        code, out = self.run_tool("forget-telegram-chat")
        self.assertEqual(code, 0)
        self.assertNotIn("PRIVATE", out)
        self.assertEqual(json.loads(out.strip().splitlines()[-1]),
                         {"forgotten_messages": 2, "forgotten_notes": 1, "forgotten_outreach": 1, "forgotten_weeks_with_him": 1,
                          "scrubbed_outbox_messages": 0, "kept_unfinished": 2})
        mind = read_json(vault.vault_dir / "mind_state.json", {})
        self.assertEqual((mind["operator_chapters"], mind["public_chapters"]), ([], [{"period": "p", "summary": "her public weeks"}]))
        data = OperatorChannel(persist=lambda: None).load()
        # Only the interrupted order (42) is still there to see.
        self.assertEqual([h["inbound"] for h in OperatorChannel(persist=lambda: None).history()], ["PRIVATE-C"])
        old = data["turns"]["43"]
        self.assertEqual((old["inbound"], old["reply"], old["directive"]), ("", "", {}))
        self.assertEqual((old["created_at"], old["ack_sent"], old["stage"]), ("2026-12-16T10:00:00+00:00", True, "done"))
        # An interrupted order and a message whose answer never went out are left for their own handling.
        self.assertEqual(data["turns"]["42"]["inbound"], "PRIVATE-C")
        self.assertEqual(data["turns"]["44"]["inbound"], "PRIVATE-I")
        self.assertEqual(data["notes"]["daily:2026-12-16"], {"text": "", "sent": True})
        self.assertEqual(data["outreach"]["o1"], {"sent": True, "sent_at": "2026-12-16T09:00:00+00:00", "message": "", "photo_scene": ""})
        self.assertEqual(data["his_names"], ["tobiasz"])

    def test_what_is_pushed_to_github_already_lacks_the_weeks_with_him(self):
        write_json(vault.vault_dir / "mind_state.json", {"operator_chapters": [{"period": "p", "summary": "PRIVATE-M"}]})
        pushed = []
        with patch("agent.delivery.checkpoint", lambda: pushed.append(read_json(vault.vault_dir / "mind_state.json", {}))):
            self.assertEqual(self.run_tool("forget-telegram-chat")[0], 0)
        self.assertTrue(pushed)
        self.assertEqual(pushed[-1]["operator_chapters"], [])

    def test_forgetting_her_memories_of_him_keeps_everything_else(self):
        path = vault.vault_dir / "continuity.json"
        write_json(path, {
            "events": {"e1": {"scope": "operator", "text": "PRIVATE-N"}, "e2": {"scope": "public", "text": "pub"},
                       "e3": {"scope": "private:did:plc:x", "text": "a dm"}},
            "memories": {"m1": {"scope": "operator", "subject": "operator", "text": "PRIVATE-O"},
                         "m2": {"scope": "operator", "subject": "self", "text": "PRIVATE-P"}, "m3": {"scope": "public", "text": "pub"}},
            "commitments": {"c1": {"scope": "operator", "text": "PRIVATE-Q"}},
            "pursuits": {}, "artifacts": {}, "drafts": {}, "applied": ["a"], "world": {}})
        pushed = []
        with patch("agent.delivery.checkpoint", lambda: pushed.append(read_json(path, {}))):
            code, out = self.run_tool("forget-memories-of-him")
        self.assertEqual(code, 0)
        self.assertNotIn("PRIVATE", out)
        self.assertEqual(json.loads(out.strip().splitlines()[-1]),
                         {"forgotten_memories": 2, "forgotten_promises": 1, "forgotten_records": 1, "forgotten_other": 0})
        data = read_json(path, {})
        self.assertEqual((set(data["events"]), set(data["memories"]), data["commitments"], data["applied"]),
                         ({"e2", "e3"}, {"m3"}, {}, ["a"]))
        self.assertEqual(pushed[-1]["memories"], data["memories"])  # what reaches GitHub is already cleared

    def test_his_name_stays_protected_after_the_chat_is_forgotten(self):
        from agent import privacy_guard
        self.channel.update("43", stage="done", inbound="my name is Tobiasz by the way", reply="ok", ack_sent=True)
        self.assertEqual(self.run_tool("forget-telegram-chat")[0], 0)
        self.assertEqual(privacy_guard.find("tobiasz says hi"), "name")

    def test_the_nightly_memory_does_not_read_forgotten_turns(self):
        from agent.memory_index import conversation_rows
        self.assertEqual(self.run_tool("forget-telegram-chat")[0], 0)
        rows = json.dumps(conversation_rows(OperatorChannel(persist=lambda: None)))
        self.assertNotIn("PRIVATE-A", rows)
        self.assertNotIn("PRIVATE-B", rows)

class TestAbandonedReply(unittest.TestCase):
    """Abandoning a reply closes that message for good; it must not hold up what he wrote afterwards."""

    CHAT = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
    ORDER = {"is_order": True, "action_type": "PUBLISH_TEXT_POST", "topic_hint": "x", "needs_clarification": False}

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / ".vault").mkdir()
        self.queue = root / ".vault" / "telegram_inbox.json"
        self.notifier = OperatorNotifier()
        self.online, self.sent = False, []
        self.learn = self.use(patch("agent.continuity.learn_interaction"))
        self.alert = self.use(patch.object(self.notifier, "operational_alert"))
        self.order = self.use(patch.object(self.notifier, "execute_operator_directive", return_value={"success": True}))
        self.parse = self.use(patch.object(generator, "parse_operator_directive", return_value=dict(self.CHAT)))
        self.draft = self.use(patch.object(generator, "generate_operator_reply", return_value=("first reply", "mock")))
        for p in (patch.object(vault, "vault_dir", root / ".vault"), patch("agent.delivery.checkpoint"),
                  patch("agent.telegram_transport.urllib.request.urlopen", side_effect=self.telegram),
                  patch.object(config, "dry_run", False), patch.object(config, "telegram_bot_token", "1:test"),
                  patch.object(config, "telegram_chat_id", "42"),
                  patch.object(self.notifier, "_log_to_outbox"), patch.object(self.notifier, "_feel_about_message"),
                  patch.object(self.notifier, "get_operator_messages", side_effect=lambda **k: list(read_json(self.queue, {}).values()))):
            self.use(p)

    def use(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def telegram(self, request, timeout=0):
        if not self.online:
            raise TimeoutError
        self.sent.append(json.loads(request.data)["text"])
        return contextlib.closing(io.BytesIO(json.dumps({"ok": True, "result": {"message_id": len(self.sent)}}).encode()))

    def write(self, *keys):
        write_json(self.queue, {**read_json(self.queue, {}), **{str(k): {"update_id": k, "text": f"message {k}"} for k in keys}})

    def run_inbox(self):
        with execution_mode("live"), contextlib.redirect_stdout(io.StringIO()):
            return self.notifier.process_operator_inbox(None)

    def lose_and_abandon(self, reply="first reply"):
        self.draft.return_value = (reply, "mock")
        self.write(1)
        self.assertEqual(self.run_inbox(), 0)
        outbox = Outbox()
        (key,) = outbox.pending()
        self.online = True
        self.assertEqual(self.run_inbox(), 0)  # still uncertain: held for review, not sent twice
        self.assertEqual(self.sent, [])
        self.assertTrue(self.notifier.has_waiting_message())
        outbox.update(key, status="abandoned")
        self.draft.return_value = ("second reply", "mock")

    def test_later_messages_are_answered_and_the_abandoned_reply_is_not_sent(self):
        for reply in ("first reply", "one || two", "long " * 1500):
            with self.subTest(reply[:12]):
                self.online, self.sent[:] = False, []
                for name in ("outbox.json", "operator_channel.json"):
                    (self.queue.parent / name).unlink(missing_ok=True)
                self.lose_and_abandon(reply)
                self.write(2)
                self.assertEqual(self.run_inbox(), 1)
                self.assertEqual(self.sent, ["second reply"])
                self.assertFalse(self.notifier.has_waiting_message())

    def test_alone_it_no_longer_counts_as_waiting_or_as_talking(self):
        self.lose_and_abandon()
        self.assertEqual(self.run_inbox(), 0)
        self.assertFalse(self.notifier.has_waiting_message())
        self.assertEqual(self.sent, [])
        row = OperatorChannel().load()["turns"]["1"]
        self.assertEqual((row["stage"], row["inbound"], row["ack_sent"]), ("done", "message 1", False))
        self.assertEqual(OperatorChannel().history(), [])  # she does not believe she said it
        self.learn.assert_not_called()

    def test_an_order_whose_answer_was_abandoned_is_not_carried_out_late(self):
        self.parse.return_value = dict(self.ORDER)
        self.lose_and_abandon()
        self.run_inbox()
        self.order.assert_not_called()
        self.assertEqual(self.alert.call_args.args, ("operator_command_unconfirmed",))
        self.assertFalse(self.notifier.has_waiting_message())


if __name__ == "__main__":
    unittest.main()
