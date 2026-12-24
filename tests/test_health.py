"""/health: how she is running, from stored numbers alone. It must work when models, budget or Bluesky do not."""

import contextlib
import datetime as dt
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent import diagnostics, health, runtime
from agent.mind_state import MindStateStore
from agent.generator import generator
from agent.life import LifeJournal
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode
from agent.storage import read_json, write_json

NOW = dt.datetime(2026, 12, 16, 3, 0, tzinfo=dt.timezone.utc)
MONEY = {"daily_spend_usd": 0.412, "daily_budget_usd": 2.0, "monthly_spend_usd": 9.5, "monthly_budget_usd": 40.0,
         "active_reservations_usd": 0.02, "daily_images_count": 1, "max_daily_images": None}


class HealthCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.mind = MindStateStore(self.dir / "mind_state.json")
        self.journal = LifeJournal(self.dir / "life.json")
        self.channel = OperatorChannel(self.dir / "operator_channel.json", persist=lambda: None)
        for target, value in (("agent.mind_state.mind_store", lambda: self.mind), ("agent.life.journal", lambda: self.journal),
                              ("agent.operator_channel.OperatorChannel", lambda: self.channel), ("agent.vault.vault.vault_dir", self.dir),
                              ("agent.delivery.checkpoint", lambda: None)):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        money = patch("agent.budget_manager.budget_manager")
        budget = money.start()
        self.addCleanup(money.stop)
        budget.get_summary.return_value = dict(MONEY)
        budget.get_active_reservations.return_value = {"a": {}}


class TestReport(HealthCase):
    def test_it_shows_the_numbers(self):
        write_json(self.mind.path, {"recent_stream": [{"at": "2026-12-16T02:48:00+00:00", "activity": "crying on the stairs"}],
                                   "phone": {"next_check_at": "2026-12-16T04:30:00+00:00"}})
        write_json(self.dir / "outbox.json", {"a": {"status": "uncertain"}, "b": {"status": "delivered"}})
        self.channel.update("5", stage="running", inbound="secret")
        with patch("agent.diagnostics._today", return_value=dt.date(2026, 12, 16)):
            diagnostics.count("held_name", 2)
            diagnostics.count("life_too_long")
            diagnostics.count("canon_name")
            text = health.report(NOW)
        for part in ("last wakeup: 12 minutes ago", "next check: 2026-12-16 13:30 Seoul", "deliveries waiting: 1", "interrupted orders: 1",
                     "spent today: $0.41 of $2.00", "this month: $9.50 of $40.00", "held for open requests: $0.02 (1)",
                     "memory search: not built yet", "texts held back: 2 (name 2)", "life changes refused: 1 (too long 1)", "name or birthday notes: 1"):
            self.assertIn(part, text)

    def test_it_shows_the_alerts_that_no_longer_go_to_telegram(self):
        self.channel.record("alerts", "2026-12-15:delivery_pending", True)  # saved before alerts were kept here
        self.channel.record("alerts", "2026-12-16:model_unavailable", {"code": "model_unavailable", "at": "2026-12-16T02:00:00+00:00"})
        self.channel.record("alerts", "2026-12-01:backup_failing", {"code": "backup_failing", "at": "2026-12-01T02:00:00+00:00"})
        text = health.report(NOW)
        self.assertIn("alerts in the last 7 days: 1", text)  # the old entry has no time and was sent back then
        self.assertIn("2026-12-16 11:00 Seoul: Language model selection failed repeatedly", text)
        self.assertNotIn("backup", text.lower())

    def test_it_says_where_she_runs(self):
        with patch.dict("os.environ", {"GITHUB_ACTIONS": "true"}):
            self.assertIn("running: GitHub Actions", health.report(NOW))
            with patch.object(runtime, "always_on", True):
                self.assertIn("running: always-on process", health.report(NOW))
        with patch.dict("os.environ", {"GITHUB_ACTIONS": ""}):
            self.assertIn("running: single run", health.report(NOW))

    def test_nothing_anyone_said_and_no_secret_is_in_it(self):
        self.journal.change_life("2026-12-16", "cat", "Miso", private=True)
        self.channel.update("1", inbound="call me Tobiasz", reply="okay Tobiasz", ack_sent=True, stage="done")
        self.mind.set_right_now("the stairs", "crying", "alone", private=True)
        self.mind.add_stream({"location": "the stairs", "activity": "crying"})
        with patch("agent.config.config.telegram_bot_token", "123:token"), patch("agent.config.config.telegram_chat_id", "4455667"):
            text = health.report(NOW).lower()
        for private in ("miso", "tobiasz", "stairs", "crying", "alone", "token", "4455667"):
            self.assertNotIn(private, text)

    def test_one_unreadable_file_does_not_hide_the_rest(self):
        (self.dir / "outbox.json").write_text("{", encoding="utf-8")
        text = health.report(NOW)
        self.assertIn("deliveries waiting: unreadable", text)
        self.assertIn("spent today", text)

    def test_the_index_is_only_looked_at(self):
        from agent.memory_index import FILE_NAME, recall_life
        self.journal.record("2026-12-16", "the old bakery closed")
        recall_life(self.journal, "bakery", 3)
        before = (self.dir / FILE_NAME).read_bytes()
        self.assertIn("memory search: ready (1 entry)", health.report(NOW))
        self.assertEqual((self.dir / FILE_NAME).read_bytes(), before)
        (self.dir / FILE_NAME).write_bytes(b"broken")
        self.assertIn("memory search: damaged, is rebuilt on next use", health.report(NOW))

    def test_it_changes_nothing(self):
        self.mind.set_phone(NOW, [])
        before = {p.name: p.read_bytes() for p in self.dir.iterdir()}
        health.report(NOW)
        self.assertEqual({p.name: p.read_bytes() for p in self.dir.iterdir()}, before)


class TestCommand(HealthCase):
    def setUp(self):
        super().setUp()
        self.queue = self.dir / "telegram_inbox.json"
        self.notifier = OperatorNotifier()

    def run_inbox(self, texts, sent=True, **more):
        write_json(self.queue, {str(k): {"update_id": k, "text": t} for k, t in texts.items()})
        with contextlib.ExitStack() as stack:
            on = stack.enter_context
            on(execution_mode("live"))
            on(patch("agent.continuity.learn_interaction"))
            on(patch.object(self.notifier, "get_operator_messages", side_effect=lambda **k: list(read_json(self.queue, {}).values())))
            self.feel = on(patch.object(self.notifier, "_feel_about_message"))
            self.parse = on(patch.object(generator, "parse_operator_directive", return_value={
                "is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}))
            self.draft = on(patch.object(generator, "generate_operator_reply", return_value=("ok", "mock")))
            self.send = on(patch.object(self.notifier, "send_telegram_message", return_value=sent))
            return self.notifier.process_operator_inbox(None, **more)

    def test_it_is_answered_without_a_model_and_leaves_no_trace_in_her_memory(self):
        for text in ("/health", " /Health ", "/health@some_bot"):
            with self.subTest(text):
                self.assertEqual(self.run_inbox({1: text}, actions_available=False), 0)
                self.assertFalse(self.send.call_args.args[0].startswith("["))
                for model in (self.parse, self.draft, self.feel):
                    model.assert_not_called()
                self.assertEqual(self.channel.load()["turns"], {})
                self.assertEqual(read_json(self.queue, {}), {})

    def test_chat_waiting_next_to_it_is_still_answered(self):
        self.assertEqual(self.run_inbox({1: "hey", 2: "/health"}), 1)
        self.assertEqual([c.args[0] == "ok" for c in self.send.call_args_list], [False, True])
        self.assertEqual(list(self.channel.load()["turns"]), ["1"])

    def test_an_interrupted_order_does_not_block_it(self):
        self.channel.update("1", stage="running")
        with patch.object(self.notifier, "operational_alert"):
            self.run_inbox({1: "/post x", 2: "/health"})
        self.assertIn("interrupted orders: 1", self.send.call_args.args[0])

    def test_feelings_are_listed_the_same_way(self):
        from agent.state_manager import StateManager, state_manager
        mine = StateManager(self.dir / "agent_state.json")
        mine.record_feelings({"clingy": 0.7, "calm": 0.2}, "goodnight came early", "private")
        with patch.object(state_manager, "_state", mine.get_state()), patch("builtins.print") as log:
            for text in ("/feelings", " /Feelings ", "/feelings@some_bot"):
                with self.subTest(text):
                    self.assertEqual(self.run_inbox({1: text}, actions_available=False), 0)
                    sent = self.send.call_args.args[0]
                    for part in ("clingy", "calm", "goodnight came early"):
                        self.assertIn(part, sent)
                    for model in (self.parse, self.draft, self.feel):
                        model.assert_not_called()
                    self.assertEqual(self.channel.load()["turns"], {})
                    self.assertEqual(read_json(self.queue, {}), {})
        self.assertNotIn("clingy", str(log.call_args_list))  # logs may be shared

    def test_unreadable_feelings_do_not_stop_his_other_messages(self):
        from agent.state_manager import state_manager
        with patch.object(state_manager, "get_state", side_effect=ValueError("broken")):
            self.assertEqual(self.run_inbox({1: "/feelings", 2: "hey"}), 1)
        self.assertIn("unreadable", self.send.call_args_list[0].args[0])

    def test_both_commands_in_one_go_are_each_answered(self):
        self.run_inbox({1: "/health", 2: "/feelings"})
        self.assertEqual(self.send.call_count, 2)
        self.assertIn("running:", self.send.call_args_list[0].args[0])
        self.assertNotIn("running:", self.send.call_args_list[1].args[0])
        self.draft.assert_not_called()

    def test_talking_about_health_is_not_the_command(self):
        self.run_inbox({1: "how is your /health today"})
        self.draft.assert_called_once()


if __name__ == "__main__":
    unittest.main()
