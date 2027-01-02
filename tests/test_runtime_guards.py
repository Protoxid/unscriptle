import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from agent.budget_manager import BudgetManager
from agent.config import config
from agent.generator import ContentGenerator
from agent.runtime import execution_mode


class TestRuntimeGuards(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "budget.json"
        self.budget = BudgetManager(self.path)

    def test_parallel_reservations_cannot_overbook(self):
        with patch.object(config, "daily_ai_budget", .1):
            def reserve(_):
                return BudgetManager(self.path).reserve(.06)
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(reserve, range(8)))
        self.assertEqual(sum(bool(r) for r in results), 1)

    def test_submitted_request_does_not_expire(self):
        reservation = self.budget.reserve(.05)
        self.budget.mark_submitted(reservation, "provider-id")
        data = self.budget._load_ledger()
        data["active_reservations"][reservation]["timestamp"] = "2000-01-01T00:00:00+00:00"
        self.budget._save_ledger(data)
        self.assertIn(reservation, BudgetManager(self.path).get_active_reservations())

    def test_reconcile_is_idempotent(self):
        reservation = self.budget.reserve(.05)
        self.budget.reconcile(reservation, .03)
        self.budget.reconcile(reservation, .03)
        self.assertAlmostEqual(self.budget.get_summary()["daily_spend_usd"], .03)

    def test_nonfinite_cost_rejected_without_corruption(self):
        before = self.path.read_bytes()
        for invalid in (float("nan"), float("inf"), -.01):
            with self.assertRaises(ValueError):
                self.budget.reserve(invalid)
            with self.assertRaises(ValueError):
                self.budget.reconcile(None, invalid)
        self.assertEqual(self.path.read_bytes(), before)

    def test_corrupt_budget_does_not_reset_to_zero(self):
        self.path.write_text("invalid", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            self.budget.reserve(.01)

    def test_each_billed_model_attempt_is_accounted(self):
        generator = ContentGenerator()
        def query(model, *args):
            generator.last_usage = {"cost": .01, "prompt_tokens": 1, "completion_tokens": 1}
            return None if model == config.primary_text_model else "a reply"
        with patch("agent.generator.budget_manager", self.budget), patch.object(generator, "_query_openrouter", side_effect=query):
            self.assertEqual(generator._call_llm("system", "user")[0], "a reply")
        self.assertAlmostEqual(self.budget.get_summary()["daily_spend_usd"], .02)
        self.assertEqual(len(self.budget._load_ledger()["history"]), 2)

    def test_offline_never_queries_or_reserves(self):
        generator = ContentGenerator()
        with execution_mode("offline"), patch.object(generator, "_query_openrouter") as request, patch("agent.generator.budget_manager.reserve") as reserve:
            self.assertEqual(generator._call_llm("system", "user"), (None, "offline"))
            request.assert_not_called()
            reserve.assert_not_called()

    def test_preview_cannot_mutate_bluesky(self):
        from agent.bsky_client import BlueskyClient
        client = BlueskyClient()
        with execution_mode("preview"), patch.object(client, "_xrpc_post_raw") as request:
            client.xrpc_post("com.atproto.repo.createRecord", {})
            request.assert_not_called()

    def test_short_promises_are_preserved(self):
        from agent.validator import validator
        for text in ("same", "i'll find the title", "i will check"):
            ok, clean, reason = validator.validate_outgoing_text(text, "reply", False)
            self.assertTrue(ok, reason)
            self.assertEqual(text, clean)

    def test_operator_acknowledgment_does_not_instruct_fictional_success(self):
        from agent.context_engine import build_environment_context
        generator = ContentGenerator()
        with patch.object(generator, "_call_llm", return_value=("i can try, my human", "mock")) as call:
            generator.generate_operator_reply("post a photo", build_environment_context(), {"is_order": True, "action_type": "PUBLISH_IMAGE_POST"})
        prompt = call.call_args.args[0]
        self.assertIn("It has not happened yet, so don't say it has", prompt)
        self.assertNotIn("NEVER say you cannot", prompt)

    def test_reconciled_llm_call_marks_submitted_once_and_records_request_id(self):
        generator = ContentGenerator()
        def query(model, *args):
            generator.last_usage = {"cost": .001, "prompt_tokens": 100, "completion_tokens": 20, "request_id": "gen-req-123"}
            return "hello"
        with patch("agent.generator.budget_manager", self.budget), \
             patch.object( self.budget, "mark_submitted", wraps=self.budget.mark_submitted) as mark_sub, \
             patch.object(generator, "_query_openrouter", side_effect=query):
            text, used_model = generator._call_llm("system", "user")
        self.assertEqual(text, "hello")
        self.assertEqual(used_model, config.primary_text_model)
        self.assertEqual(mark_sub.call_count, 1)
        history = self.budget._load_ledger()["history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].get("request_id"), "gen-req-123")
        self.assertTrue(history[0].get("reservation_id", "").startswith("res_"))

    def test_consecutive_model_unavailable_detection_and_alert(self):
        import agent.runner as runner_mod
        from agent.notifier import notifier
        log_file = Path(self.temp.name) / "tick_history.jsonl"
        rows = [
            {"event": "discussion_selection", "dry_run": False, "diagnostics": {"selection": "model_unavailable"}},
            {"event": "discussion_selection", "dry_run": False, "diagnostics": {"selection": "model_unavailable"}},
            {"event": "discussion_selection", "dry_run": False, "diagnostics": {"selection": "model_unavailable"}},
        ]
        log_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        from agent.tick_log import _has_consecutive_model_unavailable
        with patch.object(runner_mod, "TICK_LOG_FILE", log_file):
            self.assertTrue(_has_consecutive_model_unavailable(3))
        import contextlib
        import io
        with patch.object(notifier, "send_telegram_message", return_value=True) as send, \
             contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertTrue(notifier.operational_alert("model_unavailable", dry_run=True))
        send.assert_not_called()  # alerts are kept for /health and the log, not sent
        self.assertIn("Language model selection failed repeatedly", log.getvalue())
