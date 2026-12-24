"""
tests/test_budget_manager.py — Unit tests for Cost Tracking & Budget Guardrails.
"""

import shutil
import tempfile
import unittest
import pathlib
from unittest.mock import patch

from agent.budget_manager import BudgetManager
from agent.config import config


class TestBudgetManager(unittest.TestCase):
    def setUp(self):
        self.test_dir = pathlib.Path(tempfile.mkdtemp())
        self.ledger_file = self.test_dir / "test_budget.json"
        self.mgr = BudgetManager(ledger_file=self.ledger_file)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_daily_budget_limit(self):
        # Should be within budget initially
        can_spend, _ = self.mgr.can_spend(0.10)
        self.assertTrue(can_spend)

        # Spend up to the limit via reserve + reconcile
        res_id = self.mgr.reserve(config.daily_ai_budget - 0.01, "test_action")
        self.assertIsNotNone(res_id)
        self.mgr.reconcile(res_id, actual_cost_usd=config.daily_ai_budget - 0.01, action_type="test_action")
        can_spend_small, _ = self.mgr.can_spend(0.005)
        self.assertTrue(can_spend_small)

        # Exceed limit
        can_spend_large, reason = self.mgr.can_spend(0.05)
        self.assertFalse(can_spend_large)
        self.assertIn("Daily budget reached", reason)

    def test_daily_image_limit(self):
        # Check initial image permission
        can_img, _ = self.mgr.can_generate_image()
        self.assertTrue(can_img)

        # Exhaust images via reserve + reconcile
        with patch.object(config, "wakeup_max_images_per_day", 3):
            for _ in range(3):
                res_id = self.mgr.reserve(0.045, "image_generation", provider="kie")
                self.mgr.reconcile(res_id, actual_cost_usd=0.045, action_type="image_generation")
            can_img_now, reason = self.mgr.can_generate_image()
        self.assertFalse(can_img_now)
        self.assertIn("Daily image limit reached", reason)

    def test_calculate_token_cost(self):
        # Claude Sonnet 5.5: $2.00/M prompt, $10.00/M completion
        # 1,000 prompt tokens = $0.002, 1,000 completion tokens = $0.010 -> $0.012
        cost = self.mgr.calculate_token_cost("anthropic/claude-sonnet-5.5", 1000, 1000)
        self.assertAlmostEqual(cost, 0.012, places=5)

        # Found without its maker's name, at the price OpenRouter lists.
        cost_ds = self.mgr.calculate_token_cost("deepseek-v4.1-flash", 10000, 10000)
        self.assertEqual(cost_ds, self.mgr.calculate_token_cost("deepseek/deepseek-v4.1-flash", 10000, 10000))
        self.assertLess(cost_ds, cost)

    def test_reconcile_token_usage(self):
        res_id = self.mgr.reserve(0.02, "post_text")
        actual = self.mgr.calculate_token_cost("anthropic/claude-sonnet-5.5", 500, 100)
        cost = self.mgr.reconcile(
            reservation_id=res_id,
            actual_cost_usd=actual,
            model="anthropic/claude-sonnet-5.5",
            prompt_tokens=500,
            completion_tokens=100,
            action_type="post_text",
            details="test post generation",
        )
        self.assertGreater(cost, 0.0)

        summary = self.mgr.get_summary()
        self.assertGreater(summary["daily_spend_usd"], 0.0)
        self.assertEqual(summary["daily_tokens"], 600)
        self.assertEqual(summary["monthly_tokens"], 600)

    def test_reconcile_image_spend_and_release(self):
        res_id = self.mgr.reserve(0.045, "image_generation", provider="kie")
        cost = self.mgr.reconcile(res_id, actual_cost_usd=0.045, action_type="image_generation", details="street selfie")
        self.assertEqual(cost, 0.045)
        summary = self.mgr.get_summary()
        self.assertEqual(summary["daily_images_count"], 1)

        held = self.mgr.reserve(0.045, "image_generation", provider="kie")
        self.assertGreater(self.mgr.get_reserved_amount(), 0.0)
        self.mgr.release(held)
        self.assertEqual(self.mgr.get_reserved_amount(), 0.0)


if __name__ == "__main__":
    unittest.main()
