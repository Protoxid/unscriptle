"""What her model calls cost: prices and abilities from OpenRouter's own list, short thinking, reuse, and where it went."""
import datetime as dt
import json
import pathlib
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from agent import model_catalog
from agent.budget_manager import BudgetManager
from agent.config import config
from agent.generator import ContentGenerator
from agent.runtime import execution_mode

UTC = dt.timezone.utc
MODELS = {"data": [
    {"id": "lab/thinker", "pricing": {"prompt": "0.000004", "completion": "0.00002", "input_cache_write_1h": "0.000008"},
     "reasoning": {"mandatory": True, "supported_efforts": ["max", "high", "low"], "default_effort": "high"},
     "supported_parameters": ["max_tokens", "reasoning"], "architecture": {"input_modalities": ["text", "image"]}},
    {"id": "lab/quick", "pricing": {"prompt": "0.000001", "completion": "0.000002",
                                    "overrides": [{"min_prompt_tokens": 1000, "prompt": "0.000005", "completion": "0.00001"}]},
     "reasoning": {"mandatory": False, "default_enabled": False},
     "supported_parameters": ["max_tokens", "temperature"], "architecture": {"input_modalities": ["text"]}},
    {"id": "lab/calm", "pricing": {"prompt": "0.000001", "completion": "0.000002"},
     "reasoning": {"mandatory": True, "supported_efforts": ["high", "medium", "low"], "default_effort": "medium"},
     "supported_parameters": ["max_tokens"], "architecture": {"input_modalities": ["text"]}},
]}


def response(body):
    found = MagicMock()
    found.read.return_value = json.dumps(body).encode("utf-8")
    found.__enter__.return_value = found
    return found


class CatalogCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.catalog = model_catalog.ModelCatalog(self.root / "models.json")
        for target in ("agent.model_catalog.catalog", "agent.budget_manager.catalog", "agent.llm_transport.catalog"):
            patcher = patch(target, self.catalog)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.ledger = BudgetManager(self.root / "ledger.json")

    def read_list(self, body=MODELS):
        with patch("agent.model_catalog.offline", return_value=False), \
                patch("agent.model_catalog.urllib.request.urlopen", return_value=response(body)) as request:
            self.catalog.refresh()
        return request

    def payloads(self, call, **settings):
        generator = ContentGenerator()
        generator.openrouter_key = "k"
        body = {"id": "r", "choices": [{"message": {"content": "hey"}, "finish_reason": "stop"}],
                "usage": {"cost": .25, "prompt_tokens": 5, "completion_tokens": 2}}
        with execution_mode("live"), patch("agent.llm_transport.budget_manager", self.ledger), \
                patch("agent.generator.urllib.request.urlopen", side_effect=lambda *a, **k: response(body)) as request:
            call(generator)
        return [json.loads(c.args[0].data) for c in request.call_args_list]


class TestPrices(CatalogCase):
    def test_a_price_comes_from_the_live_list(self):
        self.read_list()
        self.assertAlmostEqual(self.ledger.calculate_token_cost("lab/thinker", 1000, 1000), 0.024)

    def test_a_long_prompt_has_its_own_price(self):
        self.read_list()
        self.assertAlmostEqual(self.ledger.calculate_token_cost("lab/quick", 2000, 0), 0.01)

    def test_every_model_in_the_settings_is_known_before_the_first_live_list(self):
        for model in (config.primary_text_model, config.post_text_model, config.fallback_text_model, config.orchestrator_model,
                      config.vision_model, "anthropic/claude-opus-5.6", "anthropic/claude-sonnet-5.6"):
            self.assertTrue(self.catalog.get(model), model)

    def test_an_unknown_model_is_never_priced_as_a_cheap_one(self):
        self.assertGreaterEqual(self.ledger.calculate_token_cost("lab/nobody-knows", 1000, 1000),
                                self.ledger.calculate_token_cost(config.orchestrator_model, 1000, 1000))

    def test_the_list_is_read_once_a_day_and_kept_when_a_read_fails(self):
        self.read_list()
        self.read_list().assert_not_called()
        with patch("agent.model_catalog.offline", return_value=False), patch("agent.model_catalog._now",
                                                                           return_value=dt.datetime.now(UTC) + dt.timedelta(days=2)), \
                patch("agent.model_catalog.urllib.request.urlopen", side_effect=OSError("down")) as request:
            self.catalog.refresh()
            self.catalog.refresh()
        self.assertEqual(request.call_count, 1)  # a list that is down is not asked again at once
        self.assertTrue(self.catalog.get("lab/thinker"))

    def test_a_broken_list_changes_nothing(self):
        self.read_list({"data": []})
        self.assertTrue(self.catalog.get(config.orchestrator_model))


class TestThinking(CatalogCase):
    def setUp(self):
        super().setUp()
        self.read_list()

    def test_a_model_that_would_think_long_is_kept_short_and_gets_room(self):
        payload, = self.payloads(lambda g: g._call_llm("s", "u", model_override="lab/thinker"))
        self.assertEqual(payload["reasoning"], {"effort": config.text_effort})
        self.assertGreaterEqual(payload["max_tokens"], 4000)
        self.assertNotIn("temperature", payload)

    def test_a_model_with_a_moderate_default_is_left_alone(self):
        payload, = self.payloads(lambda g: g._call_llm("s", "u", model_override="lab/calm"))
        self.assertNotIn("reasoning", payload)

    def test_optional_thinking_stays_off_and_pictures_only_go_to_models_that_see(self):
        parts = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}}]
        payload, = self.payloads(lambda g: g._call_llm("s", parts, model_override="lab/quick", temperature=0.5))
        self.assertNotIn("reasoning", payload)
        self.assertEqual(payload["temperature"], 0.5)
        self.assertEqual(payload["messages"][-1]["content"], "look")

    def test_what_is_held_covers_what_the_call_may_use(self):
        held = []
        real = self.ledger.reserve
        self.ledger.reserve = lambda amount, **k: held.append(amount) or real(amount, **k)
        payload, = self.payloads(lambda g: g._call_llm("s", "u", model_override="lab/thinker"))
        self.assertGreaterEqual(held[0], payload["max_tokens"] * 0.00002)


class TestReuse(CatalogCase):
    def setUp(self):
        super().setUp()
        self.read_list()
        patcher = patch.object(config, "orchestrator_model", "lab/thinker")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_her_fixed_instructions_are_kept_for_an_hour_once_decisions_come_that_often(self):
        first, second = self.payloads(lambda g: [g.call_orchestrator_llm("FIXED", "now") for _ in range(2)])
        self.assertEqual(first["messages"][0]["content"], "FIXED")  # keeping costs extra, so not for a single decision
        self.assertEqual(second["messages"][0]["content"],
                         [{"type": "text", "text": "FIXED", "cache_control": {"type": "ephemeral", "ttl": "1h"}}])
        self.assertTrue(second["session_id"])

    def test_not_after_a_long_pause_or_for_a_model_that_cannot(self):
        def spaced(g):
            with patch("agent.llm_transport.time.monotonic", side_effect=[0.0, 7200.0]):
                g.call_orchestrator_llm("FIXED", "now")
                g.call_orchestrator_llm("FIXED", "now")
        self.assertTrue(all(p["messages"][0]["content"] == "FIXED" for p in self.payloads(spaced)))
        with patch.object(config, "orchestrator_model", "lab/calm"):
            sent = self.payloads(lambda g: [g.call_orchestrator_llm("FIXED", "now") for _ in range(2)])
        self.assertEqual(sent[1]["messages"][0]["content"], "FIXED")


class TestWhereItWent(CatalogCase):
    def test_the_ledger_knows_what_each_dollar_was_for(self):
        def describe(g):
            g._call_llm("s", "u")
        self.payloads(describe)
        self.assertEqual(self.ledger.get_summary()["month_by_purpose"], {"describe": .25})
        from agent import health
        with patch("agent.budget_manager.budget_manager", self.ledger):
            self.assertIn("describe $0.25", "\n".join(health._money(dt.datetime.now(UTC))))

    def test_a_charge_nobody_can_confirm_uses_up_its_own_day_and_the_month_but_not_every_later_day(self):
        held = self.ledger.reserve(4.0, action_type="llm_generation")
        self.ledger.mark_submitted(held)
        with patch.object(config, "daily_ai_budget", 5.0), patch.object(config, "monthly_ai_budget", 6.0):
            self.assertIsNone(self.ledger.reserve(1.5))
            data = json.loads(self.ledger.ledger_file.read_text(encoding="utf-8"))
            data["active_reservations"][held]["timestamp"] = (dt.datetime.now(UTC) - dt.timedelta(days=2)).isoformat()
            self.ledger.ledger_file.write_text(json.dumps(data), encoding="utf-8")
            self.assertTrue(self.ledger.can_spend(1.5)[0])
            self.assertTrue(self.ledger.reserve(1.5))
            self.assertIsNone(self.ledger.reserve(1.0))  # the month still counts it
        self.assertIn(held, self.ledger.get_active_reservations())  # and it can still be settled with a receipt


class TestPrivatePrompt(unittest.TestCase):
    def test_what_never_changes_comes_before_what_changes_every_minute(self):
        from agent.context_engine import build_environment_context
        from agent.generator import generator
        context = build_environment_context()
        prompt = generator._build_private_system_prompt(context)
        self.assertLess(prompt.index("You are texting your human creator"), prompt.index(context.date_display))
        self.assertLess(prompt.index("What you call him is up to you"), prompt.index("YOUR FEELINGS RIGHT NOW"))


if __name__ == "__main__":
    unittest.main()
