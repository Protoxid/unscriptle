"""Tests for P0/P1/P2 production hardening: privacy, Bluesky JWT reuse/refresh, OpenRouter retry & reconciliation,
operator prompt caching, classifier thinking control, vault snapshots, bounded ledger IDs, diagnostics latency,
and zero-spend preflight."""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
import io
import json
import os
import pathlib
import tempfile
import time
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

from agent import diagnostics, health
from agent.bsky_transport import BskyTransport
from agent.budget_manager import BudgetManager
from agent.config import AgentConfig, config
from agent.context_engine import build_environment_context
from agent.generator import ContentGenerator, generator
from agent.model_catalog import ModelCatalog
from agent.runtime import execution_mode
from agent.vault import PrivateVault, set_encryption_key_override


def _make_jwt(exp: float) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(json.dumps({"exp": int(exp)}).encode()).rstrip(b"=").decode()
    return f"{header}.{payload}.sig"


def _mock_response(value: dict, status: int = 200):
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = status
    resp.read.return_value = json.dumps(value).encode("utf-8")
    return resp


def _http_error(code: int, url: str = "https://openrouter.ai/api/v1/chat/completions", headers=None, body=b"{}"):
    return urllib.error.HTTPError(url=url, code=code, msg=f"HTTP {code}", hdrs=headers or {}, fp=io.BytesIO(body))


class TestProductionHardening(unittest.TestCase):
    def test_promises_a_photo_uses_private_data_collection_deny(self):
        captured = []

        def fake_urlopen(req, timeout=None):
            captured.append(json.loads(req.data))
            return _mock_response({
                "id": "gen-p",
                "choices": [{"message": {"content": '{"promises": false}'}, "finish_reason": "stop"}],
                "usage": {"cost": 0.0001, "prompt_tokens": 10, "completion_tokens": 5},
            })

        with tempfile.TemporaryDirectory() as td, execution_mode("live"), \
             patch("agent.llm_transport.budget_manager", BudgetManager(pathlib.Path(td) / "ledger.json")), \
             patch.object(generator, "openrouter_key", "k"), \
             patch("agent.generator.urllib.request.urlopen", side_effect=fake_urlopen):
            result = generator._promises_a_photo("i'll send one")

        self.assertFalse(result)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].get("provider"), {"data_collection": "deny"})

    def test_bsky_authenticate_reuses_valid_jwt_and_refreshes_expired_jwt(self):
        future_jwt = _make_jwt(time.time() + 3600)
        past_jwt = _make_jwt(time.time() - 60)
        renewed_jwt = _make_jwt(time.time() + 3600)

        client = BskyTransport(handle="alice.bsky.social", app_password="pw", dry_run=False)
        calls = []

        def fake_urlopen(req, timeout=15):
            calls.append(req.full_url)
            if req.full_url.endswith("com.atproto.server.createSession"):
                return _mock_response({"accessJwt": future_jwt, "refreshJwt": "ref-1", "did": "did:plc:alice"})
            if req.full_url.endswith("com.atproto.server.refreshSession"):
                if getattr(fake_urlopen, "fail_refresh", False):
                    raise urllib.error.URLError("expired")
                return _mock_response({"accessJwt": renewed_jwt, "refreshJwt": "ref-2", "did": "did:plc:alice"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with patch("agent.bsky_transport.urllib.request.urlopen", side_effect=fake_urlopen):
            self.assertTrue(client.authenticate())
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0].endswith("createSession"))

            # Reuses unexpired JWT with 0 HTTP calls
            self.assertTrue(client.authenticate())
            self.assertEqual(len(calls), 1)

            # Expired accessJwt with valid refreshJwt uses refreshSession
            client.jwt = past_jwt
            client._jwt_exp = time.time() - 60
            self.assertTrue(client.authenticate())
            self.assertEqual(len(calls), 2)
            self.assertTrue(calls[1].endswith("refreshSession"))
            self.assertEqual(client.jwt, renewed_jwt)
            self.assertEqual(client.refresh_jwt, "ref-2")

            # Failed refreshSession falls back to createSession
            client.jwt = past_jwt
            client._jwt_exp = time.time() - 60
            fake_urlopen.fail_refresh = True
            self.assertTrue(client.authenticate())
            self.assertEqual(len(calls), 4)
            self.assertTrue(calls[2].endswith("refreshSession"))
            self.assertTrue(calls[3].endswith("createSession"))

        with patch.dict(os.environ, {"BSKY_XRPC_BASE": "https://pds.example.com/xrpc", "BSKY_CHAT_BASE": "https://chat.example.com/xrpc"}):
            cfg = AgentConfig()
        self.assertEqual(cfg.bsky_xrpc_base, "https://pds.example.com/xrpc")
        self.assertEqual(cfg.bsky_chat_base, "https://chat.example.com/xrpc")

    def test_telegram_only_tick_skips_bluesky_auth_until_bluesky_order(self):
        from agent import delivery, tick
        from agent.notifier import OperatorNotifier

        with tempfile.TemporaryDirectory() as td, execution_mode("live"), contextlib.redirect_stdout(io.StringIO()), \
             patch.object(config, "bsky_handle", "alice.bsky.social"), \
             patch.object(config, "bsky_app_password", "secret"), \
             patch("agent.vault.vault") as vault, \
             patch("agent.delivery.recover_delivery", return_value=True) as recover, \
             patch("agent.model_catalog.catalog"), \
             patch("agent.own_page.open_about_ai", return_value=True) as open_ai, \
             patch.object(tick, "image_engine"), \
             patch.object(tick, "bsky_client") as client, \
             patch.object(tick, "notifier") as notifier:
            vault.vault_dir = pathlib.Path(td)
            vault.enc_file = pathlib.Path(td) / "vault.enc"
            vault._opened = True
            vault._load_failed = False
            notifier.process_operator_inbox.return_value = 0

            rc = tick.run_tick(dry_run=False, telegram_only=True)
            self.assertEqual(rc, 0)
            client.authenticate.assert_not_called()
            open_ai.assert_not_called()
            recover.assert_called_once_with(include_bluesky=False)
            self.assertIsNotNone(notifier.process_operator_inbox.call_args.kwargs.get("ensure_bluesky"))

        # When a BLUESKY_ACTIONS order arrives during telegram_only=True, ensure_bluesky runs lazily and fails closed
        with tempfile.TemporaryDirectory() as td, execution_mode("live"), contextlib.redirect_stdout(io.StringIO()):
            n = OperatorNotifier()
            order_dir = pathlib.Path(td)
            from agent.operator_channel import OperatorChannel
            channel = OperatorChannel(order_dir / "operator_channel.json", persist=lambda: None)
            ensure_calls = []

            def fail_bsky():
                ensure_calls.append(1)
                return False

            with patch("agent.operator_channel.OperatorChannel", return_value=channel), \
                 patch("agent.continuity.learn_interaction"), \
                 patch.object(n, "get_operator_messages", return_value=[{"update_id": 10, "message_id": 10, "text": "/post hello"}]), \
                 patch.object(n, "_feel_about_message"), \
                 patch.object(n, "send_telegram_bubbles", return_value=True), \
                 patch.object(n, "operational_alert"), \
                 patch.object(n, "_forget_queued"), \
                 patch.object(n, "execute_operator_directive") as exec_dir, \
                 patch.object(generator, "parse_operator_directive", return_value={"is_order": True, "action_type": "PUBLISH_TEXT_POST", "topic_hint": "hello"}), \
                 patch.object(generator, "generate_operator_reply", return_value=("posting", "mock")):
                n.process_operator_inbox(build_environment_context(), dry_run=False, actions_available=True, ensure_bluesky=fail_bsky)
            self.assertEqual(len(ensure_calls), 1)
            exec_dir.assert_not_called()

        # recover_delivery(include_bluesky=False) skips Bluesky outbox entries but holds on uncertain Telegram ones
        rows = {
            "b": {"status": "uncertain", "endpoint": "com.atproto.repo.createRecord", "payload": {}},
            "t": {"status": "uncertain", "endpoint": "telegram.sendMessage", "payload": {}},
        }
        with patch.object(delivery, "read_json", return_value=rows), \
             patch.object(config, "bsky_handle", "alice.bsky.social"), \
             patch.object(config, "bsky_app_password", "secret"), \
             patch.object(delivery.Outbox, "send") as send:
            self.assertFalse(delivery.recover_delivery(include_bluesky=False))
        send.assert_not_called()

    def test_openrouter_retries_429_and_releases_pre_send_network_errors(self):
        with tempfile.TemporaryDirectory() as td, execution_mode("live"):
            ledger = BudgetManager(pathlib.Path(td) / "ledger.json")
            diag_dir = pathlib.Path(td) / ".vault"
            diag_dir.mkdir()
            gen = ContentGenerator()
            gen.openrouter_key = "k"

            with patch("agent.llm_transport.budget_manager", ledger), \
                 patch("agent.vault.vault.vault_dir", diag_dir), \
                 patch("agent.llm_transport.time.sleep") as sleep_mock:
                # 1. 429 then 200 succeeds after retry
                ok_resp = _mock_response({
                    "id": "gen-ok",
                    "choices": [{"message": {"content": "recovered"}, "finish_reason": "stop"}],
                    "usage": {"cost": 0.001, "prompt_tokens": 10, "completion_tokens": 4},
                })
                with patch("agent.generator.urllib.request.urlopen", side_effect=[_http_error(429, headers={"Retry-After": "1"}), ok_resp]):
                    text, _ = gen._call_llm("sys", "user", model_override="deepseek/deepseek-v4.1-flash")
                self.assertEqual(text, "recovered")
                sleep_mock.assert_called()
                self.assertEqual(ledger.get_active_reservations(), {})

                # 2. All 429s release reservation
                with patch("agent.generator.urllib.request.urlopen", side_effect=[_http_error(429), _http_error(429), _http_error(429)]):
                    text, _ = gen._call_llm("sys", "user", model_override="deepseek/deepseek-v4.1-flash")
                self.assertIsNone(text)
                self.assertEqual(gen.last_attempt_status, "rejected")
                self.assertEqual(ledger.get_active_reservations(), {})

                # 3. Pre-send ConnectionRefusedError releases reservation (status=not_sent)
                refused = urllib.error.URLError(ConnectionRefusedError("refused"))
                with patch("agent.generator.urllib.request.urlopen", side_effect=[refused, refused, refused]):
                    text, _ = gen._call_llm("sys", "user", model_override="deepseek/deepseek-v4.1-flash")
                self.assertIsNone(text)
                self.assertEqual(gen.last_attempt_status, "not_sent")
                self.assertEqual(ledger.get_active_reservations(), {})

                # 4. HTTP 502 stays uncertain (fail closed: reservation retained) and counts llm_5xx
                with patch("agent.generator.urllib.request.urlopen", side_effect=[_http_error(502)]):
                    text, _ = gen._call_llm("sys", "user", model_override="deepseek/deepseek-v4.1-flash")
                self.assertIsNone(text)
                self.assertEqual(gen.last_attempt_status, "uncertain")
                self.assertEqual(len(ledger.get_active_reservations()), 1)
                self.assertEqual(diagnostics.totals(1).get("llm_5xx"), 1)
                self.assertGreaterEqual(diagnostics.totals(1).get("llm_429", 0), 4)

    def test_openrouter_reconcile_pending_reservations(self):
        with tempfile.TemporaryDirectory() as td, execution_mode("live"):
            ledger = BudgetManager(pathlib.Path(td) / "ledger.json")
            gen = ContentGenerator()
            gen.openrouter_key = "k"

            res_ok = ledger.reserve(0.10, action_type="llm_generation", provider="openrouter", model="anthropic/claude-haiku-5.5")
            res_err = ledger.reserve(0.10, action_type="llm_generation", provider="openrouter", model="anthropic/claude-haiku-5.5")
            res_missing = ledger.reserve(0.10, action_type="llm_generation", provider="openrouter", model="anthropic/claude-haiku-5.5")
            ledger.mark_submitted(res_ok, "gen-123")
            ledger.mark_submitted(res_err, "gen-404")
            ledger.mark_submitted(res_missing, "")

            # Offline / dry_run make no network calls
            with patch("agent.generator.urllib.request.urlopen") as req_dry:
                counts_dry = gen.reconcile_pending_openrouter_reservations(ledger, dry_run=True)
            req_dry.assert_not_called()
            self.assertEqual(sum(counts_dry.values()), 0)

            def fake_urlopen(req, timeout=15):
                if "id=gen-123" in req.full_url:
                    return _mock_response({
                        "data": {
                            "id": "gen-123",
                            "total_cost": 0.0123,
                            "native_tokens_prompt": 400,
                            "native_tokens_completion": 80,
                        }
                    })
                if "id=gen-404" in req.full_url:
                    raise _http_error(404, url=req.full_url)
                raise AssertionError(f"Unexpected URL: {req.full_url}")

            with patch("agent.generator.urllib.request.urlopen", side_effect=fake_urlopen):
                counts = gen.reconcile_pending_openrouter_reservations(ledger, dry_run=False)

            self.assertEqual(counts["reconciled"], 1)
            self.assertEqual(counts["unknown"], 1)
            self.assertEqual(counts["missing_request_id"], 1)
            active = ledger.get_active_reservations()
            self.assertNotIn(res_ok, active)
            self.assertIn(res_err, active)
            self.assertIn(res_missing, active)
            self.assertAlmostEqual(ledger.get_summary()["daily_spend_usd"], 0.0123, places=4)

    def test_operator_prompt_caching_splits_static_and_volatile_blocks_and_tracks_cached_tokens(self):
        with tempfile.TemporaryDirectory() as td, execution_mode("live"):
            ledger = BudgetManager(pathlib.Path(td) / "ledger.json")
            gen = ContentGenerator()
            gen.openrouter_key = "k"
            sent = []

            def fake_urlopen(req, timeout=None):
                sent.append(json.loads(req.data))
                return _mock_response({
                    "id": f"gen-{len(sent)}",
                    "choices": [{"message": {"content": "hey"}, "finish_reason": "stop"}],
                    "usage": {
                        "cost": 0.001,
                        "prompt_tokens": 200,
                        "completion_tokens": 10,
                        "prompt_tokens_details": {"cached_tokens": 150},
                    },
                })

            payload = json.dumps({"message": "hi", "recent_private_conversation": [], "now": "NOW"})
            with patch("agent.llm_transport.budget_manager", ledger), \
                 patch.object(config, "operator_text_model", "anthropic/claude-haiku-5.5"), \
                 patch("agent.generator.urllib.request.urlopen", side_effect=fake_urlopen):
                gen._call_operator_llm("STATIC_SYS", payload, chat=True)
                gen._call_operator_llm("STATIC_SYS", payload, chat=True)

            # First call: plain string system prompt
            self.assertIsInstance(sent[0]["messages"][0]["content"], str)
            self.assertTrue(sent[0]["messages"][0]["content"].startswith("STATIC_SYS"))
            # Second call: 2-element list with cached static block + uncached volatile block
            second_sys = sent[1]["messages"][0]["content"]
            self.assertIsInstance(second_sys, list)
            self.assertEqual(len(second_sys), 2)
            self.assertEqual(second_sys[0], {
                "type": "text",
                "text": "STATIC_SYS",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            })
            self.assertEqual(second_sys[1]["type"], "text")
            self.assertIn("NOW", second_sys[1]["text"])
            self.assertEqual(sent[1]["session_id"], "operator")

            # Cached tokens tracked in budget_manager and shown in /health
            summary = ledger.get_summary()
            self.assertEqual(summary["daily_cached_tokens"], 300)
            self.assertEqual(summary["monthly_cached_tokens"], 300)
            with patch("agent.budget_manager.budget_manager", ledger):
                money_text = "\n".join(health._money(None))
            self.assertIn("cached tokens this month: 300", money_text)

    def test_classifier_disables_thinking_when_none_supported_and_uses_classifier_model_override(self):
        from agent.llm_transport import _room
        cat = ModelCatalog()
        self.assertEqual(cat.thinking("anthropic/claude-haiku-5.5", "none"), "none")
        self.assertEqual(_room(300, "none"), 1600)

        captured = []

        def fake_urlopen(req, timeout=None):
            captured.append(json.loads(req.data))
            return _mock_response({
                "id": "gen-c",
                "choices": [{"message": {"content": '{"promises": false}'}, "finish_reason": "stop"}],
                "usage": {"cost": 0.0001, "prompt_tokens": 10, "completion_tokens": 5},
            })

        with tempfile.TemporaryDirectory() as td, execution_mode("live"), \
             patch("agent.llm_transport.budget_manager", BudgetManager(pathlib.Path(td) / "ledger.json")), \
             patch.object(config, "classifier_model", "deepseek/deepseek-v4.1-flash"), \
             patch.object(generator, "openrouter_key", "k"), \
             patch("agent.generator.urllib.request.urlopen", side_effect=fake_urlopen):
            generator._promises_a_photo("maybe later")
            with patch("agent.operator_channel.OperatorChannel.history", return_value=[]):
                generator._read_order("hey how are you")

        self.assertEqual(len(captured), 2)
        for req_body in captured:
            self.assertEqual(req_body["model"], "deepseek/deepseek-v4.1-flash")
            self.assertEqual(req_body["reasoning"], {"effort": "none"})
            self.assertIn("temperature", req_body)

    def test_vault_zlib_level_3_daily_snapshots_and_bounded_reconciled_ids(self):
        from agent import vault as vault_module
        from agent.budget_manager import MAX_RECONCILED_IDS
        from agent.vault import ZLIB_LEVEL

        self.assertEqual(ZLIB_LEVEL, 3)
        self.assertEqual(MAX_RECONCILED_IDS, 500)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ledger = BudgetManager(root / "ledger.json")
            for i in range(520):
                ledger.reconcile(f"r{i}", 0.0001)
            data = json.loads((root / "ledger.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data["reconciled_ids"]), MAX_RECONCILED_IDS)
            self.assertEqual(data["reconciled_ids"][0], "r20")
            self.assertEqual(data["reconciled_ids"][-1], "r519")

            set_encryption_key_override("snap-test-key")
            try:
                v = PrivateVault(vault_dir=root / ".vault", enc_file=root / "vault.enc", data_dir=root)
                (root / ".vault" / "note.txt").write_text("hello", encoding="utf-8")
                v.save_vault()
                enc_bytes = (root / "vault.enc").read_bytes()

                for day in ("2026-12-20", "2026-12-21", "2026-12-22", "2026-12-23"):
                    snap = v.snapshot_daily(day, keep_days=3)
                    self.assertIsNotNone(snap)
                snaps = sorted(p.name for p in (root / "snapshots").glob("vault-*.enc"))
                self.assertEqual(snaps, ["vault-2026-12-21.enc", "vault-2026-12-22.enc", "vault-2026-12-23.enc"])
                self.assertEqual((root / "snapshots" / "vault-2026-12-23.enc").read_bytes(), enc_bytes)
                self.assertFalse(any("snapshots" in k for k in v._collect_state()))
            finally:
                set_encryption_key_override(None)

        # run_tick skips redundant load_vault when vault._opened is True and not _load_failed
        from agent import tick
        with tempfile.TemporaryDirectory() as td, execution_mode("live"), contextlib.redirect_stdout(io.StringIO()), \
             patch("agent.vault.vault") as vault_mock, \
             patch("agent.delivery.recover_delivery", return_value=True), \
             patch("agent.model_catalog.catalog"), \
             patch.object(tick, "image_engine"), \
             patch.object(tick, "bsky_client"), \
             patch.object(tick, "notifier") as notifier:
            vault_mock.vault_dir = pathlib.Path(td)
            vault_mock.enc_file = pathlib.Path(td) / "vault.enc"
            vault_mock.enc_file.write_bytes(b"exists")
            vault_mock._opened = True
            vault_mock._load_failed = False
            notifier.process_operator_inbox.return_value = 0
            tick.run_tick(dry_run=False, telegram_only=True)
            vault_mock.load_vault.assert_not_called()

    def test_diagnostics_latency_and_llm_errors_shown_in_health(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            with patch("agent.vault.vault.vault_dir", d), \
                 patch("agent.mind_state.mind_store") as mind_mock, \
                 patch("agent.operator_channel.OperatorChannel") as ch_mock, \
                 patch("agent.budget_manager.budget_manager") as bud_mock:
                mind_mock.return_value.path = d / "mind.json"
                ch_mock.return_value.load.return_value = {"turns": {}, "alerts": {}}
                bud_mock.get_summary.return_value = {
                    "daily_spend_usd": 0.1, "daily_budget_usd": 2.0,
                    "monthly_spend_usd": 1.0, "monthly_budget_usd": 40.0,
                    "active_reservations_usd": 0.0, "daily_cached_tokens": 0, "monthly_cached_tokens": 0,
                }
                bud_mock.get_active_reservations.return_value = {}

                diagnostics.count("llm_429", 2)
                diagnostics.count("llm_5xx", 1)
                diagnostics.record_latency("telegram_reply", 1200)
                diagnostics.record_latency("telegram_reply", 2400)
                diagnostics.record_latency("llm", 800)

                report = health.report()
                self.assertIn("llm issues (7d): 3", report)
                self.assertIn("429 2", report)
                self.assertIn("5xx 1", report)
                self.assertIn("reply latency: median", report)
                self.assertIn("llm latency: median", report)

    def test_preflight_checks_models_and_never_spends_or_publishes(self):
        from agent import runner_cli

        models_body = {
            "data": [
                {"id": "anthropic/claude-haiku-5.5"},
                {"id": "anthropic/claude-sonnet-5.5"},
                {"id": "anthropic/claude-sonnet-5.6"},
                {"id": "anthropic/claude-opus-5.6"},
                {"id": "deepseek/deepseek-v4.1-flash"},
                {"id": "moonshotai/kimi-k3.1-pro"},
                {"id": "x-ai/grok-4.20"},
            ]
        }

        def fake_urlopen(req, timeout=15):
            if req.full_url.endswith("/key"):
                return _mock_response({"data": {"label": "ok"}})
            if req.full_url.endswith("/models"):
                return _mock_response(models_body)
            if req.full_url.endswith("/getMe"):
                return _mock_response({"ok": True, "result": {"id": 1, "is_bot": True, "username": "secretbot"}})
            raise AssertionError(f"Unexpected preflight URL: {req.full_url}")

        with patch.object(config, "openrouter_api_key", "sk-secret"), \
             patch.object(config, "telegram_bot_token", "tg-secret"), \
             patch.object(config, "bsky_handle", ""), \
             patch.object(config, "bsky_app_password", ""), \
             patch.object(config, "operator_text_model", ""), \
             patch.object(config, "reply_text_model", ""), \
             patch.object(config, "people_model", ""), \
             patch.object(config, "feelings_model", ""), \
             patch.object(config, "classifier_model", ""), \
             patch("agent.config.AgentConfig.is_operational", return_value=(True, "ok")), \
             patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             contextlib.redirect_stdout(io.StringIO()) as out:
            code = runner_cli.run_preflight()

        self.assertEqual(code, 0, out.getvalue())
        self.assertNotIn("sk-secret", out.getvalue())
        self.assertNotIn("tg-secret", out.getvalue())
        self.assertNotIn("secretbot", out.getvalue())

        # Missing/unknown model returns non-zero
        with patch.object(config, "openrouter_api_key", "sk-secret"), \
             patch.object(config, "telegram_bot_token", ""), \
             patch.object(config, "bsky_handle", ""), \
             patch.object(config, "bsky_app_password", ""), \
             patch.object(config, "operator_text_model", "vendor/does-not-exist"), \
             patch("agent.config.AgentConfig.is_operational", return_value=(True, "ok")), \
             patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             contextlib.redirect_stdout(io.StringIO()) as out2:
            code2 = runner_cli.run_preflight()

        self.assertEqual(code2, 1)
        self.assertIn("vendor/does-not-exist", out2.getvalue())

    def test_role_matched_default_models_and_studio_settings(self):
        from agent.model_catalog import catalog
        env_clear = {
            "ORCHESTRATOR_MODEL": "",
            "FEELINGS_MODEL": "",
            "OPERATOR_TEXT_MODEL": "",
            "POST_TEXT_MODEL": "",
            "PEOPLE_MODEL": "",
            "PRIMARY_TEXT_MODEL": "",
            "CLASSIFIER_MODEL": "",
            "VISION_MODEL": "",
            "FALLBACK_TEXT_MODEL": "",
        }
        with patch.dict(os.environ, env_clear):
            cfg = AgentConfig()
        expected = {
            "orchestrator_model": "anthropic/claude-opus-5.6",
            "feelings_model": "moonshotai/kimi-k3.1-pro",
            "operator_text_model": "moonshotai/kimi-k3.1-pro",
            "post_text_model": "anthropic/claude-sonnet-5.6",
            "people_model": "x-ai/grok-4.20",
            "primary_text_model": "anthropic/claude-haiku-5.5",
            "classifier_model": "anthropic/claude-haiku-5.5",
            "vision_model": "anthropic/claude-haiku-5.5",
            "fallback_text_model": "deepseek/deepseek-v4.1-flash",
        }
        for attr, model_id in expected.items():
            self.assertEqual(getattr(cfg, attr), model_id, attr)
            self.assertTrue(catalog.get(model_id), f"{model_id} missing from model_catalog")

        settings_path = pathlib.Path(__file__).resolve().parents[1] / "studio" / "settings.json"
        names = {row["name"] for row in json.loads(settings_path.read_text(encoding="utf-8"))}
        for name in (
            "FEELINGS_MODEL", "PEOPLE_MODEL", "CLASSIFIER_MODEL", "VISION_MODEL",
            "FALLBACK_TEXT_MODEL", "CHAT_EFFORT", "VOICE_STT", "SEMANTIC_MEMORY",
            "COMFYUI_URL", "COMFYUI_WORKFLOW", "COMFYUI_PRIMARY",
        ):
            self.assertIn(name, names)

        app_js = (pathlib.Path(__file__).resolve().parents[1] / "studio" / "page" / "app.js").read_text(encoding="utf-8")
        self.assertIn("--preflight", app_js)

    def test_chat_effort_disables_second_reasoning_pass_on_telegram_replies_and_trims_essay_context(self):
        from agent.operator_channel import OperatorChannel
        from agent.private_writing import PrivateWriting

        with patch.dict(os.environ, {"CHAT_EFFORT": ""}):
            cfg = AgentConfig()
        self.assertEqual(cfg.chat_effort, "none")

        # _call_operator_llm sends reasoning.effort="none" and keeps temperature on kimi-k3.1-pro when requested
        sent = []

        def fake_urlopen(req, timeout=None):
            sent.append(json.loads(req.data))
            return _mock_response({
                "id": f"gen-{len(sent)}",
                "choices": [{"message": {"content": "yeah, totally"}, "finish_reason": "stop"}],
                "usage": {"cost": 0.001, "prompt_tokens": 20, "completion_tokens": 5},
            })

        gen = ContentGenerator()
        gen.openrouter_key = "k"
        with tempfile.TemporaryDirectory() as td, execution_mode("live"), \
             patch("agent.llm_transport.budget_manager", BudgetManager(pathlib.Path(td) / "ledger.json")), \
             patch.object(config, "operator_text_model", "moonshotai/kimi-k3.1-pro"), \
             patch("agent.generator.urllib.request.urlopen", side_effect=fake_urlopen):
            gen._call_operator_llm("sys", "user", temperature=0.9, reasoning_effort="none")
            gen._call_operator_llm("sys", "user", temperature=0.4)

        self.assertEqual(sent[0]["reasoning"], {"effort": "none"})
        self.assertEqual(sent[0]["temperature"], 0.9)
        self.assertEqual(sent[1]["reasoning"], {"effort": "low"})

        # generate_operator_reply & draft_outreach pass reasoning_effort=config.chat_effort
        ctx = build_environment_context()
        with tempfile.TemporaryDirectory() as td:
            ch = OperatorChannel(pathlib.Path(td) / "op.json", persist=lambda: None)
            with patch("agent.operator_channel.OperatorChannel", return_value=ch), \
                 patch("agent.memory_index.recall_private", return_value=[]), \
                 patch("agent.private_writing._memories_for", return_value=[]), \
                 patch.object(gen, "_build_private_system_prompt", return_value="SYS"), \
                 patch.object(config, "chat_effort", "none"), \
                 patch.object(gen, "_call_operator_llm", return_value=("hey there", "m")) as call_mock:
                gen.generate_operator_reply("hi", ctx, directive={"is_order": False})
                self.assertEqual(call_mock.call_args.kwargs.get("reasoning_effort"), "none")
                call_mock.reset_mock()
                gen.draft_outreach(ctx, {"location": "home", "activity": "tea"}, "", {"can_send_him_photo": False}, want="say hi")
                self.assertEqual(call_mock.call_args.kwargs.get("reasoning_effort"), "none")

        # _private_life_block includes at most 2 recent operator_chapters
        chapters = [{"period": f"2026-10-{i:02d}", "summary": f"chap {i}"} for i in range(1, 11)]
        fake_store = MagicMock()
        fake_store.load.return_value = {"right_now": {}, "recent_stream": [], "hopes": [], "places": [], "operator_chapters": chapters}
        fake_store.private_plans.return_value = []
        fake_store.people.return_value = []
        with patch("agent.mind_state.mind_store", return_value=fake_store), \
             patch("agent.her_people.named", return_value=[]):
            block = PrivateWriting._private_life_block()
        self.assertIn("chap 10", block)
        self.assertIn("chap 9", block)
        self.assertNotIn("chap 8", block)

        # appraise_operator_message trims i_think to <=280 and i_feel_like to <=160
        with tempfile.TemporaryDirectory() as td:
            ch = OperatorChannel(pathlib.Path(td) / "op2.json", persist=lambda: None)
            long_resp = json.dumps({
                "feelings": {"calm": 0.4},
                "because": "short chat",
                "i_think": "t" * 500,
                "i_feel_like": "f" * 300,
            })
            with patch("agent.operator_channel.OperatorChannel", return_value=ch), \
                 patch.object(gen, "_build_private_system_prompt", return_value="SYS"), \
                 patch.object(gen, "_call_operator_llm", return_value=(long_resp, "m")):
                gen.appraise_operator_message("hey", ctx)
            self.assertLessEqual(len(gen.last_own_answer["i_think"]), 280)
            self.assertLessEqual(len(gen.last_own_answer["i_feel_like"]), 160)

    def test_comfyui_primary_setting_and_routing(self):
        from agent.image_engine import ImageEngine

        with patch.dict(os.environ, {"COMFYUI_PRIMARY": ""}):
            self.assertFalse(AgentConfig().comfyui_primary)
        with patch.dict(os.environ, {"COMFYUI_PRIMARY": "true"}):
            self.assertTrue(AgentConfig().comfyui_primary)

        engine = ImageEngine(api_key="kie-key")
        with execution_mode("live"), \
             patch.object(config, "comfyui_primary", True), \
             patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
             patch.object(config, "comfyui_workflow", "wf.json"), \
             patch("agent.comfy_engine.generate_via_comfyui", return_value=(b"comfy-img", "p", "cid-1", "comfyui")) as comfy_mock, \
             patch.object(engine, "_submit_and_poll_task") as kie_mock:
            img, _, err = engine.generate_image("coffee cup, no people", is_selfie=False, dry_run=False, record_history=False)
        self.assertEqual(img, b"comfy-img")
        self.assertIsNone(err)
        comfy_mock.assert_called_once()
        kie_mock.assert_not_called()

        # Falls back to Kie.ai when primary ComfyUI returns None (and does not call ComfyUI twice on GPT refusal)
        with execution_mode("live"), \
             patch.object(config, "comfyui_primary", True), \
             patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
             patch.object(config, "comfyui_workflow", "wf.json"), \
             patch.object(config, "kie_fallback_pov_model", "seedream/5-5-text-to-image"), \
             patch("agent.comfy_engine.generate_via_comfyui", return_value=(None, "p", "", "down")) as comfy_mock2, \
             patch.object(engine, "_submit_and_poll_task") as kie_mock2:
            def fake_submit(payload, model, prompt):
                if "gpt-image" in model:
                    engine.last_outcome = "rejected"
                    engine.last_fail_code = "451"
                    engine.last_fail_msg = "safety"
                    return None, prompt, "blocked"
                engine.last_outcome = "completed"
                return b"seedream-img", prompt, None
            kie_mock2.side_effect = fake_submit
            with patch("agent.diagnostics.count"):
                img2, _, _ = engine.generate_image("coffee cup, no people", is_selfie=False, dry_run=False, record_history=False)
        self.assertEqual(img2, b"seedream-img")
        comfy_mock2.assert_called_once()

    def test_image_telemetry_and_private_same_day_selfie_continuity(self):
        from agent import health
        from agent.image_engine import ImageEngine
        from agent.social_actions import _generate_reviewed_photo

        with tempfile.TemporaryDirectory() as td:
            vdir = pathlib.Path(td)
            with patch("agent.vault.vault.vault_dir", vdir), \
                 patch("agent.diagnostics._today", return_value=dt.date(2026, 12, 23)), \
                 patch("agent.mind_state.mind_store") as ms_mock, \
                 patch("agent.operator_channel.OperatorChannel") as ch_mock, \
                 patch("agent.budget_manager.budget_manager") as bm_mock:
                ms_mock.return_value.path = vdir / "mind.json"
                ch_mock.return_value.load.return_value = {"turns": {}, "alerts": {}}
                bm_mock.get_summary.return_value = {
                    "daily_spend_usd": 0.0, "daily_budget_usd": 5.0,
                    "monthly_spend_usd": 0.0, "monthly_budget_usd": 60.0,
                    "active_reservations_usd": 0.0,
                }
                bm_mock.get_active_reservations.return_value = {}

                # Zero image issues omitted
                self.assertNotIn("image issues", health.report(dt.datetime(2026, 12, 23, 12, tzinfo=dt.timezone.utc)))

                diagnostics.count("image_refusal", 2)
                diagnostics.count("image_fallback", 1)
                diagnostics.count("image_review_rejected", 3)
                rep = health.report(dt.datetime(2026, 12, 23, 12, tzinfo=dt.timezone.utc))
                self.assertIn("image issues (7d): 6", rep)
                self.assertIn("refusal 2", rep)
                self.assertIn("fallback 1", rep)
                self.assertIn("review rejected 3", rep)

            # ImageEngine increments image_refusal and image_fallback on GPT Image refusal
            engine = ImageEngine(api_key="kie-key")
            with execution_mode("live"), \
                 patch("agent.vault.vault.vault_dir", vdir), \
                 patch("agent.diagnostics._today", return_value=dt.date(2026, 12, 23)), \
                 patch.object(config, "comfyui_url", ""), \
                 patch.object(config, "kie_fallback_pov_model", "seedream/5-5-text-to-image"), \
                 patch.object(engine, "_submit_and_poll_task") as submit_mock:
                def fake_submit(payload, model, prompt):
                    if "gpt-image" in model:
                        engine.last_outcome = "rejected"
                        engine.last_fail_code = "451"
                        engine.last_fail_msg = "safety filter"
                        return None, prompt, "blocked"
                    engine.last_outcome = "completed"
                    return b"img", prompt, None
                submit_mock.side_effect = fake_submit
                img, _, _ = engine.generate_image("coffee mug on desk, no people", is_selfie=False, dry_run=False, record_history=False)
                self.assertEqual(img, b"img")
                totals = diagnostics.totals(1)
                self.assertEqual(totals.get("image_refusal"), 3)
                self.assertEqual(totals.get("image_fallback"), 2)

            # _generate_reviewed_photo increments image_review_rejected in live mode
            gen_mock = MagicMock()
            gen_mock.determine_image_scene.return_value = "coffee mug"
            gen_mock.last_scene = {"is_selfie": False, "aspect": "3:4"}
            gen_mock.review_image.return_value = (False, "")
            eng_mock = MagicMock()
            eng_mock.generate_image.return_value = (b"img", "prompt", None)
            bm = BudgetManager(vdir / "ledger.json")
            with execution_mode("live"), \
                 patch("agent.vault.vault.vault_dir", vdir), \
                 patch("agent.diagnostics._today", return_value=dt.date(2026, 12, 23)):
                _, _, status = _generate_reviewed_photo(
                    "coffee", build_environment_context(), "", 0, 1, False,
                    gen=gen_mock, engine=eng_mock, budget=bm,
                )
                self.assertEqual(status, "image_review_rejected")
                self.assertEqual(diagnostics.totals(1).get("image_review_rejected"), 4)

        # photo_writing private_only includes earlier_today_selfie from same-day operator history
        gen = ContentGenerator()
        ctx = build_environment_context()
        ctx.date_display = "2026-12-23"
        fake_history = [
            {"created_at": "2026-12-22T10:00:00+00:00", "result": {"photo_shows": "yesterday hoodie"}},
            {"created_at": "2026-12-23T08:00:00+00:00", "result": {"photo_shows": "wearing green cardigan in kitchen"}},
        ]
        with patch("agent.operator_channel.OperatorChannel") as ch_cls, \
             patch("agent.image_engine._load_visual_history", return_value=[]), \
             patch("agent.mind_state.mind_store") as ms_mock, \
             patch("agent.life.journal") as j_mock, \
             patch("agent.continuity.ContinuityStore") as c_mock, \
             patch.object(gen, "_call_operator_llm", return_value=("{}", "m")) as priv_call:
            ch_cls.return_value.history.return_value = fake_history
            ms_mock.return_value.load.return_value = {"right_now": {}}
            j_mock.return_value.snapshot.return_value = {}
            j_mock.return_value.format_details.return_value = []
            j_mock.return_value.private_details.return_value = {}
            j_mock.return_value.public_details.return_value = {}
            c_mock.return_value.context.return_value = ""
            gen.determine_image_scene("another selfie", ctx, image_kind="selfie", private_only=True)
        sent_priv = json.loads(priv_call.call_args.args[1])
        self.assertEqual(sent_priv.get("earlier_today_selfie"), "wearing green cardigan in kitchen")


if __name__ == "__main__":
    unittest.main()
