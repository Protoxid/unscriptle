"""Tests for the backwards-compatible AppContext runtime container and optional injection."""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent import daemon, runner_cli, wakeup
from agent.config import config
from agent.runtime import execution_mode


def _make_context(**overrides):
    from agent.app_context import AppContext

    base = AppContext(
        config=Mock(),
        memory_store=Mock(),
        vault=Mock(_load_failed=False),
        budget_manager=Mock(),
        generator=Mock(),
        fanvue_client=Mock(),
        image_engine=Mock(),
    )
    return base.with_overrides(**overrides) if overrides else base


class TestAppContextContainer(unittest.TestCase):
    def test_is_frozen_dataclass_with_expected_fields(self):
        from agent.app_context import AppContext

        self.assertTrue(dataclasses.is_dataclass(AppContext))
        names = tuple(f.name for f in dataclasses.fields(AppContext))
        self.assertEqual(
            names,
            (
                "config",
                "memory_store",
                "vault",
                "budget_manager",
                "generator",
                "fanvue_client",
                "image_engine",
            ),
        )
        ctx = _make_context()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ctx.config = Mock()  # type: ignore[misc]

    def test_default_returns_live_singletons_without_circular_imports(self):
        from agent.app_context import AppContext
        from agent.budget_manager import budget_manager
        from agent.config import config as live_config
        from agent.fanvue_client import fanvue_client
        from agent.generator import generator
        from agent.image_engine import image_engine
        from agent.memory_store import memory_store
        from agent.vault import vault

        ctx = AppContext.default()
        self.assertIs(ctx.config, live_config)
        self.assertIs(ctx.memory_store, memory_store)
        self.assertIs(ctx.vault, vault)
        self.assertIs(ctx.budget_manager, budget_manager)
        self.assertIs(ctx.generator, generator)
        self.assertIs(ctx.fanvue_client, fanvue_client)
        self.assertIs(ctx.image_engine, image_engine)

        # Fresh process importing agent.app_context first must succeed cleanly.
        repo = pathlib.Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from agent.app_context import AppContext; c = AppContext.default(); assert c.config is not None",
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_with_overrides_and_replace_keep_original_intact(self):
        original = _make_context()
        alt_config = Mock()
        alt_vault = Mock()

        updated = original.with_overrides(config=alt_config)
        self.assertIs(updated.config, alt_config)
        self.assertIs(updated.vault, original.vault)
        self.assertIsNot(original.config, alt_config)

        replaced = dataclasses.replace(original, vault=alt_vault)
        self.assertIs(replaced.vault, alt_vault)
        self.assertIs(replaced.config, original.config)


class TestAppContextWakeupInjection(unittest.TestCase):
    def _env_context(self):
        return SimpleNamespace(
            circadian_phase="afternoon",
            local_time_display="14:00",
            date_display="2027-01-02",
            posts_today=0,
            replies_today=0,
        )

    def test_build_mind_limits_uses_injected_context(self):
        fake_config = SimpleNamespace(
            allow_images=True,
            uses_bluesky=True,
            uses_fanvue=False,
            allow_posts=True,
            post_cap=5,
            reply_cap=10,
        )
        fake_budget = Mock()
        fake_budget.can_generate_image.return_value = (False, "cap")
        fake_memory = Mock()
        fake_memory.get_activity_counts_today.return_value = (0, 0, 0, 0)
        fake_memory.get_hours_since_last_post.return_value = 2.0
        ctx = _make_context(config=fake_config, budget_manager=fake_budget, memory_store=fake_memory)

        with patch("agent.reading.gather_reading", return_value=[]):
            limits = wakeup._build_mind_limits(self._env_context(), [], True, app_context=ctx)

        self.assertFalse(limits["can_photo"])
        self.assertTrue(limits["can_post"])
        fake_budget.can_generate_image.assert_called_once()
        fake_memory.get_activity_counts_today.assert_called_once()

    def test_run_mind_tick_stay_away_saves_injected_vault(self):
        fake_vault = Mock(_load_failed=False)
        ctx = _make_context(vault=fake_vault)
        store = Mock()
        store.load.return_value = {"recent_stream": [], "right_now": {}}

        with patch("agent.mind_state.mind_store", return_value=store), \
             patch("agent.wakeup._mind_background"), \
             patch("agent.wakeup._waiting_for_her", return_value=([], [])), \
             patch("agent.wakeup.gather_candidates", return_value=([], {})), \
             patch("agent.mind.direct_uris", return_value=set()), \
             patch("agent.mind.should_stay_away", return_value=True), \
             patch("agent.delivery.checkpoint") as checkpoint, \
             patch("agent.vault.vault") as module_vault, \
             contextlib.redirect_stdout(io.StringIO()):
            result = wakeup._run_mind_tick(self._env_context(), False, False, False, app_context=ctx)

        self.assertEqual(result, 0)
        fake_vault.save_vault.assert_called_once()
        module_vault.save_vault.assert_not_called()
        checkpoint.assert_called_once()

    def test_run_mind_tick_records_offered_using_injected_memory_store(self):
        fake_config = SimpleNamespace(
            allow_images=False,
            uses_bluesky=True,
            uses_fanvue=False,
            allow_posts=True,
            post_cap=5,
            reply_cap=10,
            wakeup_max_delay_minutes=0,
        )
        fake_memory = Mock()
        fake_memory.get_activity_counts_today.return_value = (0, 0, 0, 0)
        fake_memory.get_hours_since_last_post.return_value = 3.0
        fake_budget = Mock()
        fake_budget.can_generate_image.return_value = (False, "off")
        fake_vault = Mock(_load_failed=False)
        ctx = _make_context(
            config=fake_config,
            memory_store=fake_memory,
            budget_manager=fake_budget,
            vault=fake_vault,
        )
        store = Mock()
        store.load.return_value = {"recent_stream": [], "right_now": {}}

        with patch("agent.mind_state.mind_store", return_value=store), \
             patch("agent.wakeup._mind_background"), \
             patch("agent.wakeup._waiting_for_her", return_value=([], [])), \
             patch("agent.wakeup._feed", return_value=[]), \
             patch("agent.wakeup.gather_candidates", return_value=([], {})), \
             patch("agent.wakeup.eligible_candidates", return_value=([], {})), \
             patch("agent.reading.gather_reading", return_value=[]), \
             patch("agent.her_people.meanwhile"), \
             patch("agent.wakeup.notifier") as notif, \
             patch("agent.wakeup._her_page", return_value={}), \
             patch("agent.mind.direct_uris", return_value=set()), \
             patch("agent.mind.should_stay_away", return_value=False), \
             patch("agent.mind.build_picture", return_value=("pic", {})), \
             patch("agent.mind.decide", return_value=None), \
             patch("agent.wakeup.log_tick"), \
             patch("agent.wakeup._has_consecutive_model_unavailable", return_value=False), \
             patch("agent.wakeup.memory_store") as module_memory, \
             patch("agent.delivery.checkpoint"), \
             contextlib.redirect_stdout(io.StringIO()):
            notif.bond_facts.return_value = {"can_message_him": False}
            result = wakeup._run_mind_tick(self._env_context(), False, False, False, app_context=ctx)

        self.assertEqual(result, 0)
        fake_memory.record_offered_candidates.assert_called_once_with([])
        module_memory.record_offered_candidates.assert_not_called()
        fake_vault.save_vault.assert_called_once()


class TestAppContextRunnerCliInjection(unittest.TestCase):
    def test_run_preflight_uses_injected_config_and_vault(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_enc = pathlib.Path(tmp) / "vault.enc"
            fake_config = SimpleNamespace(
                is_operational=lambda: (True, "ok"),
                orchestrator_model="local/test",
                feelings_model="local/test",
                operator_text_model="local/test",
                post_text_model="local/test",
                reply_text_model="local/test",
                people_model="local/test",
                primary_text_model="local/test",
                classifier_model="local/test",
                vision_model="local/test",
                fallback_text_model="local/test",
                local_llm_url="",
                openrouter_api_key="",
                openrouter_base_url="https://openrouter.example/api/v1",
                telegram_bot_token="",
                telegram_chat_id="",
                telegram_api="https://api.telegram.example",
                uses_bluesky=False,
                kie_api_key="",
                comfyui_url="",
                comfyui_workflow="",
                comfyui_lora="",
                comfyui_primary=False,
            )
            fake_vault = Mock(enc_file=missing_enc)
            ctx = _make_context(config=fake_config, vault=fake_vault)

            with patch.object(config, "openrouter_api_key", "unused-module-key"), \
                 patch("agent.local_llm.is_local", return_value=True), \
                 patch("agent.local_llm.look", return_value=None), \
                 patch("agent.local_llm.bare", side_effect=lambda m: m), \
                 contextlib.redirect_stdout(io.StringIO()) as out:
                code = runner_cli.run_preflight(app_context=ctx)

        self.assertEqual(code, 1)  # local model unreachable from fake_config
        self.assertIn("[FAIL] local_model", out.getvalue())
        self.assertIn("[WARN] vault: no vault.enc yet", out.getvalue())

    def test_show_status_uses_injected_collaborators(self):
        fake_config = SimpleNamespace(
            post_cap=3,
            reply_cap=5,
            dm_cap=2,
            like_cap=10,
            enable_wakeups=False,
            orchestrator_model="fake/orch",
            wakeup_daily_budget=1.5,
            bsky_handle="",
            uses_bluesky=False,
            bsky_app_password="",
            kie_api_key="",
            openrouter_api_key="",
            local_llm_url="",
            primary_text_model="fake/primary",
            fallback_text_model="fake/fallback",
            operator_telegram_handle="@owner",
            telegram_bot_token="",
            emergency_stop=False,
        )
        fake_memory = Mock()
        fake_memory.get_activity_counts_today.return_value = (1, 2, 0, 4)
        fake_memory.get_hours_since_last_post.return_value = 1.5
        fake_memory.get_hours_since_last_action.return_value = 0.5
        fake_memory.get_last_daily_report_date.return_value = "2027-01-01"
        fake_memory.get_identity.return_value = {"full_name": "Injected Test", "birthday": "2000-01-01"}
        fake_memory.get_recent_context.return_value = {"posts": []}

        fake_budget = Mock()
        fake_budget.get_summary.return_value = {
            "daily_spend_usd": 0.123,
            "daily_budget_usd": 5.0,
            "monthly_spend_usd": 1.234,
            "monthly_budget_usd": 60.0,
            "active_reservations_usd": 0.0,
            "daily_images_count": 0,
            "max_daily_images": None,
        }
        fake_budget.get_active_reservations.return_value = {}
        ctx = _make_context(config=fake_config, memory_store=fake_memory, budget_manager=fake_budget)

        env_ctx = SimpleNamespace(
            local_time_display="12:00",
            day_of_week="Saturday",
            circadian_phase="midday",
            weather=SimpleNamespace(summary=lambda: "clear"),
            season="winter",
        )
        with patch("agent.runner_cli.build_environment_context", return_value=env_ctx), \
             patch("agent.runner_cli.home_now", return_value=dt.datetime(2027, 1, 2, 12, 0, tzinfo=dt.UTC)), \
             patch("agent.mind_state.mind_store") as ms, \
             patch("agent.state_manager.state_manager") as sm, \
             patch("agent.runner_cli.memory_store") as module_memory, \
             contextlib.redirect_stdout(io.StringIO()) as out:
            ms.return_value.load.return_value = {"active_plans": [], "phone": {}}
            ms.return_value.spent_today.return_value = 0.0
            sm.get_state.return_value = SimpleNamespace(mood_descriptor="calm", last_consolidation_date="none")
            code = runner_cli.show_status(app_context=ctx)

        self.assertEqual(code, 0)
        self.assertIn("Injected Test", out.getvalue())
        self.assertIn("fake/orch", out.getvalue())
        module_memory.get_identity.assert_not_called()


class TestAppContextDaemonInjection(unittest.TestCase):
    def test_daemon_uses_injected_vault_config_and_generator(self):
        fake_vault = Mock(_load_failed=False)
        fake_config = SimpleNamespace(enable_wakeups=False, telegram_bot_token="")
        fake_gen = Mock(last_scene={"old": True})
        ctx = _make_context(config=fake_config, vault=fake_vault, generator=fake_gen)

        d = daemon.Daemon(
            pathlib.Path("nowhere"),
            clock=lambda: 0.0,
            now=lambda: dt.datetime(2027, 1, 2, 12, 0, tzinfo=dt.UTC),
            sleep=lambda _s: None,
            app_context=ctx,
        )
        with patch("agent.daemon.vault") as module_vault, \
             patch("agent.daemon.generator") as module_gen, \
             patch("agent.daemon.run_tick", return_value=0), \
             patch("agent.state_manager.state_manager"):
            self.assertTrue(d.tick())

        fake_vault.save_vault.assert_called_once()
        module_vault.save_vault.assert_not_called()
        self.assertEqual(fake_gen.last_scene, {})
        self.assertIsNotNone(module_gen.last_scene)

    def test_daemon_problem_and_main_accept_injected_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            enc = root / "vault.enc"
            enc.write_bytes(b"ok")
            fake_vault = Mock(_load_failed=False, enc_file=enc)
            fake_vault.load_vault.return_value = True
            fake_config = SimpleNamespace(
                dry_run=False,
                uses_bluesky=False,
                is_operational=lambda: (True, "ok"),
            )
            ctx = _make_context(config=fake_config, vault=fake_vault)
            loop = Mock()
            loop.return_value.run.return_value = 0

            with execution_mode("live"), \
                 patch.dict(os.environ, {"DATA_ENCRYPTION_KEY": "k", "PERSONA_BACKUP_MINUTES": "0"}), \
                 patch("agent.daemon.DATA_DIR", root), \
                 patch("agent.daemon.state_moved", return_value=False), \
                 patch("agent.daemon.vault") as module_vault, \
                 patch("agent.daemon.Daemon", loop), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(daemon._problem(app_context=ctx))
                self.assertEqual(daemon.main(app_context=ctx), 0)

        fake_vault.load_vault.assert_called()
        module_vault.load_vault.assert_not_called()
        self.assertIs(loop.call_args.kwargs["app_context"], ctx)


if __name__ == "__main__":
    unittest.main()
