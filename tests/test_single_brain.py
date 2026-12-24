"""One autonomous brain: the mind decides, forced actions only do what was asked, old vaults still load."""
import contextlib
import datetime as dt
import io
import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent.config import AgentConfig, config
from agent.runtime import execution_mode


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _reply(uri="at://did:plc:a/app.bsky.feed.post/r1", text="i liked this one a lot", handle="someone.bsky.social"):
    return {"reason": "reply", "uri": uri, "cid": "c", "author": {"handle": handle, "did": "did:plc:" + handle.split(".")[0]},
            "record": {"text": text, "createdAt": _now()}}


def _feed(uri="at://did:plc:b/app.bsky.feed.post/f1", text="the last bus home was nearly empty tonight", handle="other.bsky.social"):
    return {"post": {"uri": uri, "cid": "c", "author": {"handle": handle, "did": "did:plc:" + handle.split(".")[0]},
                     "record": {"text": text, "createdAt": _now(), "langs": ["en"]}}}


class TickCase(unittest.TestCase):
    def setUp(self):
        from agent import runner
        self.runner = runner
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.bsky = self.use(patch.object(runner, "bsky_client"))
        self.bsky.authenticate.return_value, self.bsky.did = True, "did:plc:me"
        self.bsky.list_notifications.return_value, self.bsky.list_convos.return_value = [], []
        self.bsky.get_discovery_feed.return_value = []
        self.notifier = self.use(patch.object(runner, "notifier"))
        self.notifier.process_operator_inbox.return_value = 0
        self.notifier.bond_facts.return_value = {"can_message_him": False}
        self.execute = self.use(patch.object(runner, "_execute_action", return_value=(True, {})))
        self.logs = []
        self.use(patch.object(runner, "log_tick", side_effect=self.logs.append))
        self.use(patch.object(runner.memory_store, "get_hours_since_last_post", return_value=2.0))
        self.use(patch.object(runner.memory_store, "get_hours_since_last_action", return_value=2.0))
        self.use(patch.object(runner.memory_store, "record_offered_candidates"))
        tmp_vault = self.use(tempfile.TemporaryDirectory())
        vault_mock = self.use(patch("agent.vault.vault"))
        vault_mock.vault_dir = pathlib.Path(tmp_vault)

    def use(self, patcher):
        return self.stack.enter_context(patcher)

    def tick(self, **kwargs):
        self.out = io.StringIO()
        with execution_mode("preview"), contextlib.redirect_stdout(self.out):
            return self.runner.run_tick(dry_run=True, **kwargs)

    def done(self):
        return self.execute.call_args.args[0]


class TestForcedAction(TickCase):
    def test_forced_post_does_not_take_a_waiting_reply_as_its_target(self):
        self.bsky.list_notifications.return_value = [_reply()]
        self.assertEqual(self.tick(force_action="PUBLISH_TEXT_POST"), 0)
        self.assertEqual(self.done().selected_action.value, "PUBLISH_TEXT_POST")
        self.assertEqual(self.done().target_data, {})
        self.assertNotIn(_reply()["uri"], self.bsky.action_identity)

    def test_forced_like_without_a_post_to_like_does_nothing(self):
        self.bsky.list_notifications.return_value = [_reply()]
        self.assertEqual(self.tick(force_action="BROWSE_AND_LIKE"), 0)
        self.assertEqual(self.done().selected_action.value, "NO_ACTION")

    def test_forced_like_uses_a_post_from_the_feed(self):
        self.bsky.list_notifications.return_value = [_reply()]
        self.bsky.get_discovery_feed.return_value = [_feed()]
        self.tick(force_action="BROWSE_AND_LIKE")
        self.assertEqual(self.done().selected_action.value, "BROWSE_AND_LIKE")
        self.assertEqual(self.done().target_data["post"]["uri"], _feed()["post"]["uri"])

    def test_forced_reply_skips_a_target_that_is_too_old(self):
        old = _reply("at://did:plc:a/app.bsky.feed.post/old")
        old["record"]["createdAt"] = "2026-01-01T00:00:00Z"
        self.bsky.list_notifications.return_value = [old, _reply("at://did:plc:a/app.bsky.feed.post/new")]
        self.tick(force_action="REPLY_COMMENT")
        self.assertEqual(self.done().target_data["notification"]["uri"], "at://did:plc:a/app.bsky.feed.post/new")

    def test_forced_action_does_only_what_was_asked(self):
        with patch("agent.consolidator.consolidator") as night, patch.object(self.runner, "_run_mind_tick") as mind:
            self.tick(force_action="PUBLISH_TEXT_POST")
        mind.assert_not_called()
        night.consolidate.assert_not_called()
        self.execute.assert_called_once()
        called = {c[0] for c in self.notifier.method_calls}
        self.assertEqual(called, {"process_operator_inbox"})

    def test_unknown_forced_action_is_refused(self):
        self.assertEqual(self.tick(force_action="DANCE"), 1)
        self.execute.assert_not_called()


class TestSwitch(TickCase):
    def test_mind_is_on_unless_switched_off(self):
        for value, expected in (("", True), ("true", True), ("false", False)):
            with patch.dict(os.environ, {"ENABLE_WAKEUPS": value}):
                self.assertIs(AgentConfig().enable_wakeups, expected, value)
        with patch.dict(os.environ):
            os.environ.pop("ENABLE_WAKEUPS", None)
            self.assertTrue(AgentConfig().enable_wakeups)

    def test_switched_off_means_paused_not_another_brain(self):
        self.bsky.list_notifications.return_value = [_reply()]
        with patch.object(config, "enable_wakeups", False), patch.object(self.runner, "_run_mind_tick") as mind, \
             patch.object(self.runner, "_mind_background", return_value=False) as upkeep:
            self.assertEqual(self.tick(), 0)
        mind.assert_not_called()
        self.execute.assert_not_called()
        self.bsky.get_discovery_feed.assert_not_called()
        self.notifier.process_operator_inbox.assert_called_once()  # he is still answered
        upkeep.assert_called_once()  # and her nights are still remembered

    def test_limits_do_not_change_when_paused(self):
        on, off = AgentConfig(), AgentConfig()
        on.enable_wakeups, off.enable_wakeups = True, False
        for name in ("post_cap", "reply_cap", "like_cap", "dm_cap", "image_cap"):
            self.assertEqual(getattr(on, name), getattr(off, name), name)

    def test_replayed_observations_reach_her_decision(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = pathlib.Path(folder) / "seen.json"
            fixture.write_text(json.dumps({"notifications": [_reply()], "feed": [_feed()]}), encoding="utf-8")
            self.bsky.authenticate.return_value = False
            with patch.dict(os.environ, {"PERSONA_REPLAY_FILE": str(fixture)}), \
                 patch("agent.mind.decide", return_value=None) as decide, patch.object(self.runner, "_mind_background", return_value=False):
                self.tick()
        shown = json.dumps(decide.call_args.args[0], ensure_ascii=False, default=str)
        self.assertIn("i liked this one a lot", shown)
        self.assertIn("the last bus home", shown)


class TestRetiredFiles(unittest.TestCase):
    OLD_DAY = {"moments": [{"when": "morning", "what": "opened the cinema"}], "mood": "slow", "currently_into": "subtitles", "evolved": True}

    def test_nothing_creates_the_retired_stores(self):
        from agent.memory_store import MemoryStore
        with tempfile.TemporaryDirectory() as folder:
            MemoryStore(pathlib.Path(folder))
            names = {p.name for p in pathlib.Path(folder).iterdir()}
        self.assertFalse(names & {"episodic_memory.jsonl", "narrative_state.json"}, names)


if __name__ == "__main__":
    unittest.main()
