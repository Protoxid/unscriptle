"""A persona without a Bluesky account lives, and talks on Telegram alone."""
import contextlib
import io
import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent import mind, tick, wakeup
from agent.config import config
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.notifier import OperatorNotifier
from agent.operator_channel import BLUESKY_ACTIONS, capabilities
from agent.runtime import execution_mode

BOND = {"can_message_him": True}


class NoAccount(unittest.TestCase):
    def setUp(self):
        for name in ("bsky_handle", "bsky_app_password"):
            self.use(patch.object(config, name, ""))
        self.ctx = build_environment_context()

    def use(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value


class TestStarting(NoAccount):
    def ready(self, **set_up):
        with patch.dict(os.environ, {"ENV": "production"}), contextlib.ExitStack() as stack:
            for name, value in set_up.items():
                stack.enter_context(patch.object(config, name, value))
            return config.is_operational()

    def test_telegram_alone_is_enough(self):
        self.assertTrue(self.ready(telegram_bot_token="t", telegram_chat_id="1")[0])

    def test_neither_is_not(self):
        ok, why = self.ready(telegram_bot_token="", telegram_chat_id="")
        self.assertFalse(ok)
        self.assertIn("Telegram", why)

    def test_half_an_account_does_not_start(self):
        """A lost password must not turn a persona with an account into one without."""
        for half in ({"bsky_handle": "noa.bsky.social"}, {"bsky_app_password": "p"}):
            ok, why = self.ready(telegram_bot_token="t", telegram_chat_id="1", **half)
            self.assertFalse(ok)
            self.assertIn("Bluesky", why)


class TestOneRun(NoAccount):
    def run_tick(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp, execution_mode("live"), contextlib.redirect_stdout(io.StringIO()), \
             patch("agent.vault.vault") as vault, patch("agent.delivery.recover_delivery", return_value=True), \
             patch("agent.model_catalog.catalog"), patch.object(tick, "image_engine"), patch.object(tick, "bsky_client") as client, \
             patch.object(tick, "notifier") as notifier, patch.object(tick, "_run_mind_tick", return_value=0) as wake:
            vault.vault_dir = pathlib.Path(tmp)
            notifier.process_operator_inbox.return_value = 0
            code = tick.run_tick(dry_run=False, **kwargs)
        return code, client, notifier, wake

    def test_she_wakes_up_and_nothing_counts_as_failed(self):
        code, client, notifier, wake = self.run_tick()
        self.assertEqual(code, 0)
        wake.assert_called_once()
        client.authenticate.assert_not_called()
        notifier.operational_alert.assert_not_called()
        self.assertTrue(notifier.process_operator_inbox.call_args.kwargs["actions_available"])  # photos for him still work

    def test_with_an_account_a_refused_password_still_fails(self):
        with patch.object(config, "bsky_handle", "noa.bsky.social"), patch.object(config, "bsky_app_password", "wrong"), \
             patch("agent.bsky_client.BlueskyClient.authenticate", return_value=False), tempfile.TemporaryDirectory() as tmp, \
             execution_mode("live"), contextlib.redirect_stdout(io.StringIO()), patch("agent.vault.vault") as vault, \
             patch("agent.model_catalog.catalog"), patch.object(tick, "image_engine"), patch.object(tick, "notifier") as notifier, \
             patch.object(tick, "_run_mind_tick") as wake:
            vault.vault_dir = pathlib.Path(tmp)
            notifier.process_operator_inbox.return_value = 0
            self.assertEqual(tick.run_tick(dry_run=False), 1)
        notifier.operational_alert.assert_called_with("authentication_failed")
        wake.assert_not_called()

    def test_a_forced_bluesky_action_is_refused(self):
        code, client, _, _ = self.run_tick(force_action="PUBLISH_TEXT_POST")
        self.assertEqual(code, 1)
        client.publish_text_post.assert_not_called()


class TestAWholeWakeup(NoAccount):
    def test_nothing_on_the_way_reaches_for_bluesky(self):
        from agent.bsky_client import BlueskyClient
        from agent.life import LifeJournal
        from agent.mind_state import MindStateStore
        from agent.operator_channel import OperatorChannel
        from agent.state_manager import StateManager
        for name in ("xrpc_get", "_xrpc_post_raw", "authenticate"):
            self.use(patch.object(BlueskyClient, name, side_effect=AssertionError("asked Bluesky")))
        decision = {"right_now": {"location": "the kitchen", "activity": "making tea", "inner_thought": "quiet"},
                    "actions": [{"type": "message_him", "impulse": "tea"}, {"type": "post", "impulse": "tea is ready, finally"}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            store = MindStateStore(root / "mind_state.json")
            journal = LifeJournal(root / "life.json")
            state = StateManager(root / "agent_state.json")
            channel = OperatorChannel(root / "operator_channel.json", persist=lambda: None)
            with execution_mode("live"), contextlib.redirect_stdout(io.StringIO()) as out, \
                 patch("agent.mind_state.mind_store", return_value=store), \
                 patch("agent.life.journal", return_value=journal), \
                 patch("agent.state_manager.state_manager", state), \
                 patch("agent.operator_channel.OperatorChannel", return_value=channel), \
                 patch.object(wakeup, "notifier") as notifier, \
                 patch.object(wakeup, "_save_everything"), patch.object(wakeup, "_mind_background"), patch.object(config, "wakeup_max_delay_minutes", 0), \
                 patch("agent.her_people.meanwhile"), patch("agent.continuity.reflect"), patch.object(mind, "decide", return_value=decision), \
                 patch.object(generator, "is_public_safe", return_value=True), patch("agent.reading.web_reading", return_value=[]):
                notifier.bond_facts.return_value = dict(BOND)
                notifier.reach_out.return_value = True
                self.assertEqual(wakeup._run_mind_tick(self.ctx, False, False, False), 0)
            notifier.reach_out.assert_called_once()
            self.assertNotIn("asked Bluesky", out.getvalue())
            self.assertEqual(store.load()["recent_stream"][-1]["did"], ["message_him"])


class TestWhatIsHeld(NoAccount):
    def test_an_old_bluesky_delivery_is_left_alone_and_does_not_stop_her(self):
        from agent import delivery
        rows = {"k": {"status": "prepared", "endpoint": "com.atproto.repo.createRecord", "payload": {}},
                "d": {"status": "uncertain", "endpoint": "chat.bsky.convo.sendMessage", "payload": {}}}
        with patch.object(delivery, "read_json", return_value=rows), patch.object(delivery.Outbox, "send") as send:
            self.assertTrue(delivery.recover_delivery())
        send.assert_not_called()

    def test_an_unclear_telegram_delivery_still_holds(self):
        from agent import delivery
        rows = {"t": {"status": "uncertain", "endpoint": "telegram.sendMessage", "payload": {}}}
        with patch.object(delivery, "read_json", return_value=rows):
            self.assertFalse(delivery.recover_delivery())


class TestHerDecision(NoAccount):
    def asked(self):
        picture, _ = mind.build_picture(self.ctx, {}, [], dict(BOND), {"can_post": False, "can_photo": True})
        with patch.object(generator, "call_orchestrator_llm", return_value=("{}", "mock")) as call:
            mind.decide(picture)
        return call.call_args.args[0], json.loads(call.call_args.args[1])

    def test_she_is_told_of_no_account_and_offered_nothing_there(self):
        system, seen = self.asked()
        self.assertNotIn("edit_profile", system)
        self.assertNotIn("Her Bluesky page", system)
        self.assertIn("no Bluesky account", system)
        self.assertIn("type:message_him", system)
        self.assertEqual(system.lower().count("bluesky"), 1)  # only that there is none
        self.assertIn("curious_about", system)
        for gone in ("your_recent_posts", "your_recent_replies", "page", "limits"):
            self.assertNotIn(gone, seen)
        self.assertEqual(set(seen["phone"]), {"reading"})

    def test_with_an_account_nothing_changes(self):
        with patch.object(config, "bsky_handle", "noa.bsky.social"):
            system, seen = self.asked()
        self.assertIn("edit_profile", system)
        self.assertIn("feed", seen["phone"])
        self.assertIn("your_recent_posts", seen)

    def test_only_writing_to_him_is_possible(self):
        decision = {"actions": [{"type": "post", "impulse": "the rain is loud tonight"}, {"type": "edit_profile", "name": "N"},
                                {"type": "message_him", "impulse": "the rain"}]}
        chosen = mind.valid_actions(decision, {}, {"can_post": True, "can_photo": True}, BOND)
        self.assertEqual([a["type"] for a in chosen], ["message_him"])


class TestTheChat(NoAccount):
    def test_orders_for_bluesky_are_talk(self):
        for text in ("/post the rain", "/photo the rain", "/do unpin your post", "/like", "/reply", "/dms"):
            self.assertFalse(generator.parse_operator_directive(text)["is_order"], text)
        raw = json.dumps({"mode": "clarify", "confidence": 0.9, "authorization_quote": "change your bio", "action_type": "DO_ON_BLUESKY"})
        with patch.object(generator, "_call_llm", return_value=(raw, "mock")):
            found = generator.parse_operator_directive("change your bio")
        self.assertFalse(found["is_order"] or found["needs_clarification"])

    def test_the_other_orders_still_work(self):
        self.assertEqual(generator.parse_operator_directive("/private_photo your desk")["action_type"], "SEND_PRIVATE_PHOTO")
        self.assertEqual(generator.parse_operator_directive("/plan a trip")["action_type"], "PLAN_LIFE")

    def test_she_knows_it_when_she_answers(self):
        with patch.object(generator, "_call_llm", return_value=("hm", "mock")) as call:
            generator.generate_operator_reply("post something", self.ctx, {"is_order": False})
        prompt = call.call_args.args[0]
        self.assertTrue("no Bluesky account" in prompt)  # never print her private prompt
        self.assertFalse("nothing on Bluesky is being done or changed" in prompt)

    def test_nothing_there_is_listed_as_possible(self):
        self.assertFalse(BLUESKY_ACTIONS & set(capabilities()))
        self.assertIn("SEND_PRIVATE_PHOTO", capabilities())

    def test_an_order_kept_from_before_is_answered_not_tried(self):
        notifier = OperatorNotifier()
        with patch.object(notifier, "report_to_operator") as told, patch("agent.bsky_client.bsky_client.ensure_session") as session:
            result = notifier.execute_operator_directive({"action_type": "PUBLISH_TEXT_POST", "topic_hint": "rain"}, self.ctx, dry_run=True)
        self.assertFalse(result["success"])
        self.assertIn("no Bluesky account", told.call_args.args[2])
        session.assert_not_called()


if __name__ == "__main__":
    unittest.main()
