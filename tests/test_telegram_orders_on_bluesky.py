"""What he tells her to do on Telegram really happens on Bluesky, through the same choices her own wakeups have."""

import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent import mind, own_page
from agent.bsky_client import bsky_client
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel, capabilities
from agent.runtime import execution_mode

ME = "did:plc:me"
MINA = {"did": "did:plc:mina", "handle": "mina.bsky.social", "displayName": "Mina", "viewer": {}}
PROFILE = {"$type": "app.bsky.actor.profile", "displayName": "Mira", "description": "AI character"}
OLD_POST = {"uri": "at://did:plc:mina/app.bsky.feed.post/old", "cid": "c", "author": MINA,
            "record": {"text": "a long walk along the river with my old camera", "createdAt": "2026-01-02T00:00:00Z", "langs": ["en"]}}


class TestUnderstandingTheOrder(unittest.TestCase):
    def parse(self, message, **answer):
        raw = json.dumps({"mode": "execute", "confidence": 0.97, "authorization_quote": message, **answer})
        with patch.object(generator, "_call_llm", return_value=(raw, "mock")) as call:
            return generator.parse_operator_directive(message), call.call_args.args[0]

    def test_an_order_outside_the_special_ones_is_still_an_order(self):
        order, prompt = self.parse("change your name and bio on bluesky, make them feel like you", action_type="DO_ON_BLUESKY")
        self.assertTrue(order["is_order"])
        self.assertEqual((order["action_type"], order["topic_hint"]), ("DO_ON_BLUESKY", "change your name and bio on bluesky, make them feel like you"))
        self.assertIn("DO_ON_BLUESKY", prompt)

    def test_it_needs_his_own_words_like_every_other_order(self):
        order, _ = self.parse("your bio is nice", action_type="DO_ON_BLUESKY", authorization_quote="change your bio")
        self.assertFalse(order["is_order"])

    def test_a_command_for_it(self):
        order = generator.parse_operator_directive("/do unpin your post")
        self.assertEqual((order["action_type"], order["topic_hint"]), ("DO_ON_BLUESKY", "unpin your post"))

    def test_whatever_she_can_do_herself_is_offered_without_a_second_list(self):
        for kind in own_page.KINDS + tuple(mind.VERBS.values()):
            self.assertIn(kind.replace("_", " "), capabilities()["DO_ON_BLUESKY"])
            self.assertIn(kind, mind.ACTION_FORMAT)
        with patch.object(mind, "ACTION_KINDS", mind.ACTION_KINDS + ("send_flowers",)):
            self.assertIn("send flowers", capabilities()["DO_ON_BLUESKY"])


class TestNothingIsClaimedInChat(unittest.TestCase):
    def test_ordinary_chat_says_that_nothing_is_done_on_bluesky(self):
        with patch.object(generator, "_call_llm", return_value=("hm", "mock")) as call:
            generator.generate_operator_reply("did you like my idea for your bio?", build_environment_context(), {"is_order": False})
        self.assertTrue("nothing on Bluesky is being done or changed" in call.call_args.args[0])  # never print her private prompt


class TestCarryingItOut(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.channel = OperatorChannel(self.dir / "operator.json", persist=lambda: None)
        self.notifier = OperatorNotifier()
        self.notifier.action_identity = "operator:7"
        self.context = build_environment_context()
        self.profiles = {"mina.bsky.social": MINA}
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        on = stack.enter_context
        on(execution_mode("live"))
        on(patch("agent.vault.vault.vault_dir", self.dir))
        on(patch("agent.delivery.checkpoint"))
        on(patch("agent.runtime.may_publish", return_value=True))
        on(patch("agent.operator_channel.OperatorChannel", return_value=self.channel))
        on(patch("agent.wakeup.log_tick"))
        on(patch("agent.mind._describe_feed_images"))
        on(contextlib.redirect_stdout(io.StringIO()))
        for name, value in (("did", ME), ("jwt", "j"), ("dry_run", False), ("action_identity", "operator:7"), ("held_back", "")):
            on(patch.object(bsky_client, name, value, create=True))
        for name in ("list_notifications", "list_convos", "get_discovery_feed"):
            on(patch.object(bsky_client, name, return_value=[]))
        on(patch.object(bsky_client, "get_thread_context", return_value={}))
        self.author_feed = on(patch.object(bsky_client, "get_author_feed", return_value=[{"post": OLD_POST}]))
        on(patch.object(bsky_client, "xrpc_get", side_effect=self.get))
        self.raw = on(patch.object(bsky_client, "_xrpc_post_raw", return_value={"uri": "at://done", "cid": "x"}))
        self.screen = on(patch("agent.privacy_guard.screen", return_value=""))
        self.safe = on(patch.object(generator, "is_public_safe", return_value=True))
        self.choose = on(patch.object(generator, "_call_operator_llm"))
        self.report = on(patch.object(self.notifier, "report_to_operator", return_value=True))

    def get(self, endpoint, params=None):
        if endpoint.endswith("getRecord"):
            return {"value": dict(PROFILE), "cid": "cid1", "uri": "at://x"}
        if endpoint.endswith("getProfile"):
            return self.profiles.get(params["actor"], {})
        return {}

    def order(self, words, *actions, not_done=None):
        self.choose.return_value = (json.dumps({"actions": list(actions), "not_done": not_done}), "mock")
        return self.notifier.execute_operator_directive({"is_order": True, "action_type": "DO_ON_BLUESKY", "topic_hint": words}, self.context)

    def told(self):
        return self.report.call_args.args[1]

    def test_the_profile_is_really_changed_and_he_hears_exactly_what(self):
        result = self.order("update your name and bio", {"type": "edit_profile", "name": "mira", "bio": "an AI who likes rain"})
        self.assertTrue(result["success"])
        record = self.raw.call_args.args[1]["record"]
        self.assertEqual((record["displayName"], record["description"]), ("mira", "an AI who likes rain"))
        self.assertIn("an AI who likes rain", self.told())
        self.assertIn("an AI who likes rain", " ".join(result["did"]))
        self.assertIn("update your name and bio", self.choose.call_args.args[1])
        self.assertTrue(all(c.kwargs.get("ordered") for c in self.screen.call_args_list))

    def test_a_post_he_orders_keeps_the_words_chosen_for_it(self):
        with patch.object(generator, "generate_post", return_value=("hello from the rain", "m")) as write:
            self.order("post: hello from the rain", {"type": "post", "impulse": "hello from the rain"})
        self.assertEqual(write.call_args.kwargs["post_kind"], "ordered")

    def test_a_change_bluesky_did_not_confirm_is_never_called_done(self):
        self.raw.return_value = {}
        result = self.order("change your bio", {"type": "edit_profile", "bio": "an AI who likes rain"})
        self.assertFalse(result["success"])
        self.assertIn("did not go through", self.told())
        self.assertNotIn("Done and confirmed", self.told())

    def test_what_the_privacy_review_refuses_stays_unpublished_and_he_is_told(self):
        self.safe.return_value = False
        result = self.order("change your bio", {"type": "edit_profile", "bio": "an AI with a secret"})
        self.assertFalse(result["success"])
        self.raw.assert_not_called()
        self.assertIn("private", self.told())

    def test_an_order_that_cannot_be_done_becomes_an_honest_question(self):
        result = self.order("delete that one", not_done="it is not clear which post he means")
        self.assertTrue(result["needs_answer"])
        self.raw.assert_not_called()
        self.assertIn("it is not clear which post he means", self.told())

    def test_no_usable_choice_means_nothing_was_done(self):
        self.choose.return_value = (None, "failed")
        result = self.notifier.execute_operator_directive({"is_order": True, "action_type": "DO_ON_BLUESKY", "topic_hint": "fix your bio"}, self.context)
        self.assertFalse(result["success"])
        self.assertIn("Nothing was done", self.told())

    def test_someone_he_names_can_be_followed_muted_and_blocked(self):
        for kind, collection in (("follow", "app.bsky.graph.follow"), ("mute", None), ("block", "app.bsky.graph.block")):
            self.raw.reset_mock()
            result = self.order(f"{kind} @mina.bsky.social", {"type": kind, "ref": "u1"})
            self.assertTrue(result["success"], kind)
            self.assertEqual(self.raw.call_args.args[1].get("collection"), collection)
            self.assertIn("mina.bsky.social", self.told())

    def test_a_post_of_someone_he_names_may_be_older_than_her_feed(self):
        def like(system, prompt, **_):
            ref = next(p["ref"] for p in json.loads(prompt)["what_you_see"]["phone"]["feed"] if "river" in p["text"])
            return json.dumps({"actions": [{"type": "like", "ref": ref}], "not_done": None}), "mock"
        self.choose.side_effect = like
        result = self.notifier.execute_operator_directive(
            {"is_order": True, "action_type": "DO_ON_BLUESKY", "topic_hint": "like the river post of https://bsky.app/profile/mina.bsky.social"}, self.context)
        self.assertTrue(result["success"])
        self.assertEqual(self.raw.call_args.args[1]["record"]["subject"]["uri"], OLD_POST["uri"])

    def test_she_can_look_something_up_first_and_then_act_on_it(self):
        page = {"url": "https://example.org/rain", "title": "Rain", "text": "Petrichor is the smell of rain."}
        self.choose.side_effect = [
            (json.dumps({"look_up": ["smell of rain name"], "actions": []}), "m"),
            (json.dumps({"look_up": ["again"], "actions": [{"type": "edit_profile", "bio": "an AI who likes petrichor"}]}), "m")]
        with patch("agent.config.config.web_search", True), patch("agent.privacy_guard.find", return_value=""), \
             patch("agent.discussion.ReferenceLibrary.save_source") as save, \
             patch("agent.reading.search", return_value=[page]) as web:
            result = self.notifier.execute_operator_directive(
                {"is_order": True, "action_type": "DO_ON_BLUESKY", "topic_hint": "put the word for the smell of rain in your bio"}, self.context)
        self.assertTrue(result["success"])
        web.assert_called_once()
        save.assert_called_once()
        self.assertIn("Petrichor", self.choose.call_args.args[1])
        self.assertEqual(self.raw.call_args.args[1]["record"]["description"], "an AI who likes petrichor")

    def test_invented_targets_are_dropped(self):
        result = self.order("follow someone nice", {"type": "follow", "ref": "u9"}, {"type": "message_him", "impulse": "hi"})
        self.assertTrue(result["needs_answer"])
        self.raw.assert_not_called()

    def test_a_dry_run_changes_nothing_and_costs_nothing(self):
        result = self.notifier.execute_operator_directive({"is_order": True, "action_type": "DO_ON_BLUESKY", "topic_hint": "change your bio"},
                                                        self.context, dry_run=True)
        self.assertTrue(result["success"])
        self.choose.assert_not_called()
        self.raw.assert_not_called()

    def test_a_chat_with_him_stays_out_of_what_strangers_could_see(self):
        self.channel.update("1", inbound="call it our little secret", reply="ok", stage="done", ack_sent=True)
        self.order("change your bio", {"type": "edit_profile", "bio": "an AI who likes rain"})
        sent = json.loads(self.choose.call_args.args[1])
        self.assertIn("our little secret", json.dumps(sent["recent_private_conversation"]))
        self.assertNotIn("our little secret", json.dumps(sent["what_you_see"]))


if __name__ == "__main__":
    unittest.main()
