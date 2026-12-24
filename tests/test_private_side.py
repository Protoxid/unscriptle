"""Private Telegram side: configurable wording, separate persona and model, adult-only photo guards."""
import datetime as dt
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import private_prompts
from agent.mind_state import MindStateStore
from agent.generator import generator
from agent.image_engine import image_engine, private_scene_blocked
from agent.operator_channel import CAPABILITIES


def _override(key, default):
    return f"OVERRIDE<{key}>"


def _defaults(key, default):
    return default


class TestPrivatePromptLoader(unittest.TestCase):
    def tearDown(self):
        private_prompts.reload()

    def _load_with(self, env=None, file_text=None):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "private_prompts.json"
            if file_text is not None:
                local.write_text(file_text, encoding="utf-8")
            environ = {k: v for k, v in os.environ.items() if k != "PRIVATE_PROMPTS"}
            if env is not None:
                environ["PRIVATE_PROMPTS"] = env
            with patch.dict(os.environ, environ, clear=True), patch.object(private_prompts, "LOCAL_FILE", local):
                private_prompts.reload()
                return {k: private_prompts.private_prompt(k, "DEFAULT") for k in private_prompts.KEYS}

    def test_env_overrides_and_ignores_unknown_keys(self):
        got = self._load_with(env=json.dumps({"private_persona": "env tone", "other": "x"}))
        self.assertEqual(got["private_persona"], "env tone")
        self.assertEqual(got["who_he_is"], "DEFAULT")

    def test_env_takes_precedence_over_local_file(self):
        got = self._load_with(env=json.dumps({"who_he_is": "env"}), file_text=json.dumps({"who_he_is": "file"}))
        self.assertEqual(got["who_he_is"], "env")

    def test_local_file_used_without_env(self):
        got = self._load_with(file_text=json.dumps({"who_he_is": "file scene"}))
        self.assertEqual(got["who_he_is"], "file scene")

    def test_missing_or_invalid_source_falls_back_to_defaults(self):
        self.assertEqual(set(self._load_with().values()), {"DEFAULT"})
        self.assertEqual(set(self._load_with(env="{not json").values()), {"DEFAULT"})


class TestPrivateSide(unittest.TestCase):
    def test_youth_framing_blocked(self):
        for scene in ("schoolgirl in a bikini", "teen at the beach", "wearing a school uniform", "교복 거울 셀카"):
            self.assertTrue(private_scene_blocked(scene), scene)

    def test_adult_summerwear_not_blocked(self):
        for scene in ("bikini mirror selfie in the bathroom", "swimsuit by the pool at sunset"):
            self.assertFalse(private_scene_blocked(scene), scene)

    def test_private_photos_block_only_minor_harmful_illegal(self):
        from agent.notifier import OperatorNotifier
        for scene in ("nude on the sofa", "topless mirror selfie", "lingerie by the window", "something sexual", "naked in the hallway"):
            self.assertFalse(private_scene_blocked(scene), scene)
        for scene in ("high school girl in swimwear", "self-harm scars", "non-consensual act"):
            self.assertTrue(private_scene_blocked(scene), scene)
        with patch.object(image_engine, "generate_image") as made, patch("agent.budget_manager.budget_manager.reserve") as reserve:
            for scene in ("high school girl in swimwear", "self-harm scars", "non-consensual act"):
                img, why, over_budget = OperatorNotifier()._make_private_photo(scene, {}, is_dry=False, counts_toward_limit=False, purpose="t")
                self.assertEqual((img, over_budget), (None, False))
                self.assertTrue(why)
        made.assert_not_called()
        reserve.assert_not_called()
        with patch.object(image_engine, "generate_image", return_value=(b"ok", "p", None)) as made, \
             patch("agent.budget_manager.budget_manager.can_generate_image", return_value=(True, "")), \
             patch("agent.budget_manager.budget_manager.reserve", return_value="res"), \
             patch("agent.budget_manager.budget_manager.release"):
            img, why, over_budget = OperatorNotifier()._make_private_photo("naked in the hallway", {}, is_dry=True, counts_toward_limit=False, purpose="t")
        self.assertEqual((img, why, over_budget), (b"ok", "", False))
        made.assert_called_once()

    def _scene_prompts(self, fake):
        captured = []
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "summer"})()
        with patch("agent.generator.private_prompt", side_effect=fake), \
             patch.object(generator, "_call_llm", side_effect=lambda system, *a, **k: (captured.append(system), ("{}", "mock"))[1]):
            generator.determine_image_scene("x", ctx, image_kind="selfie", private_only=True)
            generator.determine_image_scene("x", ctx, image_kind="selfie", private_only=False)
        return captured

    def test_scene_default_follows_request_and_keeps_guards(self):
        private, public = self._scene_prompts(_defaults)
        self.assertIn("Follow the outfit, pose and setting asked for", private)
        self.assertIn("minor or youthful", private)
        self.assertIn("always an adult of 27", private)
        self.assertIn("NSFW is allowed", private)
        self.assertNotIn("private Telegram-only", public)
        self.assertNotIn("NSFW is allowed", public)

    def test_operator_reply_uses_private_persona_and_keeps_exact_reporting(self):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}})()
        with patch("agent.generator.private_prompt", side_effect=_override), \
             patch.object(generator, "_call_llm", return_value=("ok", "mock")) as call, \
             patch.object(generator, "_build_system_prompt", return_value="SYS"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]):
            generator.generate_operator_reply("hi", ctx)
        system = call.call_args.args[0]
        self.assertIn("OVERRIDE<private_persona>", system)
        self.assertIn("reported as they are", system)

    def _reply_call(self, directive=None):
        """Everything the model is sent for one Telegram reply: her instructions, with the context data, and his message."""
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}})()
        with patch("agent.generator.private_prompt", side_effect=_override), \
             patch.object(generator, "_call_llm", return_value=("ok", "mock")) as call, \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]):
            generator.generate_operator_reply("hi", ctx, directive)
        return call.call_args.args[0] + call.call_args.args[1]

    def test_order_rules_come_only_with_an_order_or_an_open_question(self):
        sent = self._reply_call({"is_order": False, "needs_clarification": False})
        for only_orders in ("request.is_order", '"capabilities"', '"request"'):
            self.assertNotIn(only_orders, sent)
        # Chat still may not announce a photo or post that is not being made.
        self.assertIn("No photo or post is being made on this turn", sent)
        for directive in ({"is_order": True, "action_type": "PUBLISH_TEXT_POST"}, {"is_order": False, "needs_clarification": True}):
            sent = self._reply_call(directive)
            for needed in ("request.is_order", "never authorize an action", '"capabilities"', '"request"'):
                self.assertIn(needed, sent)

    def test_an_order_tells_her_the_facts_and_not_what_to_answer(self):
        sent = self._reply_call({"is_order": True, "action_type": "SEND_PRIVATE_PHOTO"})
        self.assertIn("It has not happened yet", sent)
        self.assertIn("What you write to him is up to you", sent)
        self.assertNotIn("you're on it", sent)
        self.assertNotIn("one short line", sent)

    def test_she_knows_his_local_time_in_private_only(self):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch.dict("os.environ", {"OPERATOR_TIMEZONE": "UTC"}), \
             patch("zoneinfo.ZoneInfo", return_value=dt.timezone.utc), \
             patch("agent.continuity.ContinuityStore.context", return_value=""):
            self.assertRegex(generator._build_private_system_prompt(ctx), r"His local time right now: \d\d:\d\d \(\w+\)")
            self.assertNotIn("His local time", generator._build_system_prompt(ctx))

    def test_what_she_is_doing_is_not_offered_again_once_she_told_him(self):
        now = {"location": "the kitchen", "activity": "peeling tangerines at the kitchen table"}
        with tempfile.TemporaryDirectory() as tmp:
            store = MindStateStore(Path(tmp) / "mind_state.json")
            with patch("agent.mind_state.mind_store", return_value=store), \
                 patch.object(store, "load", return_value={**store.load(), "right_now": now}):
                fresh = generator._private_life_block([])
                told = generator._private_life_block(["i'm peeling tangerines at the kitchen table"])
        self.assertIn("peeling tangerines", fresh)
        self.assertNotIn("peeling tangerines", told)
        self.assertIn("already_mentioned_to_him", told)
        self.assertIn("the kitchen", told)

    def test_private_side_is_separate_from_public_persona(self):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch("agent.generator.private_prompt", side_effect=_override), \
             patch("agent.continuity.ContinuityStore.context", return_value=""):
            private = generator._build_private_system_prompt(ctx)
            public = generator._build_system_prompt(ctx)
        self.assertIn("OVERRIDE<private_persona>", private)
        self.assertIn("never appears in", private)
        self.assertIn("reported as they are", private)
        self.assertNotIn("NEVER use exclamation marks", private)
        self.assertNotIn("Anti-Engagement", private)
        self.assertNotIn("OVERRIDE<private_persona>", public)
        self.assertNotIn("PRIVATE SIDE", public)

    def test_her_telegram_prompt_holds_only_what_she_needs(self):
        # Background dumps (public opinions, day sketches, Bluesky lines, diary) are left to her memory search.
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX", "date_display": "2026-12-17", "circadian_phase": "morning"})()
        snap = {"today": {"moments": [{"when": "morning", "what": "DAY-SKETCH"}]}, "already_said_recently": [{"text": "SAID-ON-BLUESKY"}]}
        with patch("agent.generator.private_prompt", side_effect=_override), \
             patch("agent.continuity.ContinuityStore.context", return_value='[{"text": "PUBLIC-OPINION"}]'), \
             patch("agent.life.LifeJournal.snapshot", return_value=snap), \
             patch("agent.vault.vault.read_journal_entries", return_value=[{"date": "2026-12-16", "entry": "DIARY-ENTRY"}]), \
             patch("agent.memory_store.memory_store.get_recent_context", return_value={"replies": [{"target_handle": "x", "reply_text": "BSKY-REPLY"}]}):
            private = generator._build_private_system_prompt(ctx)
        for gone in ("PUBLIC-OPINION", "DAY-SKETCH", "SAID-ON-BLUESKY", "DIARY-ENTRY", "BSKY-REPLY"):
            self.assertNotIn(gone, private)
        for kept in ("OVERRIDE<private_persona>", "CTX", "YOUR FEELINGS RIGHT NOW", "reported as they are"):
            self.assertIn(kept, private)

    def test_her_memories_for_his_message_are_the_ones_that_fit_it(self):
        # One memory: what she keeps with him, plus her public side when it fits what he said.
        rows = [{"collection": "memories", "id": "b", "scope": "operator", "kind": "relationship", "text": "HE-LIKES-RAIN"}]
        with patch.object(generator, "_call_operator_llm", return_value=("hey", "m")) as call, \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value=json.dumps(rows)) as found:
            generator.generate_operator_reply("do you like rain?", type("Ctx", (), {})(), {"is_order": True})
        self.assertEqual(found.call_args.args[0], "do you like rain?")
        self.assertTrue(found.call_args.kwargs.get("fitting"))
        self.assertEqual([r["text"] for r in json.loads(call.call_args.args[1])["private_memory"]], ["HE-LIKES-RAIN"])

    def test_her_reply_to_him_goes_as_a_conversation(self):
        with patch.object(generator, "_call_operator_llm", return_value=("hey", "m")) as call, \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value="[]"):
            generator.generate_operator_reply("hi", type("Ctx", (), {})(), {"is_order": True})
        self.assertTrue(call.call_args.kwargs.get("chat"))

    def test_her_texts_to_him_run_at_0_9(self):
        with patch.object(generator, "_call_operator_llm", return_value=("hey", "m")) as call, \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value="[]"):
            generator.generate_operator_reply("hi", type("Ctx", (), {})(), {"is_order": True})
            generator.draft_outreach(type("Ctx", (), {})(), {"activity": "walking"}, "", {})
        self.assertEqual([c.kwargs["temperature"] for c in call.call_args_list], [0.9, 0.9])

    def test_she_chooses_what_to_call_him(self):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        for prompt in (generator._build_private_system_prompt(ctx), generator._build_system_prompt(ctx)):
            self.assertIn("What you call him is up to you", prompt)
            self.assertNotIn("my human", prompt)
            self.assertNotIn("'my human'", prompt)
        self.assertIn("never his real name", generator._build_system_prompt(ctx))

    def test_she_knows_what_the_photo_she_sent_shows(self):
        from agent.notifier import notifier
        ctx = type("Ctx", (), {"local_time_display": "07:00"})()
        with patch.object(generator, "determine_image_scene", return_value="reading in a grey jumper"), \
             patch.object(notifier, "_make_private_photo", return_value=(b"x", "", False)), \
             patch.object(notifier, "send_telegram_photo", return_value=True):
            result = notifier._directive_private_photo({"photos": 1}, ctx, True, True, "selfie", {"success": False})
        self.assertEqual(result["photo_shows"], "reading in a grey jumper")

    def test_private_photo_failure_reports_the_reason(self):
        from agent.budget_manager import budget_manager
        from agent.notifier import notifier
        ctx = type("Ctx", (), {"local_time_display": "07:00"})()
        directive = {"action_type": "SEND_PRIVATE_PHOTO", "photos": 1}
        with patch.object(generator, "determine_image_scene", return_value="scene"), \
             patch.object(budget_manager, "can_generate_image", return_value=(False, "Daily budget exhausted")), \
             patch.object(notifier, "report_to_operator") as report:
            result = notifier._directive_private_photo(directive, ctx, True, True, "selfie", {"success": False})
        self.assertFalse(result["success"])
        facts, fallback = report.call_args.args[1], report.call_args.args[2]
        self.assertIn("Daily budget exhausted", facts)
        self.assertIn("Daily budget exhausted", fallback)

    def test_private_side_keeps_life_facts_without_public_voice(self):
        from agent.memory_store import memory_store
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch("agent.continuity.ContinuityStore.context", return_value=""):
            private = generator._build_private_system_prompt(ctx)
        public_identity = memory_store.format_identity_prompt()
        self.assertIn(memory_store.format_identity_prompt(public_persona=False), private)
        for fixed in ("Personality traits:", "Voice & Communication Rules:", "no exclamation marks"):
            self.assertNotIn(fixed, public_identity)
            self.assertNotIn(fixed, private)
        self.assertIn("What you call him is up to you", public_identity)

    def test_checkin_note_uses_private_side(self):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch.object(generator, "_build_private_system_prompt", return_value="PRIVATE") as private, \
             patch.object(generator, "_build_system_prompt", return_value="PUBLIC") as public, \
             patch.object(generator, "_call_llm", return_value=("", "failed")) as call:
            generator.generate_daily_report({"date": "2026-12-14"}, ctx)
        private.assert_called_once()
        public.assert_not_called()
        self.assertEqual(call.call_args.args[0], "PRIVATE")

    def _reply_with(self, history, drafts):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch.object(generator, "_call_llm", side_effect=[(d, "mock") for d in drafts]) as call, \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=history), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]):
            reply, _ = generator.generate_operator_reply("another one", ctx)
        return reply, call

    OLD = [{"when": "5 minutes ago", "inbound": "photo", "reply": "On it.", "result": {}, "partial": False}]

    def _chat(self, drafts, directive=None, history=None):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch.object(generator, "_call_operator_llm", side_effect=[(d, "mock") for d in drafts]) as call, \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=self.OLD if history is None else history), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]):
            reply, _ = generator.generate_operator_reply("hey", ctx, directive or {"is_order": False})
        return reply, call

    def test_her_older_long_replies_are_shown_by_their_opening_only(self):
        long = "first bit here. " + "then a long essay follows " * 12
        history = [{"when": "9 minutes ago", "inbound": "his words " * 30, "reply": long, "result": {"success": True}, "partial": False},
                   {"when": "5 minutes ago", "inbound": "ok", "reply": long + "latest", "result": {}, "partial": False}]
        _, call = self._chat(["draft", "draft"], history=history)
        shown = json.loads(call.call_args_list[0].args[1])["recent_private_conversation"]
        self.assertEqual(shown[0]["reply"], "First bit here.")  # no mark: she once copied it into a real message
        self.assertEqual(shown[0]["inbound"], history[0]["inbound"])
        self.assertEqual(shown[0]["result"], {"success": True})
        self.assertEqual(shown[1]["reply"], ("F" + long[1:]).replace(". t", ". T") + "latest")
        self.assertEqual(history[0]["reply"], long)

    def test_an_emoji_she_keeps_using_is_shown_to_her_once(self):
        # Seventeen replies in a row carried one because the last sixteen did; her own habit was her only example.
        history = [{"inbound": "a", "reply": "noooo 😭 really", "result": {}}, {"inbound": "he 😭", "reply": "❤️", "result": {}},
                   {"inbound": "c", "reply": "stop 😭😭 i can't ❤️", "result": {}}, {"inbound": "d", "reply": "plain", "result": {}}]
        _, call = self._chat(["draft"], history=history)
        shown = json.loads(call.call_args_list[0].args[1])["recent_private_conversation"]
        self.assertEqual([r["reply"] for r in shown], ["Noooo really", "❤️", "Stop 😭 I can't ❤️", "Plain"])
        self.assertEqual(shown[1]["inbound"], "he 😭")
        self.assertEqual(history[0]["reply"], "noooo 😭 really")

    def test_removing_an_emoji_leaves_her_lines_and_bubbles_alone(self):
        history = [{"inbound": "a", "reply": "one 🥺\n||\ntwo  three 👩‍🚀", "result": {}}, {"inbound": "b", "reply": "ok 🥺👩‍🚀", "result": {}}]
        _, call = self._chat(["draft"], history=history)
        shown = json.loads(call.call_args_list[0].args[1])["recent_private_conversation"]
        self.assertEqual(shown[0]["reply"], "One\n||\nTwo  three")

    def test_short_older_replies_are_kept_whole(self):
        history = [{"inbound": "a", "reply": "no. never. ok maybe", "result": {}}, {"inbound": "b", "reply": "hm", "result": {}}]
        _, call = self._chat(["draft", "draft"], history=history)
        self.assertEqual(json.loads(call.call_args_list[0].args[1])["recent_private_conversation"][0]["reply"], "No. Never. Ok maybe")

    def test_ordinary_reply_is_sent_as_she_wrote_it(self):
        # A second "does this sound written?" pass used to rewrite it, and it stripped the feeling out.
        reply, call = self._chat(["what she wrote", "a rewrite"])
        self.assertEqual((reply, call.call_count), ("what she wrote", 1))

    def test_repeated_reply_is_regenerated_once(self):
        history = [{"inbound": "photo", "reply": "On it, my human.", "result": {}, "partial": False}]
        reply, call = self._reply_with(history, ["on it my human", "Coming right up, my human."])
        self.assertEqual(reply, "Coming right up, my human.")
        self.assertEqual(call.call_count, 2)
        self.assertIn("repeated an earlier reply", call.call_args.args[0])

    def test_new_reply_needs_no_retry(self):
        history = [{"inbound": "photo", "reply": "On it, my human.", "result": {}, "partial": False}]
        reply, call = self._reply_with(history, ["Sending it in a moment.", "Sending it in a moment."])
        self.assertEqual(reply, "Sending it in a moment.")
        self.assertNotIn("repeated an earlier reply", call.call_args.args[0])

    def test_live_action_report_is_ai_written_with_exact_link(self):
        from agent.notifier import OperatorNotifier
        notifier = OperatorNotifier()
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch("agent.runtime.may_publish", return_value=True), \
             patch.object(generator, "generate_operator_note", return_value="yours, my human: https://x/1") as note, \
             patch.object(notifier, "send_telegram_message", return_value=True) as send:
            notifier.report_to_operator(ctx, "published at https://x/1", "done: https://x/1", dry_run=False, must_include=["https://x/1"])
        note.assert_called_once()
        self.assertEqual(send.call_args.args[0], "yours, my human: https://x/1")

    def test_action_report_falls_back_when_generation_fails(self):
        from agent.notifier import OperatorNotifier
        notifier = OperatorNotifier()
        with patch("agent.runtime.may_publish", return_value=True), \
             patch.object(generator, "generate_operator_note", return_value=""), \
             patch.object(notifier, "send_telegram_message", return_value=True) as send:
            notifier.report_to_operator(None, "facts", "exact fallback", dry_run=False)
        self.assertEqual(send.call_args.args[0], "exact fallback")

    def test_operator_note_rejects_missing_link(self):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch.object(generator, "_call_llm", return_value=("all done, my human", "mock")):
            self.assertEqual(generator.generate_operator_note("published at https://x/1", ctx, must_include=["https://x/1"]), "")

    def test_operator_model_used_first_then_falls_back(self):
        from agent.config import config
        with patch.object(config, "operator_text_model", "vendor/private-model"), \
             patch.object(generator, "_call_llm", side_effect=[("hi", "vendor/private-model")]) as call:
            self.assertEqual(generator._call_operator_llm("s", "u"), ("hi", "vendor/private-model"))
        self.assertEqual(call.call_args.kwargs["model_override"], "vendor/private-model")
        with patch.object(config, "operator_text_model", "vendor/private-model"), \
             patch.object(generator, "_call_llm", side_effect=[(None, "failed"), ("hi", "primary")]) as call:
            self.assertEqual(generator._call_operator_llm("s", "u"), ("hi", "primary"))
        self.assertNotIn("model_override", call.call_args.kwargs)
        with patch.object(config, "operator_text_model", ""), \
             patch.object(generator, "_call_llm", return_value=("hi", "primary")) as call:
            generator._call_operator_llm("s", "u")
        call.assert_called_once()
        self.assertNotIn("model_override", call.call_args.kwargs)

    def test_capability_always_states_limits(self):
        text = CAPABILITIES["SEND_PRIVATE_PHOTO"]
        self.assertIn("Always an adult", text)
        self.assertIn("Telegram", text)


class TestTelegramTexting(unittest.TestCase):
    def test_markdown_emphasis_marks_do_not_reach_telegram(self):
        # Telegram shows **bold** as literal asterisks; the words stay, the marks go. A lone * (a correction) stays.
        from agent.validator import validator
        ok, clean, _ = validator.validate_outgoing_text("ah, noted — **not studying now**. __really__\nthat*",
                                                        content_type="operator", check_repetition=False)
        self.assertTrue(ok)
        self.assertEqual(clean, "ah, noted, not studying now. really\nthat*")

    def test_her_line_breaks_and_exclamations_are_kept_everywhere(self):
        from agent.validator import validator
        text = "reply: omg wait!!\nyou're kidding\n\n\n\nsend it rn"
        ok, clean, _ = validator.validate_outgoing_text(text, content_type="operator", check_repetition=False)
        self.assertTrue(ok)
        self.assertEqual(clean, "omg wait!!\nyou're kidding\n\nsend it rn")
        _, public, _ = validator.validate_outgoing_text("omg wait!!\nyou're kidding", content_type="dm", check_repetition=False)
        self.assertIn("!!", public)
        self.assertEqual(public, "omg wait!!\nyou're kidding")


class TestOperatorModelRoom(unittest.TestCase):
    def test_operator_model_gets_room_and_fallback_keeps_the_original_limit(self):
        from unittest.mock import patch
        from agent.config import config
        from agent.generator import generator, OPERATOR_MODEL_MIN_TOKENS
        with patch.object(config, "operator_text_model", "aion-labs/aion-3.5"), \
             patch.object(generator, "_call_llm", side_effect=[(None, "failed"), ("ok", "haiku")]) as call:
            self.assertEqual(generator._call_operator_llm("s", "u", max_tokens=120), ("ok", "haiku"))
        self.assertEqual(call.call_args_list[0].kwargs["max_tokens"], OPERATOR_MODEL_MIN_TOKENS)
        self.assertEqual(call.call_args_list[1].kwargs["max_tokens"], 120)

    def test_as_chat_never_emits_spontaneous_marker_as_fake_user_turn(self):
        from agent.generator import SPONTANEOUS_INBOUND_MARKER
        from agent.llm_transport import _as_chat
        from agent.private_writing import _directive_history, _without_her_habits

        history = [
            {"when": "3 hours ago", "inbound": SPONTANEOUS_INBOUND_MARKER, "reply": "leading thought"},
            {"when": "2 hours ago", "inbound": "hey", "reply": "hi"},
            {"when": "1 hour ago", "inbound": SPONTANEOUS_INBOUND_MARKER, "reply": "just saw rain start"},
        ]
        cleaned = _without_her_habits(history)
        self.assertNotIn(SPONTANEOUS_INBOUND_MARKER, json.dumps(cleaned))
        self.assertNotIn(SPONTANEOUS_INBOUND_MARKER, json.dumps(_directive_history(history)))

        sys_out, turns, msg = _as_chat("SYS", json.dumps({
            "message": "you okay?",
            "recent_private_conversation": history,
        }))
        self.assertEqual(msg, "you okay?")
        self.assertNotIn(SPONTANEOUS_INBOUND_MARKER, json.dumps(turns))
        self.assertEqual(turns[0], {"role": "user", "content": "hey"})
        self.assertEqual(turns[1]["role"], "assistant")
        self.assertIn("hi", turns[1]["content"])
        self.assertIn("just saw rain start", turns[1]["content"])
        self.assertIn("leading thought", sys_out)

        _, outreach_turns, outreach_msg = _as_chat("SYS", json.dumps({
            "chat_turn_prompt": "Write if you feel like it.",
            "recent_private_conversation": cleaned,
        }))
        self.assertEqual(outreach_msg, "Write if you feel like it.")
        self.assertEqual(outreach_turns[0]["role"], "user")


if __name__ == "__main__":
    unittest.main()
