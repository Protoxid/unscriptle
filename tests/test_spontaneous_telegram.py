"""Spontaneous self-initiated Telegram outreach: privacy, pacing guards, photo safety, and continuity."""
import contextlib
import datetime as dt
import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent.budget_manager import BudgetManager
from agent.config import config
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.image_engine import image_engine
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode


# She thinks first (tests/test_thoughts_of_him.py), then writes.
THOUGHT = (json.dumps({"thoughts": ["he comes to mind"], "want": "to tell him"}), "mock")


class TestSpontaneousTelegramOutreach(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.channel = OperatorChannel(self.root / "operator_channel.json", persist=lambda: None)
        self.channel_patch = patch("agent.operator_channel.OperatorChannel", return_value=self.channel)
        self.channel_patch.start()
        self.addCleanup(self.channel_patch.stop)

        self.budget = BudgetManager(self.root / "budget_ledger.json")
        self.budget_patch = patch("agent.budget_manager.budget_manager", self.budget)
        self.budget_patch.start()
        self.addCleanup(self.budget_patch.stop)

        dry = patch.object(config, "dry_run", False)
        dry.start()
        self.addCleanup(dry.stop)
        queue_dir = tempfile.TemporaryDirectory()  # his queued messages, apart from what other tests left behind
        self.addCleanup(queue_dir.cleanup)
        queue = patch("agent.vault.vault.vault_dir", pathlib.Path(queue_dir.name))
        queue.start()
        self.addCleanup(queue.stop)
        self.notifier = OperatorNotifier()
        self.context = build_environment_context()

    def reach_out(self):
        return self.notifier.reach_out(self.context, {"location": "home", "activity": "stretching"})

    def test_decline_sends_nothing_and_records_nothing(self):
        with execution_mode("live"), \
             patch.object(generator, "_call_operator_llm", side_effect=[THOUGHT, ('{"send":false}', "mock")]), \
             patch.object(self.notifier, "send_telegram_message") as send_msg, \
             patch.object(self.notifier, "send_telegram_photo") as send_photo:
            self.assertFalse(self.reach_out())
        send_msg.assert_not_called()
        send_photo.assert_not_called()
        self.assertEqual(self.channel.load()["outreach"], {})
        self.assertEqual(self.channel.history(), [])

    def test_spontaneous_text_delivers_privately_and_surfaces_in_history(self):
        secret_msg = "hey, random thought. did you eat yet? i'm starving"
        buf = io.StringIO()
        with execution_mode("live"), \
             patch.object(generator, "_call_operator_llm", side_effect=[THOUGHT, (json.dumps({
                 "send": True, "message": secret_msg, "photo": False, "image_kind": None, "photo_idea": None
             }), "mock")]), \
             patch.object(self.notifier, "send_telegram_message", return_value=True) as send_msg, \
             patch("agent.continuity.learn_interaction") as learn, \
             patch("agent.life.LifeJournal.record") as life_rec, \
             contextlib.redirect_stdout(buf):
            ok = self.reach_out()

        self.assertTrue(ok)
        send_msg.assert_called_once_with(secret_msg, dry_run=False)
        self.assertNotIn(secret_msg, buf.getvalue())
        life_rec.assert_not_called()
        self.assertEqual(learn.call_args.kwargs["scope"], "operator")

        state = self.channel.load()
        self.assertEqual(len(state["outreach"]), 1)
        history = self.channel.history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["reply"], secret_msg)
        self.assertIsNone(self.channel.pending_request())

    def test_spontaneous_photo_uses_private_pipeline_and_counts_toward_image_cap(self):
        secret_caption = "just finished stretching, my legs are dead"
        secret_scene = "sitting on wooden floor in Seongsu studio, hair in messy bun"
        with execution_mode("live"), \
             patch.object(generator, "_call_operator_llm", side_effect=[THOUGHT, (json.dumps({
                 "send": True, "message": secret_caption, "photo": True,
                 "image_kind": "selfie", "photo_idea": "tired after stretching"
             }), "mock")]), \
             patch.object(generator, "determine_image_scene", return_value=secret_scene) as scene_fn, \
             patch.object(image_engine, "generate_image", return_value=(b"jpeg_bytes", "prompt", None)) as gen_img, \
             patch.object(self.notifier, "send_telegram_photo", return_value=True) as send_photo, \
             patch("agent.image_engine._record_visual_history") as vis_rec, \
             patch("agent.continuity.learn_interaction"):
            generator.last_scene = {"is_selfie": True, "location": "studio", "place": "Seongsu-dong", "expression": "tired"}
            ok = self.reach_out()

        self.assertTrue(ok)
        self.assertTrue(scene_fn.call_args.kwargs["private_only"])
        gen_img.assert_called_once()
        send_photo.assert_called_once_with(b"jpeg_bytes", caption=secret_caption, dry_run=False)
        vis_rec.assert_not_called()
        self.assertEqual(self.budget.get_summary()["daily_images_count"], 1)
        self.assertIn("private photo", self.channel.history()[0]["reply"])

    def test_failed_photo_aborts_without_sending_text_caption(self):
        with execution_mode("live"), \
             patch.object(generator, "_call_operator_llm", side_effect=[THOUGHT, (json.dumps({
                 "send": True, "message": "look at this!!", "photo": True,
                 "image_kind": "pov", "photo_idea": "rainy street"
             }), "mock")]), \
             patch.object(generator, "determine_image_scene", return_value=""), \
             patch.object(self.notifier, "send_telegram_message") as send_msg, \
             patch.object(self.notifier, "send_telegram_photo") as send_photo:
            ok = self.reach_out()

        self.assertFalse(ok)
        send_msg.assert_not_called()
        send_photo.assert_not_called()
        self.assertEqual(self.channel.load()["outreach"], {})

    def test_paused_moments_never_reach_the_model(self):
        with patch.object(generator, "_call_operator_llm") as llm:
            with execution_mode("offline"):
                self.assertFalse(self.reach_out())
            with execution_mode("live"), patch.object(config, "dry_run", True):
                self.assertFalse(self.reach_out())
            self.channel.setting("off")
            with execution_mode("live"):
                self.assertFalse(self.reach_out())
        llm.assert_not_called()  # a chat a few minutes old no longer keeps her quiet: how soon she writes is hers

    def test_draft_outreach_uses_chat_turns_and_accepts_raw_text_photo_and_skip(self):
        with patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.continuity.ContinuityStore.context", return_value="[]"), \
             patch.object(generator, "_call_operator_llm", return_value=("SKIP", "mock")) as skip_call:
            self.assertIsNone(generator.draft_outreach(self.context, {"location": "home", "activity": "reading"}, "", {"can_send_him_photo": True}))
        self.assertTrue(skip_call.call_args.kwargs.get("chat"))

        raw_with_photo = "rain just started out of nowhere\n||\nlook at the street\n[photo: pov | wet alley from window]"
        with patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.continuity.ContinuityStore.context", return_value="[]"), \
             patch.object(generator, "_call_operator_llm", return_value=(raw_with_photo, "mock")):
            proposal = generator.draft_outreach(self.context, {"location": "home", "activity": "reading"}, "", {"can_send_him_photo": True})
        self.assertIsNotNone(proposal)
        self.assertEqual(proposal["message"], "rain just started out of nowhere\n||\nlook at the street")
        self.assertTrue(proposal["photo"])
        self.assertEqual(proposal["image_kind"], "pov")
        self.assertEqual(proposal["photo_idea"], "wet alley from window")

    def test_a_declined_message_is_never_sent_however_it_is_dressed(self):
        for decline in ('"SKIP"', "**SKIP**", "[SKIP]", "`skip`", "SKIP, he is asleep", "SKIP\n\nhe is probably asleep",
                        "he is asleep by now.\n\nSKIP", "SKIP."):
            self.assertEqual(generator._read_outreach(decline, [], True)[1], "declined", decline)
        for real in ("skip the gym today and talk to me", "i might skip dinner", "nothing much, just tea"):
            self.assertEqual(generator._read_outreach(real, [], True)[1], "proposed", real)

    def test_read_outreach_rejects_korean_or_explained_declines_and_strips_multiple_photo_tags(self):
        for decline in ("SKIP", "SKIP — nothing to say right now", "skip: busy", "스킵", "패스", "안 보냄", "없음"):
            proposal, status = generator._read_outreach(decline, [], True)
            self.assertIsNone(proposal, decline)
            self.assertEqual(status, "declined", decline)
        multi, status = generator._read_outreach("hey [photo: pov | coffee mug] look [photo: selfie | smiling]", [], True)
        self.assertEqual(status, "proposed")
        self.assertIsNotNone(multi)
        self.assertNotIn("[photo:", multi["message"])
        self.assertTrue(multi["photo"])
        self.assertEqual(multi["image_kind"], "pov")
        self.assertEqual(multi["photo_idea"], "coffee mug")


if __name__ == "__main__":
    unittest.main()
