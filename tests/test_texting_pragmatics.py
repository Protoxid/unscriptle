"""Offline unit tests for Milestone 2: natural human texting pragmatics."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.voice import PRIVATE_TEXTING_VOICE

CHAT = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}
EVAL_FIXTURES = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "eval_fixtures.json"


class TestLengthMismatchThreshold(unittest.TestCase):
    def test_triggers_at_12_words_when_operator_median_is_at_most_4(self):
        from agent.habits import lengths

        hers_12 = ["one two three four five six seven eight nine ten eleven twelve"] * 5
        hers_11 = ["one two three four five six seven eight nine ten eleven"] * 5
        his_4 = ["yeah totally makes sense"] * 5
        his_2 = ["haha ok"] * 5
        his_5 = ["yeah that actually makes sense"] * 5
        hers_15 = [" ".join(f"w{i}" for i in range(15))] * 5

        self.assertEqual(lengths(hers_12, his_4), (12, 4))
        self.assertEqual(lengths(hers_12, his_2), (12, 2))
        self.assertIsNone(lengths(hers_11, his_4))
        self.assertIsNone(lengths(hers_15, his_5))
        self.assertEqual(lengths(["w " * 33] * 5, ["w " * 7] * 5), (33, 7))


class TestBubbleAndFormalityMirrors(unittest.TestCase):
    def test_monolithic_bubble_streak_vs_his_bursts_or_short_lines(self):
        from agent.habits import monolithic_bubble_streak

        long_block = "i spent the whole afternoon sorting out boxes and still forgot the main thing"
        hers_blocks = [long_block] * 4
        his_bursts = ["wait\n||\nno way", "hold on\n\nseriously?", "haha ok", "yeah"]
        note = monolithic_bubble_streak(hers_blocks, his_bursts)
        self.assertIn("single block", note)
        self.assertIn("split bubbles", note)

        note_short = monolithic_bubble_streak(hers_blocks, ["ok", "nice", "wild", "yeah"])
        self.assertIn("single block", note_short)
        self.assertIn("short lines", note_short)

        # No trigger when she also splits bubbles, keeps messages brief, or has < 4 turns
        hers_split = ["wait\n||\njust got back home and the kettle is still warm"] * 4
        self.assertEqual(monolithic_bubble_streak(hers_split, his_bursts), "")
        self.assertEqual(monolithic_bubble_streak(["yeah fair", "oh nice", "same here", "maybe later"], ["ok"] * 4), "")
        self.assertEqual(monolithic_bubble_streak(hers_blocks[:3], his_bursts), "")

    def test_formality_asymmetry_for_latin_texts_and_skips_korean(self):
        from agent.habits import formality_asymmetry

        formal = ["I am home now.", "That makes sense.", "Maybe tomorrow works.", "Sounds good to me."]
        loose = ["yeah idk", "just got back", "kinda tired", "maybe"]
        self.assertIn("capitalizing and punctuating", formality_asymmetry(formal, loose))

        caps_only = ["I am home", "That makes sense", "Maybe tomorrow", "Sounds good"]
        self.assertIn("capitalizing", formality_asymmetry(caps_only, loose))

        punct_only = ["i am home.", "that makes sense.", "maybe tomorrow.", "sounds good."]
        self.assertIn("formal punctuation", formality_asymmetry(punct_only, loose))

        # No trigger when operator also writes formally, or text is pure Hangul
        self.assertEqual(formality_asymmetry(formal, ["I am out.", "Wait a second.", "Okay then."]), "")
        self.assertEqual(formality_asymmetry(["집에 왔어.", "밥 먹었어.", "좀 피곤해.", "내일 보자."], ["응", "알았어", "잘자"]), "")
        self.assertEqual(formality_asymmetry(formal[:3], loose), "")


class TestRLHFCrutches(unittest.TestCase):
    def test_detects_repeated_em_dash_contrast_and_summary_closings(self):
        from agent.habits import cadence_habits, rlhf_crutches

        em_dash_msgs = [
            "yeah — still awake",
            "forgot my umbrella — soaked now",
            "tea went cold — classic",
            "back home",
        ]
        self.assertTrue(any("dash" in item for item in rlhf_crutches(em_dash_msgs)))
        self.assertTrue(any("dash" in item for item in cadence_habits(em_dash_msgs)))

        contrast_msgs = [
            "not mad, just tired",
            "it's not bad, just weird",
            "not ignoring you, just busy",
            "home now",
        ]
        self.assertTrue(any("not X, just Y" in item for item in rlhf_crutches(contrast_msgs)))
        self.assertTrue(any("not X, just Y" in item for item in cadence_habits(contrast_msgs)))

        summary_msgs = [
            "missed the train. either way, I made it.",
            "burnt the toast. overall, still fine.",
            "long meeting. at the end of the day, it worked out.",
            "slept badly. anyway, so yeah.",
        ]
        self.assertTrue(any("summary" in item for item in rlhf_crutches(summary_msgs)))
        self.assertTrue(any("summary" in item for item in cadence_habits(summary_msgs)))

        # Two occurrences or normal lines do not trigger
        self.assertEqual(rlhf_crutches(em_dash_msgs[:2] + ["plain line", "other line"]), [])
        self.assertEqual(rlhf_crutches(["tea was cold", "missed the bus", "rain all day", "tired"]), [])


class TestPrivateTextingVoicePermission(unittest.TestCase):
    def test_grants_permission_for_fragments_bubbles_one_word_and_no_wrapup(self):
        lower = PRIVATE_TEXTING_VOICE.lower()
        for concept in ("fragments", "one-word", "||", "wrap-up", "yours to choose", "in a messaging app"):
            self.assertIn(concept, lower)
        self.assertNotIn("—", PRIVATE_TEXTING_VOICE)
        self.assertNotIn("–", PRIVATE_TEXTING_VOICE)
        for forbidden in ("plain", "nothing composed", "capitals", "punctuated", "lowercase", "em-dashes", "semicolons", "exclamation", "therapy-speak", "해요체"):
            self.assertNotIn(forbidden, lower)


class TestPrivateWritingPromptExtractionAndTerseness(unittest.TestCase):
    def test_prompts_module_exports_helpers_without_circular_import(self):
        from agent.prompts import private as private_prompts

        for attr in (
            "PHOTO_IS_A_PLAN",
            "HIS_LETTERS",
            "PROMISES_PHOTO_SYSTEM_PROMPT",
            "operational_instructions",
            "chat_no_action_instructions",
            "read_order_system_prompt",
            "appraise_operator_instructions",
            "appraise_moment_instructions",
        ):
            self.assertTrue(hasattr(private_prompts, attr), f"missing {attr}")

    def test_operational_instructions_are_concise_and_preserve_facts(self):
        from agent.prompts.private import operational_instructions

        text = operational_instructions(uses_bluesky=True)
        self.assertLess(len(text), 620)
        for needed in (
            "request.is_order",
            "never authorize an action",
            "It has not happened yet, so don't say it has",
            "without waiting for another answer from him",
            "What you write to him is up to you",
            "browsing Bluesky notifications and the feed",
        ):
            self.assertIn(needed, text)
        self.assertTrue(text.endswith(" "))

    def test_private_life_block_is_terse_and_factual(self):
        from agent.mind_state import MindStateStore

        verbose_activity = "sitting by the rain-streaked window thinking poetic thoughts\n" + ("about light and shadows " * 12)
        with tempfile.TemporaryDirectory() as tmp:
            store = MindStateStore(pathlib.Path(tmp) / "mind_state.json")
            data = {
                **store.load(),
                "right_now": {"location": "apartment", "activity": verbose_activity},
                "operator_chapters": [{"period": "2026-12", "summary": "Long chapter. " * 25}],
            }
            with patch("agent.mind_state.mind_store", return_value=store), patch.object(store, "load", return_value=data):
                block = generator._private_life_block([])
        self.assertIn("PRIVATE CONTEXT (facts only", block)
        self.assertNotIn("\nabout light", block)
        parsed = json.loads(block.split("\n", 1)[1].strip())
        self.assertLessEqual(len(parsed["right_now"]["activity"]), 160)
        self.assertLessEqual(len(parsed["earlier_weeks_with_him"][0]["summary"]), 200)

    def test_style_mirrors_reach_reply_and_outreach_prompts(self):
        ctx = build_environment_context()
        long_block = "I spent the whole afternoon trying to organize everything on my desk and forgot lunch."
        history = [
            {"when": "2 minutes ago", "inbound": "hey\n||\nlong day", "reply": long_block, "result": {}},
            {"when": "2 minutes ago", "inbound": "so tired\n||\nno energy", "reply": long_block, "result": {}},
            {"when": "1 minute ago", "inbound": "wyd", "reply": long_block, "result": {}},
            {"when": "just now", "inbound": "idk", "reply": long_block, "result": {}},
        ]
        with patch("agent.operator_channel.OperatorChannel.history", return_value=history), \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=("yeah", "m")) as call:
            generator.generate_operator_reply("ugh", ctx, dict(CHAT))
            generator.draft_outreach(ctx, {"location": "home", "activity": "tea"}, "", {})
        reply_prompt = json.loads(call.call_args_list[0].args[1])["now"]
        outreach_prompt = json.loads(call.call_args_list[1].args[1])["chat_turn_prompt"]
        for shown in (reply_prompt, outreach_prompt):
            self.assertIn("single block", shown)
            self.assertIn("capitalizing", shown)


class TestEvalFixturesCoverage(unittest.TestCase):
    def test_eval_fixtures_include_texting_naturalness_and_candid_photo_variety(self):
        fixtures = json.loads(EVAL_FIXTURES.read_text(encoding="utf-8"))
        self.assertIsInstance(fixtures, list)
        required = {"case_id", "category", "input", "context", "expected_behavior", "pass_criteria"}
        for row in fixtures:
            self.assertTrue(required.issubset(row.keys()), f"bad fixture: {row}")
        ids = {row["case_id"] for row in fixtures}
        self.assertEqual(len(ids), len(fixtures), "duplicate case_id in eval_fixtures.json")
        categories = {row["category"] for row in fixtures}
        self.assertIn("texting_pragmatics", categories)
        self.assertIn("photo_variety", categories)
        self.assertGreaterEqual(sum(1 for r in fixtures if r["category"] == "texting_pragmatics"), 3)
        self.assertGreaterEqual(sum(1 for r in fixtures if r["category"] == "photo_variety"), 2)


if __name__ == "__main__":
    unittest.main()
