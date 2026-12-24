import json
import unittest
from unittest.mock import patch

from agent.context_engine import build_environment_context
from agent.discussion import casual_draft, grounded_draft
from agent.generator import generator
from agent.voice import OWN_POST_VOICE, PRIVATE_TEXTING_VOICE, VOICE


class TestVoiceNaturalness(unittest.TestCase):
    def test_private_texting_voice_is_isolated_from_public_and_safe_for_private_boundaries(self):
        ctx = build_environment_context()
        public_sys = generator._build_system_prompt(ctx)
        self.assertNotIn(PRIVATE_TEXTING_VOICE, public_sys)
        for forbidden in (
            "NEVER use exclamation marks",
            "Anti-Engagement",
            "OVERRIDE<private_persona>",
            "PRIVATE SIDE",
            "Personality traits:",
            "Voice & Communication Rules:",
            "no exclamation marks",
        ):
            self.assertNotIn(forbidden, PRIVATE_TEXTING_VOICE)

    def test_voice_guides_leave_style_to_her_and_keep_honesty(self):
        for text in (VOICE, OWN_POST_VOICE, PRIVATE_TEXTING_VOICE):
            for fixed in ("em-dashes", "semicolons", "lowercase", "exclamation", "therapy-speak", "해요체"):
                self.assertNotIn(fixed, text)
        self.assertIn("without the relevant evidence", VOICE)
        self.assertIn("AI character", VOICE)
        self.assertIn("never call yourself human", VOICE)

    def test_private_texting_voice_wired_into_all_private_telegram_paths(self):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()

        with patch.object(generator, "_build_private_system_prompt", return_value="PRIVATE"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=("hey what's up", "mock")) as call:
            generator.generate_operator_reply("hey", ctx)
        self.assertIn(PRIVATE_TEXTING_VOICE, call.call_args.args[0])

        with patch.object(generator, "_build_private_system_prompt", return_value="PRIVATE"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=("posted https://bsky.app/x/1", "mock")) as call:
            generator.generate_operator_note("published https://bsky.app/x/1", ctx, must_include=["https://bsky.app/x/1"])
        self.assertIn(PRIVATE_TEXTING_VOICE, call.call_args.args[0])

        with patch.object(generator, "_build_private_system_prompt", return_value="PRIVATE"), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=('{"send": false}', "mock")) as call:
            generator.draft_outreach(ctx, {"location": "home", "activity": "reading"}, "", {})
        self.assertIn(PRIVATE_TEXTING_VOICE, call.call_args.args[0])

        with patch.object(generator, "_build_private_system_prompt", return_value="PRIVATE"), \
             patch.object(generator, "_call_operator_llm", return_value=("", "failed")) as call:
            generator.generate_daily_report({"date": "2026-12-15"}, ctx)
        self.assertEqual(call.call_args.args[0], "PRIVATE")
        self.assertIn(PRIVATE_TEXTING_VOICE, call.call_args.args[1])

    def test_operator_reply_lets_model_reply_freely_without_hardcoded_length_or_punctuation_gate(self):
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        heartfelt_reply = (
            "ugh come sit down for a second\n\n"
            "you sounded wiped out since this morning, what even happened with that meeting?\n\n"
            "tell me everything if you want, i'm right here and not going anywhere tonight "
            "and we can just talk nonsense instead if your brain is cooked lol"
        )
        with patch.object(generator, "_build_private_system_prompt", return_value="PRIVATE"), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=(heartfelt_reply, "mock")) as call:
            reply, _ = generator.generate_operator_reply("i had a rough day", ctx)
        self.assertEqual(reply, heartfelt_reply)
        self.assertEqual(call.call_count, 1)


class TestPublicReviewerLeavesStyleToHer(unittest.TestCase):
    def test_grounded_and_casual_reviewers_check_facts_not_style_in_two_calls(self):
        with patch.object(
            generator,
            "_call_llm",
            side_effect=[
                (json.dumps({"text": "small honest thought on the ending", "kind": "social", "claims": []}), "mock"),
                (json.dumps({"approved": True, "issue": "none"}), "mock"),
            ],
        ) as grounded_call:
            text, _ = grounded_draft(generator, "SYSTEM", {"target_text": "hello"}, content_type="reply")
        self.assertEqual(text, "small honest thought on the ending")
        self.assertEqual(grounded_call.call_count, 2)
        grounded_review = grounded_call.call_args_list[1].args[0]
        self.assertIn("never a reason to reject", grounded_review)
        self.assertIn("unsupported factual claims", grounded_review)
        self.assertNotIn("em-dashes", grounded_review)

        with patch.object(
            generator,
            "_call_llm",
            side_effect=[
                ("finished late stretching, knees feel better today", "mock"),
                (json.dumps({"approved": True, "issue": "none"}), "mock"),
            ],
        ) as casual_call:
            text2, _ = casual_draft(generator, "SYSTEM", {"idea": "stretching"})
        self.assertIn("finished late stretching", text2)
        self.assertEqual(casual_call.call_count, 2)
        casual_review = casual_call.call_args_list[1].args[0]
        self.assertIn("never a reason to reject", casual_review)
        self.assertIn("real professional authority to others", casual_review)
        self.assertNotIn("exclamation marks", casual_review)


if __name__ == "__main__":
    unittest.main()
