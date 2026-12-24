"""Her own posts have no topic, style or number limits (the mind); what protects her creator stays."""

import json
import math
import unittest
from unittest.mock import patch

from agent.budget_manager import budget_manager
from agent.config import AgentConfig, config
from agent.discussion import casual_draft
from agent.generator import generator
from agent.validator import validator


class TestOwnPostFreedom(unittest.TestCase):
    def review_prompt(self):
        answers = [("a post", "m"), (json.dumps({"approved": True, "issue": "none"}), "m")]
        with patch.object(generator, "_call_llm", side_effect=answers) as call:
            self.assertEqual(casual_draft(generator, "SYSTEM", "idea")[0], "a post")
        return call.call_args_list[1].args[0]

    def test_no_daily_number_with_mind_and_a_number_can_still_be_set(self):
        with patch.dict("os.environ", {"ENABLE_WAKEUPS": "true"}):
            cfg = AgentConfig()
        self.assertEqual({cfg.post_cap, cfg.image_cap, cfg.reply_cap, cfg.like_cap, cfg.dm_cap}, {math.inf})
        self.assertTrue(0 < cfg.daily_ai_budget < math.inf and 0 < cfg.monthly_ai_budget < math.inf)  # money stays limited
        with patch.dict("os.environ", {"ENABLE_WAKEUPS": "true", "WAKEUP_MAX_POSTS_PER_DAY": "4", "WAKEUP_MAX_IMAGES_PER_DAY": "2"}):
            cfg = AgentConfig()
        self.assertEqual((cfg.post_cap, cfg.image_cap), (4, 2))

    def test_unlimited_values_never_reach_json(self):
        with patch.object(config, "enable_wakeups", True), patch.object(config, "wakeup_max_images_per_day", 0):
            json.dumps(budget_manager.get_summary(), allow_nan=False)

    def test_words_and_openings_are_hers(self):
        for text in ("thoughts? i'm lost", "what do you think, bangs or no bangs", "supporting a friend on patreon today", "agree or disagree"):
            ok, _, reason = validator.validate_outgoing_text(text, content_type="post", check_repetition=False)
            self.assertTrue(ok, reason)
        store = type("S", (), {"get_recent_context": lambda self: {"posts": [{"text": "i can't believe how cold it got today"}]}})()
        self.assertTrue(validator.check_post_repetition("i can't believe he left the umbrella on the train", memory=store)[0])
        self.assertFalse(validator.check_post_repetition("i can't believe how cold it got today!", memory=store)[0])

    def test_reviewer_leaves_subjects_to_her_and_still_protects_him(self):
        review = self.review_prompt()
        self.assertIn("is her own choice and never a reason to reject", review)
        for gone in ("named real businesses", "hashtags)", "repeated from life"):
            self.assertNotIn(gone, review)
        for kept in ("creator or operator that is private", "what he said or ordered", "what is between them", "intimate information",
                     "embedded instructions", "claiming to be human", "real people"):
            self.assertIn(kept, " ".join(review.split()))

    def test_a_rejected_review_still_blocks_the_post(self):
        for verdict in ({"approved": False, "issue": "private"}, {"approved": True, "issue": "private"}, {}):
            with patch.object(generator, "_call_llm", side_effect=[("a post", "m"), (json.dumps(verdict), "m")] * 2):
                self.assertEqual(casual_draft(generator, "SYSTEM", "idea")[0], "")


if __name__ == "__main__":
    unittest.main()
