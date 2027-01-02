"""Unit tests for typed cross-module contracts in ``agent.contracts``."""
from __future__ import annotations

import dataclasses
import importlib
import subprocess
import sys
import unittest

from agent import contracts, mind
from agent.contracts import (
    FanvuePostRequest,
    FanvueSnapshot,
    MindDecision,
    OperatorTurn,
    ScenePlan,
)
from agent.prompts import mind as mind_prompts


class TestContracts(unittest.TestCase):
    def test_scene_plan_accepts_parsed_shape(self):
        plan: ScenePlan = {
            "description": "mirror shot in hallway",
            "is_selfie": True,
            "face_in_photo": True,
            "taken": "arm's length",
            "location": None,
            "place": "hallway",
            "expression": "half smile",
            "wearing": "grey hoodie",
            "light": "warm hallway bulb",
            "aspect": "3:4",
        }
        self.assertTrue(plan["is_selfie"])
        self.assertEqual(plan["aspect"], "3:4")

    def test_mind_decision_supports_right_now_with_key(self):
        decision: MindDecision = {
            "right_now": {
                "location": "home",
                "activity": "making tea",
                "inner_thought": "quiet afternoon",
                "in_short": "tea at home",
                "with": [],
                "at_home": True,
                "wearing": None,
            },
            "feelings": [{"feeling": "calm", "level": 0.6, "because": "rain outside", "about": "world"}],
            "actions": [{"type": "message_him", "impulse": "thought of him"}],
            "timing": {"delay_minutes": 1.0, "next_check_minutes": 45},
            "private_note": None,
        }
        self.assertEqual(decision["right_now"]["with"], [])
        self.assertEqual(decision["timing"]["next_check_minutes"], 45)

    def test_fanvue_snapshot_shape(self):
        snap: FanvueSnapshot = {
            "can_post": True,
            "comfyui_available": False,
            "pending_uncertain": False,
            "hours_since_last_post": 12.5,
            "min_interval_hours": 8.0,
            "default_audience": "subscribers",
            "queued_count": 1,
            "upcoming_photos": [{"file": "01_couch.png", "cue": "couch", "audience": "subscribers", "price": None}],
            "recent_posts": [{"file": "00_test.png", "source": "queue", "photo_count": 1, "hours_ago": 12.5}],
        }
        self.assertEqual(snap["upcoming_photos"][0]["file"], "01_couch.png")
        self.assertFalse(snap["comfyui_available"])

    def test_fanvue_post_request_is_frozen(self):
        req = FanvuePostRequest(file="01_couch.png", photos=1, audience="subscribers", price=500)
        self.assertTrue(dataclasses.is_dataclass(req))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            req.photos = 2  # type: ignore[misc]

    def test_operator_turn_shape(self):
        turn: OperatorTurn = {
            "inbound": "hey",
            "reply": "hey",
            "directive": {"is_order": False},
            "ack_sent": True,
            "stage": "done",
            "created_at": "2027-01-02T12:00:00+00:00",
            "result": {},
            "his_messages": {"1": "hey"},
            "edits": [{"id": "1", "first": "he", "now": "hey", "at": "2027-01-02T12:00:01+00:00", "learned": True}],
        }
        self.assertTrue(turn["ack_sent"])
        self.assertEqual(turn["edits"][0]["now"], "hey")

    def test_exports_and_prompts_have_no_circular_import(self):
        for name in ("ScenePlan", "MindDecision", "FanvueSnapshot", "OperatorTurn", "FanvuePostRequest"):
            self.assertIn(name, contracts.__all__)
        self.assertIs(mind.SYSTEM, mind_prompts.SYSTEM)
        self.assertIs(mind.ACTION_RULES, mind_prompts.ACTION_RULES)
        self.assertIn("right_now", mind.FORMAT)
        self.assertIn("post_fanvue", mind.FANVUE_ACTION_FORMAT)
        proc = subprocess.run(
            [sys.executable, "-c", "import agent.prompts, agent.prompts.mind, agent.contracts"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        importlib.reload(mind_prompts)


if __name__ == "__main__":
    unittest.main()
