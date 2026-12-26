"""What she has on stays the same in her photos, her chat and her day until she changes, and only she changes it."""
import datetime as dt
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent import forget, mind, privacy_guard
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.life import LifeJournal
from agent.mind_state import MindStateStore, have_on, wore
from agent.state_manager import StateManager
from agent.visual_identity import LOOKS

HOODIE, DRESS = "a grey wool hoodie, black jeans", "a navy cotton dress"


class WearingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = pathlib.Path(folder.name)
        self.store, self.journal = MindStateStore(root / "mind_state.json"), LifeJournal(root / "life.json")
        self.ctx = build_environment_context()
        for target, value in (("agent.mind_state.mind_store", lambda: self.store), ("agent.life.journal", lambda: self.journal),
                              ("agent.state_manager.state_manager", StateManager(root / "state.json"))):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def on(self, private=True):
        return (have_on(self.store.load(), private=private) or {}).get("what")

    # --- the note itself ---

    def test_nothing_is_known_until_she_decides_and_moving_does_not_undress_her(self):
        self.assertIsNone(have_on(self.store.load(), private=True))
        self.store.put_on(HOODIE)
        self.store.set_right_now("cafe", "reading", "")
        self.assertEqual(self.on(), HOODIE)

    def test_saying_the_same_again_is_not_changing(self):
        self.store.put_on(HOODIE)
        since = self.store.load()["wearing"]["since"]
        self.store.put_on("A grey wool hoodie, black jeans.", private=True)
        self.assertEqual((self.store.load()["wearing"]["since"], self.on(private=False)), (since, HOODIE))
        for nothing in (None, "", " null ", "None", 5, ["x"]):
            self.store.put_on(nothing)
        self.assertEqual(self.on(), HOODIE)

    # --- her day ---

    def live(self, wearing=None, safe=True):
        with patch.object(generator, "is_public_safe", return_value=safe) as check:
            mind.live({"right_now": {"location": "home", "activity": "resting", "inner_thought": "", "wearing": wearing}}, self.ctx)
        return json.dumps([c.args[0] for c in check.call_args_list])

    def test_she_changes_when_she_decides_to_and_the_privacy_check_reads_it(self):
        self.assertIn(HOODIE, self.live(HOODIE))
        self.live(None)
        self.assertEqual(self.on(private=False), HOODIE)
        self.live(DRESS, safe=False)
        self.assertEqual((self.on(), self.on(private=False)), (DRESS, None))

    def test_her_day_knows_what_she_has_on_but_not_what_is_private(self):
        now = dt.datetime.now(dt.timezone.utc)
        self.assertIsNone(mind._wearing(self.store.load(), now))
        self.store.put_on(HOODIE)
        self.assertEqual(mind._wearing(self.store.load(), now)["what"], HOODIE)
        self.store.put_on("SECRET-CLOTHES", private=True)
        shown = mind._wearing(self.store.load(), now)
        self.assertNotIn("SECRET-CLOTHES", json.dumps(shown))
        self.assertIn("since_hours", shown)

    # --- the chat ---

    def test_the_chat_knows_it(self):
        self.store.set_right_now("sofa", "reading", "")
        self.store.put_on(HOODIE, private=True)
        self.assertIn(HOODIE, generator._private_life_block())

    def appraised(self, **more):
        raw = json.dumps({"feelings": {}, "because": "", **more})
        with patch.object(generator, "_build_private_system_prompt", return_value="S"), patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=(raw, "m")) as call:
            generator.appraise_operator_message("put on something warm?", self.ctx)
        self.asked = call.call_args.args[0]
        return generator.last_put_on

    def test_she_can_change_because_of_the_chat(self):
        self.assertEqual(self.appraised(wearing=HOODIE), HOODIE)
        self.assertIn('"wearing"', self.asked)
        self.assertIsNone(self.appraised())  # nothing left over from the message before

    def test_a_change_in_the_chat_is_kept_and_stays_private(self):
        from agent.notifier import OperatorNotifier
        from agent.runtime import execution_mode
        def appraise(text, context):
            generator.last_operator_moment, generator.last_life_changes, generator.last_put_on = None, [], HOODIE
            return {}, ""
        self.addCleanup(setattr, generator, "last_put_on", None)
        with execution_mode("live"), patch.object(generator, "appraise_operator_message", side_effect=appraise):
            OperatorNotifier._feel_about_message("cold?", self.ctx, False)
        self.assertEqual((self.on(), self.on(private=False)), (HOODIE, None))

    # --- photos ---

    def photo(self, wearing=None, private=False, **scene):
        raw = json.dumps({"description": "on the sofa with tea", "is_selfie": True, "location": None, "place": "Seoul", "wearing": wearing, **scene})
        with patch.object(generator, "_call_operator_llm" if private else "_call_llm", return_value=(raw, "m")) as call:
            drawn = generator.determine_image_scene("tea", self.ctx, image_kind="selfie" if scene.get("is_selfie", True) else "pov", private_only=private)
        self.payload = json.loads(call.call_args.args[1])
        return drawn

    def test_a_photo_is_planned_and_drawn_with_what_she_has_on(self):
        self.store.put_on(HOODIE)
        drawn = self.photo(HOODIE)
        self.assertEqual(self.payload["wearing"]["what"], HOODIE)
        self.assertIn(HOODIE, drawn.split(LOOKS)[1])
        self.assertIn(HOODIE, self.photo(None).split(LOOKS)[1])  # left out of the plan: she still has it on

    def test_a_selfie_is_drawn_with_the_clothes_it_shows_and_the_note_keeps_them_all(self):
        # An image model draws whatever it reads: her socks in the text made a selfie from her own hand a photo from head to toe.
        everything = HOODIE + ", blue jeans, grey wool socks"
        drawn = self.photo(everything, wearing_in_frame=HOODIE)
        self.assertIn(HOODIE, drawn.split(LOOKS)[1])
        self.assertNotIn("socks", drawn)
        self.assertEqual(generator.last_scene["wearing"], everything)
        for unusable in (None, "", "null", 5):
            self.assertIn("socks", self.photo(everything, wearing_in_frame=unusable))

    def test_explicit_no_clothes_does_not_fall_back_to_earlier_outfit(self):
        self.store.put_on(HOODIE)
        for bare in ("none", "nothing", "no clothes", " None "):
            drawn = self.photo(bare, private=True)
            self.assertIsNone(generator.last_scene["wearing"], bare)
            self.assertNotIn(HOODIE, drawn)

    def test_explicit_no_clothes_in_frame_omits_outfit_but_keeps_note(self):
        everything = HOODIE + ", blue jeans"
        for bare in ("none", "nothing", "no clothes"):
            drawn = self.photo(everything, wearing_in_frame=bare, private=True)
            self.assertEqual(generator.last_scene["wearing"], everything)
            self.assertNotIn(HOODIE, drawn)
            self.assertNotIn("blue jeans", drawn)

    def test_headless_closeup_draws_explicit_wearing_in_frame_only(self):
        self.store.put_on(HOODIE)
        drawn = self.photo(
            "black lace bra, blue jeans",
            private=True,
            face_in_photo=False,
            wearing_in_frame="black lace bra",
            description="close-up of torso and collarbone",
        )
        self.assertIn("black lace bra", drawn.split(LOOKS)[1])
        self.assertNotIn("blue jeans", drawn)
        self.assertNotIn(HOODIE, drawn)

    def test_the_planner_knows_that_everything_named_is_drawn(self):
        self.photo(HOODIE)
        with patch.object(generator, "_call_llm", return_value=("{}", "m")) as call:
            generator.determine_image_scene("tea", self.ctx, image_kind="selfie")
        asked = call.call_args.args[0]
        self.assertIn("draws everything it names", asked)
        self.assertIn("wearing_in_frame", asked)

    def test_a_change_for_a_photo_is_drawn_but_counts_only_once_it_was_sent(self):
        self.store.put_on(HOODIE)
        drawn = self.photo(DRESS)
        self.assertIn(DRESS, drawn)
        self.assertNotIn(HOODIE, drawn)
        self.assertEqual(self.on(), HOODIE)
        wore(generator.last_scene, private=False)
        self.assertEqual(self.on(private=False), DRESS)

    def test_a_view_or_a_close_up_shows_no_outfit(self):
        self.store.put_on(HOODIE)
        self.assertNotIn(HOODIE, self.photo(HOODIE, is_selfie=False, description="a cup on the table, no people"))
        self.assertNotIn(HOODIE, self.photo(HOODIE, face_in_photo=False, description="my hand around a mug"))
        wore({"is_selfie": False, "wearing": DRESS}, private=False)
        self.assertEqual(self.on(), HOODIE)

    def test_private_clothes_never_reach_a_public_photo(self):
        self.store.put_on("SECRET-CLOTHES", private=True)
        self.assertNotIn("SECRET-CLOTHES", self.photo(None))
        self.assertNotIn("SECRET-CLOTHES", json.dumps(self.payload))
        self.assertIn("SECRET-CLOTHES", self.photo(None, private=True))

    def test_a_sent_photo_never_fails_over_the_note(self):
        for scene in (None, {}, {"is_selfie": True}, {"is_selfie": True, "wearing": 5}):
            wore(scene, private=True)
        with patch.object(self.store, "put_on", side_effect=OSError("disk")):
            wore({"is_selfie": True, "wearing": DRESS}, private=True)

    def test_the_next_photo_of_a_set_hears_what_the_first_one_showed(self):
        from agent.social_actions import scene_note
        self.assertEqual(scene_note({"description": " on the pier ", "wearing": DRESS}), f"on the pier (wearing {DRESS})")
        self.assertEqual(scene_note({"description": "x" * 300, "wearing": None}), "x" * 160)
        self.assertEqual((scene_note({}), scene_note({"wearing": DRESS})), ("", ""))

    # --- privacy and forgetting ---

    def test_the_guard_compares_private_clothes_and_leaves_public_ones_alone(self):
        self.store.put_on("a borrowed rust velvet robe with torn sleeves", private=True)
        self.assertIn("a borrowed rust velvet robe with torn sleeves", privacy_guard._collect(True, False).texts)
        self.store.put_on(DRESS)
        self.assertIn(DRESS, privacy_guard._collect(True, False).public)

    def test_clothes_put_on_since_a_forgotten_moment_go(self):
        cut = dt.datetime.now(dt.timezone.utc)
        self.store.put_on(HOODIE, private=True)
        forget.moments(self.store, cut - dt.timedelta(hours=1))
        self.assertIsNone(self.on())
        self.store.put_on(HOODIE)
        forget.moments(self.store, cut + dt.timedelta(hours=1))
        self.assertEqual(self.on(), HOODIE)


if __name__ == "__main__":
    unittest.main()
