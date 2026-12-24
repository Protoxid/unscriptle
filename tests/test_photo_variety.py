"""She knows the photos she took before, so that the next one can be another picture."""
import json
import unittest
from unittest.mock import patch

from agent.generator import generator
from agent.image_engine import ImageEngine
from agent.runtime import MODE
from agent.visual_identity import build_image_prompt


def context():
    return type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-22"})()


class TestPhotoVariety(unittest.TestCase):
    PUBLIC = [{"date": "2026-12-20", "shot": "", "scene": "a wet street from the bus"}, {"date": "2026-12-21", "shot": "half_smile", "scene": "in the lift mirror"}]
    PRIVATE = [{"result": {"photo_shows": "on the sofa, phone on the shelf"}}, {"result": None}, {"result": {"photo_shows": "from above in the kitchen " + "x" * 600}}]

    def planned(self, private):
        """(instructions, what is sent along) for one photo."""
        seen = []
        token = MODE.set("live")
        self.addCleanup(MODE.reset, token)
        with patch.object(generator, "_call_operator_llm" if private else "_call_llm", side_effect=lambda system, user, **k: (seen.append((system, user)), ("{}", "mock"))[1]), \
             patch("agent.image_engine._load_visual_history", return_value=self.PUBLIC), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=self.PRIVATE):
            generator.determine_image_scene("morning", context(), private_only=private)
        return seen[0][0], json.loads(seen[0][1])

    def test_a_public_photo_knows_the_public_ones_and_never_a_private_one(self):
        system, sent = self.planned(private=False)
        self.assertEqual(sent["your_recent_photos"], ["a wet street from the bus", "in the lift mirror"])
        self.assertNotIn("sofa", json.dumps(sent))
        self.assertIn("your_recent_photos", system)

    def test_a_private_photo_knows_the_last_ones_of_both_sides(self):
        _, sent = self.planned(private=True)
        self.assertEqual(sent["your_recent_photos"][:3], ["a wet street from the bus", "in the lift mirror", "on the sofa, phone on the shelf"])
        self.assertTrue(sent["your_recent_photos"][3].startswith("from above in the kitchen"))
        self.assertLessEqual(len(sent["your_recent_photos"][3]), 240)

    def test_a_photo_without_her_in_it_is_remembered_too(self):
        engine = ImageEngine(api_key="k")
        token = MODE.set("live")
        self.addCleanup(MODE.reset, token)
        with patch.object(engine, "_submit_and_poll_task", return_value=(b"png", "p", None)), patch("agent.image_engine._record_visual_history") as kept:
            engine.generate_image("a wet street, no people", is_selfie=False, dry_run=False)
        self.assertEqual((kept.call_args.args[0]["shot"], kept.call_args.args[0]["scene"]), ("", "a wet street, no people"))

    def test_she_is_told_that_the_framing_goes_with_the_kind_of_photo(self):
        system, _ = self.planned(private=True)
        self.assertIn("camera distance and angle", system)
        self.assertIn("seldom centred, level, tidy or well lit", system)
        # Which framing suits which photo stays her idea: a rule for it would be the next recipe.
        self.assertNotRegex(system.lower(), r"(silly|funny)[^.]*(tilt|close)")

    def test_the_picture_model_is_not_told_to_hold_the_phone_straight(self):
        for selfie in (True, False):
            self.assertNotIn("straight", build_image_prompt("a face", is_selfie=selfie).lower())

    def test_a_photo_of_herself_is_not_always_called_a_selfie(self):
        """The picture model draws an outstretched arm for that word, also when the phone stood on a shelf."""
        self.assertNotIn("selfie", build_image_prompt("the phone stood on a shelf across the room", is_selfie=True).lower())


if __name__ == "__main__":
    unittest.main()
