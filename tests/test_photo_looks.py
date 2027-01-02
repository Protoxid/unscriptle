"""Her rooms and things look the same in every photo, and in the chat she stays true to what was really sent."""
import json
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent import private_writing, privacy_guard
from agent.config import config
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.image_engine import ImageEngine
from agent.life import LifeJournal
from agent.visual_identity import LOOKS, build_image_prompt

DATE = "2026-12-22"


class LooksTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.journal = LifeJournal(pathlib.Path(folder.name) / "life.json")
        mocked = patch("agent.life.journal", return_value=self.journal)
        mocked.start()
        self.addCleanup(mocked.stop)

    def scene(self, looks, description="sitting in my hallway in a sweater and jeans, scarf beside me", private=False):
        raw = json.dumps({"description": description, "is_selfie": True, "location": None, "place": "Seoul", "looks": looks})
        with patch.object(generator, "_call_operator_llm" if private else "_call_llm", return_value=(raw, "m")) as self.call:
            return generator.determine_image_scene("home", build_environment_context(), image_kind="selfie", private_only=private)

    def test_a_new_look_reaches_the_picture_and_the_next_one_gets_the_same(self):
        first = self.scene({"hallway": "white walls, oak floor", "scarf": "rust-red chunky wool"})
        self.assertIn("rust-red chunky wool", first)
        again = self.scene({"Scarf": None, "hallway": None})
        self.assertIn("rust-red chunky wool", again)
        self.assertIn("white walls, oak floor", again)
        self.assertEqual(json.loads(self.call.call_args.args[1])["saved_looks"]["scarf"], "rust-red chunky wool")


    def test_the_looks_of_her_things_never_fill_the_picture(self):
        long = "cream walls, a rattan lamp, a round table with a linen cloth, three framed prints, a tall plant and a stack of books by the door"
        drawn = self.scene({"sweater": "grey", "hallway": long, "table": "oak", "lamp": "rattan"}).split(LOOKS)[1]
        self.assertEqual(drawn, f"sweater: grey; hallway: {long}; table: oak; lamp: rattan")

    def test_a_thing_that_is_not_in_the_photo_stays_out_of_it(self):
        self.scene({"scarf": "rust-red chunky wool"})
        self.assertNotIn("rust-red", self.scene({}, description="tea at the table"))

    def test_a_look_from_the_private_side_never_reaches_a_public_photo(self):
        self.scene({"scarf": "SECRET-LOOK"}, private=True)
        self.assertNotIn("SECRET-LOOK", self.scene({"scarf": None}))
        self.assertNotIn("SECRET-LOOK", self.call.call_args.args[1])

    def test_stale_other_room_and_unworn_clothes_looks_are_dropped(self):
        self.scene({"living room": "grey fabric sofa and heater", "bedroom": "cream walls and white bed"}, private=True)
        self.scene({"oversized cream knit": "Oversized cream chunky knit sweater", "cream knit shorts": "Cream ribbed knit shorts"}, private=True)
        raw = json.dumps({
            "description": "Bedroom mirror, standing turned sideways, bare from the waist up, wearing black thermal leggings",
            "is_selfie": True,
            "location": None,
            "place": "Seoul",
            "wearing": "black thermal leggings",
            "wearing_in_frame": "black thermal leggings",
            "looks": {
                "bedroom": None,
                "living room": None,
                "oversized cream knit": None,
                "cream knit shorts": None,
            },
        })
        with patch.object(generator, "_call_operator_llm", return_value=(raw, "m")):
            out = generator.determine_image_scene("mirror", build_environment_context(), image_kind="selfie", private_only=True)
        self.assertIn("cream walls and white bed", out)
        self.assertNotIn("grey fabric sofa", out)
        self.assertNotIn("chunky knit sweater", out)
        self.assertNotIn("ribbed knit shorts", out)

    def test_remember_looks_truncates_on_word_or_comma_boundary(self):
        long_val = "Small bedroom with cream painted walls, pale wood floor, bed against the inner wall, white cotton bedding, one wardrobe door blocked by the bed, dusty old biscuit tin of buttons sitting in the far corner"
        self.scene({"bedroom": long_val}, private=True)
        saved = self.journal.private_details()["how_bedroom_looks"]["value"]
        self.assertLessEqual(len(saved), 200)
        self.assertFalse(saved.endswith("butto"))
        self.assertFalse(saved.endswith("of"))

    def test_scene_prompt_forbids_forcing_chat_props_into_background(self):
        self.scene({}, private=True)
        system = self.call.call_args.args[0]
        self.assertIn("do NOT force previously mentioned objects", system)
        self.assertIn("background context only", system)

    def test_stop_word_garment_and_room_furniture_look_filtering(self):
        self.scene({"black top": "fitted black crop top", "tan coat": "long tan wool coat", "bedroom": "cream walls and pale wood floor"}, private=True)
        raw = json.dumps({
            "description": "Lying on the bed in morning light, coated glass by the window",
            "is_selfie": True,
            "location": None,
            "place": "Seoul",
            "wearing": "black thermal leggings",
            "wearing_in_frame": "black thermal leggings",
            "looks": {"black top": None, "tan coat": None, "bedroom": None},
        })
        with patch.object(generator, "_call_operator_llm", return_value=(raw, "m")):
            out = generator.determine_image_scene("morning", build_environment_context(), image_kind="selfie", private_only=True)
        self.assertNotIn("fitted black crop top", out)
        self.assertNotIn("long tan wool coat", out)
        self.assertIn("cream walls and pale wood floor", out)


class ChatTest(unittest.TestCase):
    PHOTO = {"inbound": "a photo of your scarf?", "reply": "here", "when": "2 minutes ago",
             "result": {"success": True, "action_type": "SEND_PRIVATE_PHOTO", "photo_shows": "my red scarf"}}

    def reply(self, drafts, history, checks=(), message="that is not the scarf"):
        channel = SimpleNamespace(history=lambda *a, **k: history, sense_of_him=lambda: {}, why_she_wrote=lambda: "")
        with patch("agent.operator_channel.OperatorChannel", return_value=channel), patch.object(private_writing, "_memories_for", return_value=[]), \
             patch("agent.memory_index.recall_private", return_value=[]), patch.object(generator, "_build_private_system_prompt", return_value="S"), \
             patch.object(generator, "_call_operator_llm", side_effect=[(d, "m") for d in drafts]) as self.asked, \
             patch.object(generator, "_call_llm", side_effect=[(json.dumps({"promises": c}), "m") for c in checks]) as self.checked:
            return generator.generate_operator_reply(message, build_environment_context())[0]

    def test_a_promise_of_a_photo_nobody_is_making_is_written_again(self):
        self.assertEqual(self.reply(["wait, a better one is coming", "oh no, wrong scarf then"], [self.PHOTO], [True]), "oh no, wrong scarf then")

    def test_an_honest_reply_goes_out_and_without_a_recent_photo_nothing_is_checked(self):
        self.assertEqual(self.reply(["oh no, wrong scarf"], [self.PHOTO], [False]), "oh no, wrong scarf")
        self.assertEqual(self.reply(["morning"], [{"inbound": "hi", "reply": "hey"}]), "morning")
        self.checked.assert_not_called()

    def test_she_knows_the_plan_for_a_photo_is_not_what_it_shows(self):
        self.reply(["ok"], [self.PHOTO], [False])
        sent = self.asked.call_args.args[1]
        self.assertNotIn("photo_shows", sent)
        self.assertIn("photo_was_meant_to_show", sent)
        self.assertIn("nobody has looked at the finished picture", self.asked.call_args.args[0])

    def test_words_in_letters_he_never_uses_are_written_again(self):
        self.assertEqual(self.reply(["대구 sat on the 팥죽", "Daegu sat on the porridge"], [{"inbound": "hi", "reply": "hey"}]), "Daegu sat on the porridge")
        self.assertIn("팥죽", self.asked.call_args.args[0])
        self.assertEqual(self.reply(["안녕"], [{"inbound": "안녕", "reply": "hey"}], message="뭐해"), "안녕")


class NicknameTest(unittest.TestCase):
    def test_the_name_he_wants_to_be_called_is_protected_but_not_the_ordinary_word(self):
        names = privacy_guard.his_names("Will do one day, for now call me Flint")
        self.assertEqual(names, {"Flint"})
        self.assertEqual(privacy_guard.his_names("call me later. or call me tomorrow"), set())
        r = privacy_guard.Records()
        r.keep_names(names)
        self.assertEqual(privacy_guard._compare("Flint is finally awake", r), "name")
        self.assertEqual(privacy_guard._compare("reading in the flint", r), "")


if __name__ == "__main__":
    unittest.main()
