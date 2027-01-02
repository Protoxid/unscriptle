"""
tests/test_image_engine.py — Unit tests for Visual Identity & Image Generation.
"""

import json
import unittest

from agent.image_engine import ImageEngine
from agent.visual_identity import build_image_prompt, place_setting


class TestImageEngine(unittest.TestCase):
    def test_visual_identity_prompt_construction(self):
        scene = "sitting at a quiet corner table in a Seongsu cafe, grey wool coat"
        prompt = build_image_prompt(scene_description=scene, mood="quiet morning")

        # Prompt should be a natural phone snapshot including scene, mood, and setting
        self.assertIn("Mira", prompt)
        self.assertIn(scene, prompt)
        self.assertIn("quiet morning", prompt)
        self.assertIn("deep focus with sharp background", prompt)
        self.assertNotIn("iPhone 15 Pro Max", prompt)
        self.assertNotIn("f/1.78", prompt)
        self.assertNotIn("35mm", prompt)
        self.assertNotRegex(prompt, r"(?i)\braw\b")
        setting = place_setting()
        self.assertTrue(prompt.endswith(setting))

        # Environmental POV prompt check
        pov_prompt = build_image_prompt("Seongsu-dong red brick street corner at golden hour dusk in autumn", is_selfie=False)
        self.assertIn("Phone photo of", pov_prompt)
        self.assertIn("Seongsu-dong red brick street corner", pov_prompt)
        self.assertNotIn("Mira", pov_prompt)
        self.assertTrue(pov_prompt.endswith(setting))

    def test_every_prompt_variant_names_its_place(self):
        from unittest.mock import patch

        from agent.memory_store import memory_store
        for is_selfie in (True, False):
            for location_ref in (True, False):
                # Blank slate (no home chosen yet): clean setting line without empty "Setting: ."
                blank = build_image_prompt("a bowl of rice on a small table", is_selfie=is_selfie, location_ref=location_ref)
                self.assertNotIn("Setting: .", blank)
                self.assertIn("Natural local details", blank)
                # Chosen home is anchored automatically when place is omitted
                with patch.object(memory_store, "home_place", return_value="Yeonnam-dong, Seoul"):
                    home = build_image_prompt("a bowl of rice on a small table", is_selfie=is_selfie, location_ref=location_ref)
                    self.assertIn("Setting: Yeonnam-dong, Seoul", home)
                    away = build_image_prompt("a bowl of rice on a small table", is_selfie=is_selfie, location_ref=location_ref,
                                              place="Haeundae, Busan, South Korea")
                    self.assertIn("Setting: Haeundae, Busan, South Korea", away)
                    self.assertNotIn("Yeonnam-dong, Seoul", away)
                    self.assertIn("Natural local details", away)
                    self.assertIn("no brand logos", away.lower())
                    self.assertIn("place-name signs", away)
                    self.assertLess(len(place_setting()), 120)
                    self.assertLess(len(place_setting("Seongsu-dong, Seoul")), 120)

    def test_scene_planner_requests_simple_unlabeled_prompts_and_caps_length(self):
        from unittest.mock import patch

        from agent.context_engine import build_environment_context
        from agent.generator import generator

        long_desc = ("a kimchi jar on a wooden table in a cafe, warm evening light, no people. " * 10).strip()
        reply = json.dumps({"description": long_desc, "is_selfie": False, "location": None, "place": "Seongsu-dong, Seoul, South Korea"})
        with patch.object(generator, "_call_llm", return_value=(reply, "mock")) as mock_llm, \
             patch("agent.image_engine.available_locations", return_value=[]), \
             patch("agent.life.LifeJournal.snapshot", return_value={}):
            scene = generator.determine_image_scene("kimchi stew for dinner", build_environment_context())

        sys_prompt = mock_llm.call_args.args[0]
        self.assertIn("about to snap a photo on your phone", sys_prompt)
        self.assertIn("No real brand or shop names", sys_prompt)
        # The image model knows nothing of her life: a pet's name alone drew a dog for her cat.
        self.assertIn("knows nothing about your life", sys_prompt)
        self.assertLessEqual(len(scene), 400)
        self.assertFalse(scene.endswith("kitch"))

    def test_scene_place_is_kept_and_bounded(self):
        from unittest.mock import patch

        from agent.context_engine import build_environment_context
        from agent.generator import generator
        reply = '{"description":"a beach boardwalk, no people","is_selfie":false,"location":null,"place":"Haeundae, Busan, South Korea"}'
        with patch.object(generator, "_call_llm", return_value=(reply, "mock")), \
             patch("agent.life.LifeJournal.snapshot", return_value={}):
            generator.determine_image_scene("visiting mom in busan", build_environment_context())
        self.assertEqual(generator.last_scene["place"], "Haeundae, Busan, South Korea")

    def test_image_engine_auto_detect_pov_vs_selfie(self):
        engine = ImageEngine(api_key="test_key")
        # POV shot with stray cat or no people
        _, prompt_cat, _ = engine.generate_image(
            scene_description="candid 35mm point-of-view photograph of a calm stray calico cat curled up on a parked scooter in Seongsu alley, no people",
            dry_run=True,
        )
        self.assertIn("deep focus with sharp background", prompt_cat)
        self.assertNotIn("smartphone selfie", prompt_cat)
        self.assertNotIn("35mm", prompt_cat)
        self.assertNotRegex(prompt_cat, r"(?i)\braw\b")

        # Handheld selfie
        _, prompt_selfie, _ = engine.generate_image(
            scene_description="authentic handheld front-camera outdoor morning selfie walking along Seongsu red-brick sidewalk",
            dry_run=True,
        )
        self.assertIn("selfie Mira took", prompt_selfie)
        self.assertNotIn("careless crop", prompt_selfie)
        self.assertNotIn("flyaway hair", prompt_selfie)


class TestPhoneSnapshots(unittest.TestCase):
    def test_everyday_photos_are_phone_snapshots_not_portraits(self):
        selfie = build_image_prompt("on the bus home", is_selfie=True)
        for wanted in (
            "on the bus home",
            "deep focus with sharp background",
            "natural ambient light and true-to-life color",
            "subtle phone grain",
            "unedited",
            "Natural skin with real pores and subtle tone variation",
            "not their clothes, light, pose or backdrop",
            "One person only.",
            "no readable text",
            "watermarks",
            "exact face",
        ):
            self.assertIn(wanted, selfie)
        self.assertNotIn("iPhone 15 Pro Max", selfie)
        self.assertNotIn("f/1.78", selfie)
        self.assertNotIn("35mm", selfie.lower())
        self.assertNotIn("straight", selfie.lower())
        self.assertNotRegex(selfie, r"(?i)\braw\b")
        view = build_image_prompt("a wet street", is_selfie=False)
        for wanted in (
            "no people",
            "deep focus with sharp background",
            "natural ambient light and true-to-life color",
            "subtle phone grain",
            "unedited",
            "no readable text",
            "watermarks",
        ):
            self.assertIn(wanted, view)
        self.assertNotIn("One person only.", view)
        self.assertNotIn("skin", view.lower())
        self.assertNotRegex(view, r"(?i)\braw\b")
        closeup = build_image_prompt("hands around a mug", is_selfie=True, face_in_photo=False)
        self.assertIn("no face and no head in frame", closeup)
        self.assertIn("new candid smartphone photo", closeup)
        dedup_cu = build_image_prompt("close-up of hands around a mug", is_selfie=True, face_in_photo=False)
        self.assertNotIn("phone photo of close-up of", dedup_cu.lower())
        self.assertIn("phone photo of hands around a mug", dedup_cu.lower())

    def test_a_photo_of_herself_is_what_the_phone_saw_not_her_taking_it(self):
        # "Held at arm's length" was drawn by Seedream as someone else's photo of her holding up a phone, across the room.
        from agent.visual_identity import LOOKS, _without_phone
        room = LOOKS + "bedroom: a tall mirror by the bed, a phone on the shelf"
        for scene, start in (("Held at arm's length, curled up in the duvet", "Front-camera phone selfie Mira took at arm's length, natural close perspective."),
                             ("Held low and tilted, on the bed" + room, "Front-camera phone selfie Mira took at arm's length, natural close perspective."),
                             ("Propped on the shelf, whole outfit", "Self-timer phone photo Mira took with her phone resting nearby, natural room perspective."),
                             ("Phone on the desk, whole outfit", "Self-timer phone photo Mira took with her phone resting nearby, natural room perspective."),
                             ("mirror selfie, phone at chest height" + room, "Mirror selfie Mira took holding her phone in front of her in an ordinary mirror.")):
            prompt = build_image_prompt(scene, is_selfie=True)
            self.assertTrue(prompt.startswith(start), prompt[:120])  # after the description it was ignored
            self.assertNotIn("no phone visible", prompt)
            self.assertNotIn("one arm extending", prompt)
        self.assertNotIn("holding her phone", _without_phone("smiling holding her phone at the cafe"))
        self.assertIn("holding her phone", build_image_prompt("mirror selfie holding her phone in front of the mirror", is_selfie=True))
        self.assertNotIn("phone visible", build_image_prompt("a wet street", is_selfie=False))

    def test_the_finish_of_the_portraits_is_not_copied(self):
        prompt = build_image_prompt("Held at arm's length, on the bed", is_selfie=True)
        for studio in ("light", "clothes", "backdrop", "pose"):
            self.assertIn(studio, prompt[prompt.index("from the portraits only, not their"):])

    def test_every_photo_of_her_keeps_her_exact_face_and_body_proportions(self):
        # Full-frame mirror/set-down photos include body proportions; handheld chest-up selfies omit them so they stay close-up.
        self.assertIn("Match her exact face and hair colour from the portraits only", build_image_prompt("Held at arm's length, on the bed", is_selfie=True))
        self.assertNotIn("body proportions", build_image_prompt("Held at arm's length, on the bed", is_selfie=True))
        for scene in ("Propped on the shelf, whole outfit", "mirror selfie, whole outfit"):
            self.assertIn("Match her exact face, body proportions and hair colour from the portraits only", build_image_prompt(scene, is_selfie=True), scene)
        self.assertNotIn("proportions", build_image_prompt("a wet street", is_selfie=False))

    def test_the_prompt_stays_short(self):
        # Keep prompts focused so extra rules do not drown out the scene.
        self.assertLess(len(build_image_prompt("French bakery", is_selfie=True)), 650)
        self.assertLess(len(build_image_prompt("French bakery", is_selfie=False)), 380)
        self.assertEqual(build_image_prompt("French bakery, no people", is_selfie=False).lower().count("no people"), 1)
        self.assertNotIn("  ", build_image_prompt("French bakery, no people", is_selfie=False))

    def test_engine_asks_for_a_snapshot(self):
        _, prompt, _ = ImageEngine(api_key="k").generate_image("on the bus home", is_selfie=True, dry_run=True)
        self.assertIn("deep focus with sharp background", prompt)

    def test_every_picture_is_a_phone_photo_but_its_framing_is_the_scenes_own(self):
        for prompt, is_selfie, _face_in_photo in (
            (build_image_prompt("on the bus home", is_selfie=True), True, True),
            (build_image_prompt("a wet street", is_selfie=False), False, False),
            (build_image_prompt("hands around a mug", is_selfie=True, face_in_photo=False), True, False),
        ):
            self.assertIn("deep focus with sharp background", prompt)
            self.assertIn("natural ambient light and true-to-life color", prompt)
            self.assertNotRegex(prompt, r"(?i)\braw\b")
            if is_selfie:
                self.assertIn("Natural skin with real pores and subtle tone variation.", prompt)
            else:
                self.assertNotIn("skin", prompt.lower())

    def test_ai_buzzwords_stripped_from_scene_before_image_generation(self):
        scene = (
            "photorealistic cinematic 8k bokeh dslr raw photo shallow depth of field "
            "studio lighting golden hour flawless skin 35mm sitting at a cafe"
        )
        prompt = build_image_prompt(scene, is_selfie=True)
        scene_part = prompt.split("Candid smartphone photo")[0]
        self.assertIn("sitting at a cafe", scene_part)
        for bad in (
            "photorealistic", "cinematic", "8k", "bokeh", "dslr", "raw photo",
            "shallow depth of field", "studio lighting", "golden hour", "flawless skin", "35mm",
        ):
            self.assertNotIn(bad, scene_part.lower())
        self.assertNotRegex(prompt, r"(?i)\braw\b")
        self.assertNotIn("  ", prompt)

    def test_scene_light_reaches_prompt_and_replaces_generic_ambient_light(self):
        lit_prompt = build_image_prompt("sitting by the window", is_selfie=True, light="flat grey daylight from the window")
        self.assertIn("lit by flat grey daylight from the window", lit_prompt.lower())

        default_prompt = build_image_prompt("sitting by the window", is_selfie=True)
        self.assertIn("natural ambient light", default_prompt.lower())
        self.assertNotIn("lit by ", default_prompt.lower())

        _, eng_prompt, _ = ImageEngine(api_key="k").generate_image(
            "sitting by the window",
            is_selfie=True,
            light="dim warm overhead ceiling light",
            dry_run=True,
        )
        self.assertIn("lit by dim warm overhead ceiling light", eng_prompt.lower())

    def test_mirror_body_closeup_keeps_phone_and_adds_asymmetrical_framing(self):
        mirror_cu = build_image_prompt(
            "mirror close-up holding her phone, waist and white lace bra",
            is_selfie=True,
            face_in_photo=False,
        )
        low_mirror = mirror_cu.lower()
        self.assertIn("holding her phone", low_mirror)
        self.assertIn("asymmetrical", low_mirror)
        self.assertIn("no face and no head in frame", low_mirror)
        self.assertNotIn("selfie", low_mirror)

        plain_cu = build_image_prompt(
            "waist and hips holding her phone",
            is_selfie=True,
            face_in_photo=False,
        )
        low_plain = plain_cu.lower()
        self.assertNotIn("holding her phone", low_plain)
        self.assertIn("crooked off-center asymmetrical framing", low_plain)

        bus = build_image_prompt("on the bus home", is_selfie=True)
        self.assertIn("imperfect off-center tilt", bus.lower())
        self.assertLess(len(build_image_prompt("French bakery", is_selfie=True)), 650)
        self.assertLess(len(build_image_prompt("French bakery", is_selfie=False)), 380)


if __name__ == "__main__":
    unittest.main()


class TestExpressionFollowsFeelings(unittest.TestCase):
    def test_unsmiling_moods_never_get_a_smiling_reference(self):
        import random

        from agent.visual_identity import shot_for_expression
        for expression in ("red-rimmed eyes, no smile", "not smiling, jaw tight", "sulky pout", "tired blank look"):
            for seed in range(15):
                shot = shot_for_expression(expression, rng=random.Random(seed))
                self.assertIn(shot.key, ("glance_away", "three_quarter_left", "three_quarter_right"), expression)
                self.assertEqual(shot.expression, expression)

    def test_smiling_mood_gets_a_smiling_reference(self):
        import random

        from agent.visual_identity import shot_for_expression
        shot = shot_for_expression("a wide grin", rng=random.Random(0))
        self.assertEqual(shot.key, "bright_smile")

    def test_expression_reaches_the_prompt(self):
        from agent.image_engine import ImageEngine
        engine = ImageEngine(api_key="k")
        shot, _ = engine._pick_look("selfie in the kitchen", "red-rimmed eyes, no smile")
        self.assertEqual(shot.expression, "red-rimmed eyes, no smile")
        shot, _ = engine._pick_look("selfie in the kitchen", None)
        self.assertNotEqual(shot.expression, "red-rimmed eyes, no smile")


class TestSelfieVariety(unittest.TestCase):
    def test_shot_variants_have_reference_files(self):
        import pathlib
        import tempfile
        from unittest.mock import patch

        from agent import image_engine
        from agent.visual_identity import SHOT_VARIANTS
        # Verify variant references map cleanly to flat portrait PNGs (and work with local checkouts when present).
        with tempfile.TemporaryDirectory() as tmp:
            pdir = pathlib.Path(tmp)
            for v in SHOT_VARIANTS:
                self.assertNotIn("/", v.reference)
                (pdir / v.reference).write_bytes(b"png")
            with patch.object(image_engine, "PORTRAITS_DIR", pdir):
                for v in SHOT_VARIANTS:
                    self.assertTrue((image_engine.PORTRAITS_DIR / v.reference).exists(), v.reference)
        present = [v.reference for v in SHOT_VARIANTS if (image_engine.PORTRAITS_DIR / v.reference).exists()]
        if present:
            for name in present:
                self.assertTrue((image_engine.PORTRAITS_DIR / name).is_file(), name)

    def test_looks_formatted_naturally_in_kie_prompts(self):
        from agent.visual_identity import LOOKS
        scene = "sitting on a sofa" + LOOKS + "clothes, as far as the frame shows them: olive hoodie; mug: chipped white ceramic"
        out = build_image_prompt(scene, is_selfie=True)
        low = out.lower()
        self.assertNotIn("what things in the picture look like", low)
        self.assertNotIn("clothes, as far as the frame shows them", low)
        self.assertIn("wearing olive hoodie", low)
        self.assertIn("mug, chipped white ceramic", low)

    def test_missing_variant_photo_falls_back_to_a1_and_c5(self):
        from unittest.mock import patch

        from agent.visual_identity import SHOT_VARIANTS
        engine = ImageEngine(api_key="k")
        with patch("agent.image_engine.get_or_upload_reference", side_effect=["a1", "c5", None]):
            self.assertEqual(engine._identity_reference_urls(SHOT_VARIANTS[0]), ["a1", "c5"])

    def test_expression_picks_matching_reference_and_avoids_repeats(self):
        import random

        from agent.visual_identity import SHOT_VARIANTS, shot_for_expression
        self.assertEqual(shot_for_expression("laughing at the cafe", rng=random.Random(1)).key, "tilted_smile")
        keys = {shot_for_expression("calm", avoid=("glance_away",), rng=random.Random(i)).key for i in range(40)}
        self.assertNotIn("glance_away", keys)
        self.assertGreater(len(keys), 1)
        self.assertEqual(len({v.key for v in SHOT_VARIANTS}), len(SHOT_VARIANTS))

    def test_engine_varies_references_and_imposes_no_preset_look(self):
        engine = ImageEngine(api_key="k")
        picks = [engine._pick_look("selfie at home") for _ in range(4)]
        looks = [shot.key for shot, _ in picks]
        for a, b in zip(looks, looks[1:], strict=False):
            self.assertNotEqual(a, b)
        for shot, hair in picks:
            self.assertEqual((shot.expression, shot.angle, hair), ("", "", None))
        shot, _ = engine._pick_look("selfie at home", "red-rimmed eyes, no smile")
        self.assertEqual(shot.expression, "red-rimmed eyes, no smile")
        self.assertIn(shot.key, ("glance_away", "three_quarter_left", "three_quarter_right"))  # an unsmiling reference

    def test_prompt_carries_look_and_identity_only_instruction(self):
        from agent.visual_identity import SHOT_VARIANTS
        prompt = build_image_prompt("mirror selfie after class", shot=SHOT_VARIANTS[0], hair="hair in a loose low ponytail")
        self.assertIn(SHOT_VARIANTS[0].expression, prompt)
        self.assertIn("loose low ponytail", prompt)
        self.assertIn("not their clothes", prompt)
        pov = build_image_prompt("iced coffee on a table", is_selfie=False, shot=SHOT_VARIANTS[0])
        self.assertNotIn("Expression:", pov)


