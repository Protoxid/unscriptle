"""How a photo is planned: phone light and framing, her things looking the same each time, close-ups without her face."""

import unittest
from unittest.mock import patch


class TestCloseUps(unittest.TestCase):
    def test_scene_planner_names_the_place_and_does_not_furnish_it(self):
        from agent.generator import generator
        captured = []
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-22"})()
        with patch.object(
            generator,
            "_call_llm",
            side_effect=lambda system, *a, **k: (captured.append(system), ("{}", "mock"))[1],
        ):
            generator.determine_image_scene("morning coffee", ctx)
        sys_prompt = captured[0].lower()
        for wanted in (
            "ordinary uncurated background details",
            "where the light comes from",
            "off-center",
            "seldom centred, level, tidy or well lit",
            "avoid ai photography buzzwords",
            "mirror or reflection",
        ):
            self.assertIn(wanted, sys_prompt)

    def test_scene_planner_leaves_hair_and_body_alone_unless_hairstyle_chosen(self):
        from agent.generator import generator
        captured = []
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-18"})()
        with patch.object(
            generator,
            "_call_operator_llm",
            side_effect=lambda system, *a, **k: (captured.append(system), ("{}", "mock"))[1],
        ):
            generator.determine_image_scene("mirror selfie", ctx, image_kind="selfie", private_only=True)
        self.assertEqual(len(captured), 1)
        sys_prompt = captured[0].lower()
        self.assertNotIn("what you wear, your hair", sys_prompt)
        self.assertIn("do not describe your body proportions", sys_prompt)
        self.assertIn("only mention a hairstyle if you specifically want one", sys_prompt)

    def test_her_things_keep_the_look_she_gave_them_and_her_face_can_stay_out(self):
        import json
        import re

        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-21"})()
        reply = json.dumps({
            "description": "close-up of my hands around a mug, Daegu my small orange tabby cat asleep beside it",
            "is_selfie": True, "location": None, "place": "Seongsu-dong, Seoul", "expression": "soft smile",
            "face_in_photo": False, "looks": {"Daegu": "small orange tabby cat with a white chest"},
        })
        with patch.object(generator, "_call_operator_llm", return_value=(reply, "mock")) as llm, \
             patch("agent.life.LifeJournal.format_details", return_value=["Daegu: my cat."]) as details, \
             patch("agent.life.LifeJournal.change_life", return_value=True) as remember:
            generator.determine_image_scene("my hands", ctx, image_kind="selfie", private_only=True)
        system, payload = llm.call_args.args[0], json.loads(llm.call_args.args[1])
        # Naming a pet in the rules put her cat in every photo.
        self.assertIsNone(re.search(r"(?i)\bpets?\b", system))
        self.assertEqual(payload["her_life"], ["Daegu: my cat."])
        details.assert_called_with(include_private=True)
        self.assertFalse(generator.last_scene["face_in_photo"])
        self.assertIsNone(generator.last_scene["expression"])
        remember.assert_called_once()
        self.assertIn("Daegu", remember.call_args.args[1])
        self.assertEqual(remember.call_args.args[2], "small orange tabby cat with a white chest")
        self.assertTrue(remember.call_args.kwargs["private"])

    def test_public_photos_see_and_keep_only_public_life(self):
        import json

        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-21"})()
        reply = json.dumps({"description": "my cat asleep on the windowsill, no people", "is_selfie": False,
                            "location": None, "place": "Seoul", "looks": {"Daegu": "small orange tabby cat"}})
        with patch.object(generator, "_call_llm", return_value=(reply, "mock")), \
             patch("agent.life.LifeJournal.format_details", return_value=[]) as details, \
             patch("agent.life.LifeJournal.change_life", return_value=True) as remember:
            generator.determine_image_scene("cat nap", ctx)
        details.assert_called_with(include_private=False)
        self.assertFalse(remember.call_args.kwargs["private"])
        self.assertTrue(generator.last_scene["face_in_photo"])

    def test_scene_planner_infers_no_face_when_omitted_on_body_closeup(self):
        import json

        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-22"})()
        belly = json.dumps({
            "description": "bare belly and waist in grey shorts with t-shirt lifted up",
            "taken": "close-up phone photo looking down at her midriff",
            "is_selfie": True, "location": None, "place": "Seoul", "expression": "soft smile",
        })
        with patch.object(generator, "_call_operator_llm", return_value=(belly, "mock")):
            generator.determine_image_scene("belly closeup", ctx, image_kind="selfie", private_only=True)
        self.assertFalse(generator.last_scene["face_in_photo"])
        self.assertIsNone(generator.last_scene["expression"])

        bust = json.dumps({
            "description": "hands close-up around a white mug",
            "taken": "tight shot tilted slightly down",
            "is_selfie": True, "location": None, "place": "Seoul", "expression": "soft smile",
        })
        with patch.object(generator, "_call_operator_llm", return_value=(bust, "mock")):
            generator.determine_image_scene("hands closeup", ctx, image_kind="selfie", private_only=True)
        self.assertFalse(generator.last_scene["face_in_photo"])
        self.assertIsNone(generator.last_scene["expression"])

        normal = json.dumps({
            "description": "sitting by the window in a cream sweater",
            "taken": "front-camera selfie at arm's length looking at the lens",
            "is_selfie": True, "location": None, "place": "Seoul", "expression": "calm look",
        })
        with patch.object(generator, "_call_operator_llm", return_value=(normal, "mock")):
            generator.determine_image_scene("window selfie", ctx, image_kind="selfie", private_only=True)
        self.assertTrue(generator.last_scene["face_in_photo"])
        self.assertEqual(generator.last_scene["expression"], "calm look")

    def test_private_scene_prompt_removes_no_justified_escape_hatch_and_adds_self_timer(self):
        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-22"})()
        priv_sys, pub_sys = [], []
        with patch.object(generator, "_call_operator_llm", side_effect=lambda s, *a, **k: (priv_sys.append(s), ("{}", "mock"))[1]):
            generator.determine_image_scene("hands closeup", ctx, image_kind="selfie", private_only=True)
        with patch.object(generator, "_call_llm", side_effect=lambda s, *a, **k: (pub_sys.append(s), ("{}", "mock"))[1]):
            generator.determine_image_scene("morning coffee", ctx)
        self.assertNotIn("no justified image exists", priv_sys[0])
        self.assertIn("or {} only for the cases listed above", priv_sys[0])
        self.assertIn("self-timer", priv_sys[0])
        self.assertIn("no justified image exists", pub_sys[0])

    def test_scene_planner_coerces_headless_body_closeup_and_logs_safe_error_codes(self):
        import json

        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-22"})()

        # Model read "do not call it a selfie" and returned is_selfie=False alongside face_in_photo=False
        headless = json.dumps({
            "description": "bare belly close-up in grey shorts",
            "is_selfie": False, "face_in_photo": False, "place": "Seoul",
        })
        with patch.object(generator, "_call_operator_llm", return_value=(headless, "mock")):
            out = generator.determine_image_scene("belly closeup", ctx, image_kind="selfie", private_only=True)
        self.assertIn("bare belly close-up", out)
        self.assertTrue(generator.last_scene["is_selfie"])
        self.assertFalse(generator.last_scene["face_in_photo"])
        self.assertEqual(generator.last_scene_error, "")

        # True POV ("no people") still rejected for image_kind="selfie"
        pov = json.dumps({
            "description": "coffee cup, no people",
            "is_selfie": False, "face_in_photo": False, "place": "Seoul",
        })
        with patch.object(generator, "_call_operator_llm", return_value=(pov, "mock")):
            self.assertEqual(generator.determine_image_scene("coffee", ctx, image_kind="selfie", private_only=True), "")
        self.assertEqual(generator.last_scene_error, "is_selfie_mismatch")

        # Empty JSON and non-JSON refusal record fixed category codes only
        with patch.object(generator, "_call_operator_llm", return_value=("{}", "mock")):
            self.assertEqual(generator.determine_image_scene("x", ctx, image_kind="selfie", private_only=True), "")
        self.assertEqual(generator.last_scene_error, "empty_json")

        with patch.object(generator, "_call_operator_llm", return_value=("Sorry, I cannot help with that.", "mock")):
            self.assertEqual(generator.determine_image_scene("x", ctx, image_kind="selfie", private_only=True), "")
        self.assertEqual(generator.last_scene_error, "parse_error")

    def test_llm_face_in_photo_true_is_overridden_on_body_closeup(self):
        import json

        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-23"})()
        cases = [
            {
                "description": "close-up of breasts and collarbone in black lace bra",
                "taken": "tight shot from above",
                "is_selfie": True,
                "face_in_photo": True,
                "expression": "soft smile",
                "place": "Seoul",
            },
            {
                "description": "tight shot of bare thighs on the bed",
                "taken": "looking down at legs",
                "is_selfie": True,
                "face_in_photo": True,
                "expression": "playful smirk",
                "place": "Seoul",
            },
        ]
        for payload in cases:
            with self.subTest(desc=payload["description"]):
                with patch.object(generator, "_call_operator_llm", return_value=(json.dumps(payload), "mock")):
                    generator.determine_image_scene("closeup", ctx, image_kind="selfie", private_only=True)
                self.assertFalse(generator.last_scene["face_in_photo"])
                self.assertIsNone(generator.last_scene["expression"])

    def test_negated_face_wording_does_not_keep_face(self):
        import json

        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-23"})()
        reply = json.dumps({
            "description": "bare waist and hips",
            "taken": "cropped tightly so her face is out of frame",
            "is_selfie": True,
            "expression": "calm look",
            "place": "Seoul",
        })
        with patch.object(generator, "_call_operator_llm", return_value=(reply, "mock")):
            generator.determine_image_scene("waist", ctx, image_kind="selfie", private_only=True)
        self.assertFalse(generator.last_scene["face_in_photo"])
        self.assertIsNone(generator.last_scene["expression"])

    def test_closeup_cue_in_request_forces_no_face(self):
        import json

        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-23"})()
        reply = json.dumps({
            "description": "wool socks resting on the rug",
            "taken": "phone pointed down",
            "is_selfie": True,
            "expression": "soft smile",
            "place": "Seoul",
        })
        with patch.object(generator, "_call_operator_llm", return_value=(reply, "mock")):
            generator.determine_image_scene("close-up of your feet in wool socks", ctx, image_kind="selfie", private_only=True)
        self.assertFalse(generator.last_scene["face_in_photo"])
        self.assertIsNone(generator.last_scene["expression"])

    def test_coerces_is_selfie_false_on_body_closeup_even_without_face_flag(self):
        import json

        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-23"})()
        reply = json.dumps({
            "description": "close-up of bare hips on sheets",
            "is_selfie": False,
            "place": "Seoul",
        })
        with patch.object(generator, "_call_operator_llm", return_value=(reply, "mock")):
            out = generator.determine_image_scene("hips closeup", ctx, image_kind="selfie", private_only=True)
        self.assertIn("bare hips", out)
        self.assertTrue(generator.last_scene["is_selfie"])
        self.assertFalse(generator.last_scene["face_in_photo"])
        self.assertEqual(generator.last_scene_error, "")

    def test_engine_backstop_drops_portraits_on_body_closeup(self):
        from agent import image_engine as images
        from agent.config import config
        from agent.runtime import execution_mode

        engine = images.ImageEngine(api_key="dummy")
        with execution_mode("live"), \
             patch.object(images, "get_or_upload_reference", side_effect=lambda path, key: "https://x/" + path.name), \
             patch.object(engine, "_submit_and_poll_task", return_value=(None, "p", "x")) as task:
            engine.generate_image("close-up of her waist and hips", is_selfie=True, dry_run=False, record_history=False)
        payload = task.call_args.args[0]
        self.assertEqual(payload["input"]["input_urls"], ["https://x/body.png"])
        self.assertEqual(payload["model"], config.kie_image_model)
        self.assertIn("no face", payload["input"]["prompt"].lower())
        self.assertIn("no head", payload["input"]["prompt"].lower())

    def test_review_image_rejects_visible_face_on_headless_closeup(self):
        from agent.generator import generator
        with patch.object(generator, "last_scene", {"is_selfie": True, "face_in_photo": False}, create=True), \
             patch("agent.photo_writing._encode_review_image_data_url", return_value="data:"), \
             patch.object(generator, "_call_llm", return_value=('{"approved":true,"alt_text":"waist"}', "m")) as call:
            generator.review_image(b"x", "waist", "close-up of waist")
        system = call.call_args.args[0].lower()
        self.assertIn("headless", system)
        self.assertIn("face or head", system)

    def test_scene_planner_stores_grounded_light_and_strips_buzzwords(self):
        import json

        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-23"})()
        reply = json.dumps({
            "description": "sitting by a window in a wool sweater",
            "is_selfie": True,
            "place": "Seoul",
            "light": "cinematic dim warm room light from the hallway",
        })
        with patch.object(generator, "_call_operator_llm", return_value=(reply, "mock")):
            generator.determine_image_scene("window", ctx, image_kind="selfie", private_only=True)
        self.assertEqual(generator.last_scene["light"], "dim warm room light from the hallway")

    def test_review_image_rejects_plastic_skin_and_ai_artifacts(self):
        from agent.generator import generator
        with patch.object(generator, "last_scene", {"is_selfie": True, "face_in_photo": True}, create=True), \
             patch("agent.photo_writing._encode_review_image_data_url", return_value="data:"), \
             patch("agent.image_engine.FRONT_PATH") as fp, \
             patch("agent.image_engine.BODY_PATH") as bp, \
             patch("agent.photo_writing.sealed.read", return_value=b"ref"), \
             patch.object(generator, "_call_llm", return_value=('{"approved":true,"alt_text":"cafe"}', "m")) as call:
            fp.exists.return_value = True
            bp.exists.return_value = True
            generator.review_image(b"x", "cafe", "sitting at a cafe")
        system = call.call_args.args[0].lower()
        for wanted in (
            "plastic, waxy, or airbrushed ai skin",
            "extra phones or detached limbs",
            "ai artifacts",
            "artificial studio or rim lighting",
            "cinematic color grading",
            "fake dslr background blur",
            "impossible mirror reflections",
            "glossy cgi sheen",
        ):
            self.assertIn(wanted, system)

    def test_scene_planner_teaches_asymmetry_real_selfie_physics_and_lower_clothing(self):
        from agent.generator import generator
        captured = []
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-23"})()
        with patch.object(
            generator,
            "_call_operator_llm",
            side_effect=lambda system, *a, **k: (captured.append(system), ("{}", "mock"))[1],
        ):
            generator.determine_image_scene("mirror selfie", ctx, image_kind="selfie", private_only=True)
        sys_prompt = captured[0].lower()
        for wanted in (
            "asymmetrical",
            "tilted",
            "top-down pov looking downward",
            "never shot from the feet looking up",
            "crooked off-center mirror",
            "hips, lower torso, or legs",
        ):
            self.assertIn(wanted, sys_prompt)
        self.assertTrue("sideways" in sys_prompt or "three-quarter" in sys_prompt)
        self.assertIn("phone visible in the mirror", sys_prompt)

    def test_review_image_rejects_cloned_people_and_watermarks(self):
        from agent.generator import generator
        with patch.object(generator, "last_scene", {"is_selfie": True, "face_in_photo": True}, create=True), \
             patch("agent.photo_writing._encode_review_image_data_url", return_value="data:"), \
             patch("agent.image_engine.FRONT_PATH") as fp, \
             patch("agent.image_engine.BODY_PATH") as bp, \
             patch("agent.photo_writing.sealed.read", return_value=b"ref"), \
             patch.object(generator, "_call_llm", return_value=('{"approved":true,"alt_text":"cafe"}', "m")) as call:
            fp.exists.return_value = True
            bp.exists.return_value = True
            generator.review_image(b"x", "cafe", "sitting at a cafe")
        system = call.call_args.args[0].lower()
        self.assertIn("duplicate or cloned people in a solo photo", system)
        self.assertIn("accidental text watermarks or handles", system)
        self.assertIn("rigid dead-center catalog symmetry or wrong-way perspective on body-part close-ups", system)


if __name__ == "__main__":
    unittest.main()
