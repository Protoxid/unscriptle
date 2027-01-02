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

    def test_private_scene_prompt_allows_raw_throwaway_snaps_without_face_crop_ban(self):
        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-23"})()
        priv_sys, pub_sys, fanvue_sys = [], [], []
        with patch.object(generator, "_call_operator_llm", side_effect=lambda s, *a, **k: (priv_sys.append(s), ("{}", "mock"))[1]):
            generator.determine_image_scene("quick snap", ctx, image_kind="selfie", private_only=True)
        with patch.object(generator, "_call_llm", side_effect=lambda s, *a, **k: (pub_sys.append(s), ("{}", "mock"))[1]):
            generator.determine_image_scene("morning coffee", ctx)
        with patch.object(generator, "_call_llm", side_effect=lambda s, *a, **k: (fanvue_sys.append(s), ("{}", "mock"))[1]):
            generator.determine_image_scene("evening shoot", ctx, allow_adult=True)

        priv_low = priv_sys[0].lower()
        self.assertNotIn("never slice off part of", priv_low)
        for wanted in ("silly", "goofy", "unflattering", "half-face", "0.5x", "motion", "hand-shake", "lopsided", "grainy"):
            self.assertIn(wanted, priv_low)
        # Must remain permission, never a quota/requirement
        self.assertTrue("optional" in priv_low or "never required" in priv_low or "when it fits" in priv_low)
        # Fanvue keeps its polished framing rule; public keeps face-crop guidance
        self.assertIn("never slice off part of", fanvue_sys[0].lower())
        self.assertIn("never slice off part of", pub_sys[0].lower())

    def test_photo_habits_observational_mirror(self):
        import json

        from agent.generator import generator
        from agent.photo_writing import photo_habits
        from agent.runtime import MODE

        self.assertEqual(photo_habits([]), [])
        self.assertEqual(photo_habits(["mirror selfie in bedroom", "mirror selfie in hallway"]), [])
        mixed = ["mirror selfie in bedroom", "coffee cup on table, no people", "close-up of hands on mug"]
        self.assertEqual(photo_habits(mixed), [])

        all_mirror = [
            "mirror selfie in bedroom wearing sweater",
            "mirror selfie in hallway, soft light",
            "mirror photo in bathroom, calm look",
        ]
        mirror_obs = photo_habits(all_mirror)
        self.assertTrue(any("mirror" in o.lower() for o in mirror_obs), mirror_obs)

        # LOOKS suffix must not pollute framing detection
        from agent.visual_identity import LOOKS
        looks_pollution = [
            f"sitting at a cafe table, no people{LOOKS}bedroom: tall mirror by bed",
            f"rain on the bus window, no people{LOOKS}bedroom: tall mirror by bed",
            f"tea mug on oak desk, no people{LOOKS}bedroom: tall mirror by bed",
        ]
        looks_obs = photo_habits(looks_pollution)
        self.assertTrue(any("pov" in o.lower() for o in looks_obs), looks_obs)
        self.assertFalse(any("mirror" in o.lower() for o in looks_obs), looks_obs)

        all_neat = [
            "front-camera selfie, soft smile, tidy bedroom",
            "mirror selfie, warm smile, neat hallway",
            "self-timer photo, calm posed look, clean living room",
        ]
        neat_obs = photo_habits(all_neat)
        self.assertTrue(any("neat" in o.lower() or "flattering" in o.lower() for o in neat_obs), neat_obs)

        # Any rough/raw cue cancels the neat/flattering observation
        with_raw = [
            "front-camera selfie, soft smile, tidy bedroom",
            "mirror selfie, silly goofy face with motion blur in dim room",
            "self-timer photo, calm posed look, clean living room",
        ]
        self.assertFalse(any("neat" in o.lower() or "flattering" in o.lower() for o in photo_habits(with_raw)))

        # Wired into _recent_scene_payload cleanly without leaking private photos to public
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: {}, "season": "winter", "date_display": "2026-12-23"})()
        token = MODE.set("live")
        self.addCleanup(MODE.reset, token)
        public_hist = [
            {"date": "2026-12-20", "shot": "soft_smile", "scene": "front-camera selfie by window, soft smile, tidy room"},
            {"date": "2026-12-21", "shot": "soft_smile", "scene": "front-camera selfie on sofa, warm smile, neat room"},
            {"date": "2026-12-22", "shot": "soft_smile", "scene": "front-camera selfie in kitchen, calm clean look"},
        ]
        seen = []
        with patch.object(generator, "_call_llm", side_effect=lambda s, u, **k: (seen.append((s, u)), ("{}", "mock"))[1]), \
             patch("agent.image_engine._load_visual_history", return_value=public_hist), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[{"result": {"photo_shows": "SECRET mirror blur"}}]):
            generator.determine_image_scene("morning", ctx, private_only=False)
        payload = json.loads(seen[0][1])
        self.assertIn("recent_photo_habits", payload)
        self.assertNotIn("SECRET", json.dumps(payload))
        self.assertIn("recent_photo_habits", seen[0][0])

    def test_review_image_accepts_intentional_raw_snap_traits_and_keeps_defect_checks(self):
        from agent.generator import generator
        with patch.object(generator, "last_scene", {"is_selfie": True, "face_in_photo": True}, create=True), \
             patch("agent.photo_writing._encode_review_image_data_url", return_value="data:"), \
             patch("agent.image_engine.FRONT_PATH") as fp, \
             patch("agent.image_engine.BODY_PATH") as bp, \
             patch("agent.photo_writing.sealed.read", return_value=b"ref"), \
             patch.object(generator, "_call_llm", return_value=('{"approved":true,"alt_text":"goofy close-up"}', "m")) as call:
            fp.exists.return_value = True
            bp.exists.return_value = True
            generator.review_image(b"x", "ugh", "0.5x silly face with motion blur and dim grain, half-face crop")
        system = call.call_args.args[0].lower()
        for accepted in ("silly", "partial", "0.5x", "grain", "motion blur", "intended_scene"):
            self.assertIn(accepted, system)
        for rejected in ("malformed anatomy", "extra phones", "duplicate or cloned people", "garbled text"):
            self.assertIn(rejected, system)

    def test_prompts_photo_module_extracted_cleanly(self):
        from agent.prompts import photo
        self.assertTrue(callable(photo.build_scene_system_prompt))
        self.assertTrue(callable(photo.build_review_system_prompt))
        priv = photo.build_scene_system_prompt(image_kind="selfie", private_only=True, allow_adult=True, age=24)
        self.assertNotIn("never slice off part of", priv.lower())
        rev = photo.build_review_system_prompt(allow_adult=False, headless_closeup=True)
        self.assertIn("headless", rev.lower())

    def test_scene_core_intro_allows_soft_or_motion_blurred_backgrounds(self):
        from agent.prompts.photo import SCENE_CORE_INTRO
        intro = SCENE_CORE_INTRO.lower()
        self.assertNotIn("sharp and in focus", intro)
        self.assertIn("naturally soft/motion-blurred", intro)
        self.assertIn("sharp by default", intro)


if __name__ == "__main__":
    unittest.main()
