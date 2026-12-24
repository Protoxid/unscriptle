"""Weather, clock, settings, sources, photos and private calls: what she is told is right, and private stays private."""
import datetime as dt
import json
import os
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent import context_engine
from agent.generator import generator
from agent.runtime import execution_mode

PLACE = {"query": "Busan", "name": "Busan", "country_code": "KR", "lat": 35.1, "lon": 129.0, "timezone": "Asia/Seoul",
         "utc_offset_seconds": 32400}


def answer(payload):
    response = MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__.return_value = response
    return response


class CacheCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        for name in ("WEATHER_CACHE_FILE", "LOCATION_CACHE_FILE"):
            patcher = patch.object(context_engine, name, self.root / name)
            patcher.start()
            self.addCleanup(patcher.stop)


class TestWeather(CacheCase):
    def weather(self, code, **current):
        now = {"temperature_2m": 1.0, "wind_speed_10m": 5.0, **({} if code is None else {"weather_code": code}), **current}
        with patch.object(context_engine, "_is_offline_or_test", return_value=False), \
                patch("agent.context_engine.urllib.request.urlopen", side_effect=lambda *a, **k: answer({"current": now})):
            return context_engine.fetch_weather("Busan", location_info=PLACE)

    def test_snow_showers_are_snow(self):
        found = self.weather(86)
        self.assertTrue(found.is_snowing)
        self.assertIn("snow", found.description)

    def test_freezing_rain_and_hail_are_rain(self):
        for code in (67, 99):
            self.assertTrue(self.weather(code).is_raining, code)

    def test_an_unknown_code_is_never_called_clear(self):
        for code in (42, None):
            self.assertNotIn("clear", self.weather(code).summary())

    def test_no_temperature_means_no_weather(self):
        self.assertEqual(self.weather(0, temperature_2m=None).description, "unavailable")


class TestClock(CacheCase):
    def test_an_old_known_place_keeps_its_clock_when_the_lookup_fails(self):
        long_ago = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=30)).isoformat()
        context_engine.LOCATION_CACHE_FILE.write_text(json.dumps({"busan": {**PLACE, "cached_at": long_ago}}), encoding="utf-8")
        with patch.object(context_engine, "_is_offline_or_test", return_value=False), \
                patch("agent.context_engine.urllib.request.urlopen", side_effect=OSError("down")):
            self.assertEqual(context_engine.resolve_location("Busan")["timezone"], "Asia/Seoul")


class TestSettings(unittest.TestCase):
    def test_an_empty_switch_means_the_default(self):
        from agent.config import AgentConfig
        with patch.dict(os.environ, {"ALLOW_POSTS": "", "DRY_RUN": " ", "PRIMARY_TEXT_MODEL": ""}):
            settings = AgentConfig()
        self.assertTrue(settings.allow_posts)
        self.assertFalse(settings.dry_run)
        self.assertTrue(settings.primary_text_model)


class TestSharedLink(unittest.TestCase):
    def test_the_page_she_chose_reaches_the_writer(self):
        from agent import discussion
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        words = "tea ceramics glaze kiln seoul studio winter light"
        with tempfile.TemporaryDirectory() as tmp:
            library = discussion.ReferenceLibrary(pathlib.Path(tmp) / "r.json")
            for n in range(3):
                library.save_source({"id": f"other{n}", "url": f"https://other.example/{n}", "text": words * 3, "retrieved_at": now})
            library.save_source({"id": "hers", "url": "https://hers.example/a", "text": "glaze notes", "retrieved_at": now})
            with patch.object(discussion, "ReferenceLibrary", return_value=library):
                packet = discussion.source_packet(f"{words} https://hers.example/a")
        self.assertIn("https://hers.example/a", [s["url"] for s in packet])


class TestPhotoWithoutHerFace(unittest.TestCase):
    def test_a_missing_room_picture_does_not_turn_it_into_a_selfie(self):
        from agent import image_engine as images
        engine = images.ImageGenerationEngine() if hasattr(images, "ImageGenerationEngine") else images.image_engine
        with execution_mode("live"), patch.object(engine, "api_key", "k"), \
                patch.object(images, "location_reference_path", return_value=pathlib.Path("rooms/kitchen/a.jpg")), \
                patch.object(images, "get_or_upload_reference", side_effect=lambda path, key: "https://body" if path == images.BODY_PATH else None), \
                patch.object(engine, "_identity_reference_urls", return_value=["https://face"]), \
                patch.object(images, "build_image_prompt", return_value="p") as prompt, \
                patch.object(engine, "_submit_and_poll_task", return_value=(None, "p", "x")):
            engine.generate_image("her hands around a mug", is_selfie=True, location="kitchen", face_in_photo=False,
                                  dry_run=False, record_history=False)
        self.assertEqual(prompt.call_count, 2)  # with the room, and again without it
        self.assertTrue(all(call.kwargs["face_in_photo"] is False for call in prompt.call_args_list))


    def _made(self, **options):
        from agent import image_engine as images
        engine = images.image_engine
        with execution_mode("live"), patch.object(engine, "api_key", "k"), \
                patch.object(images, "location_reference_path", return_value=pathlib.Path("rooms/kitchen/a.jpg") if options.get("location") else None), \
                patch.object(images, "get_or_upload_reference", side_effect=lambda path, key: "https://x/" + path.name), \
                patch.object(engine, "_submit_and_poll_task", return_value=(None, "p", "x")) as task:
            engine.generate_image("her hands around a mug", is_selfie=True, dry_run=False, record_history=False, **options)
        return task.call_args.args[0]

    def test_a_close_up_without_her_face_gets_the_body_picture_and_no_portraits_of_her_face(self):
        from agent.config import config
        made = self._made(face_in_photo=False)
        self.assertEqual(made["input"]["input_urls"], ["https://x/body.png"])
        self.assertEqual(made["model"], config.kie_image_model)
        self.assertNotIn("portraits", made["input"]["prompt"])
        self.assertEqual(self._made(face_in_photo=False, location="kitchen")["input"]["input_urls"], ["https://x/body.png", "https://x/a.jpg"])
        self.assertGreaterEqual(len(self._made()["input"]["input_urls"]), 2)

    def test_public_photo_forwards_face_in_photo_false(self):
        from unittest.mock import MagicMock
        from agent import social_actions
        from agent.context_engine import build_environment_context
        gen = MagicMock()
        gen.determine_image_scene.return_value = "close-up of her hands around a mug"
        gen.last_scene = {"is_selfie": True, "face_in_photo": False, "aspect": "3:4", "location": None, "place": "Seoul"}
        gen.review_image.return_value = (True, "hands holding a mug")
        eng = MagicMock()
        eng.generate_image.return_value = (b"img", "p", None)
        budget = MagicMock()
        budget.can_generate_image.return_value = (True, "ok")
        budget.reserve.return_value = "r1"
        with patch("agent.privacy_guard.screen", return_value=None):
            _, _, status = social_actions._generate_reviewed_photo(
                "tea", build_environment_context(), None, 0, 1, True, "unspecified", "p",
                gen=gen, engine=eng, budget=budget,
            )
        self.assertEqual(status, "approved")
        self.assertIs(eng.generate_image.call_args.kwargs["face_in_photo"], False)

    def test_the_review_of_a_photo_without_her_face_gets_no_portraits_to_compare(self):
        from agent.generator import generator
        portrait = pathlib.Path(__file__)
        for face, pictures in ((False, 1), (True, 3)):
            with patch.object(generator, "last_scene", {"is_selfie": True, "face_in_photo": face}, create=True), \
                    patch("agent.image_engine.FRONT_PATH", portrait), patch("agent.image_engine.BODY_PATH", portrait), \
                    patch("agent.photo_writing._encode_review_image_data_url", return_value="data:"), \
                    patch.object(generator, "_call_llm", return_value=('{"approved":true,"alt_text":"hands"}', "m")) as call:
                generator.review_image(b"x", "tea", "her hands")
            self.assertEqual(sum(part["type"] == "image_url" for part in call.call_args.args[1]), pictures)


class TestPrivateCalls(unittest.TestCase):
    """What he writes, sends or says in confidence goes only to hosts that do not collect it."""

    def private_flags(self, act):
        sent = []

        def query(model, system, user, max_tokens, temperature=None, **options):
            sent.append(options.get("private"))
            return "{}"
        with execution_mode("live"), patch.object(generator, "openrouter_key", "k"), \
                patch.object(generator, "_query_openrouter", side_effect=query), \
                patch("agent.llm_transport.budget_manager") as budget:
            budget.reserve.return_value = "r"
            budget.estimate_max_cost.return_value = budget.calculate_token_cost.return_value = 0.0
            act()
        self.assertTrue(sent)
        return sent

    def test_his_messages_when_looking_for_an_order(self):
        self.assertEqual(set(self.private_flags(lambda: generator.parse_operator_directive("could you post something?"))), {True})

    def test_his_photos(self):
        self.assertEqual(set(self.private_flags(lambda: generator.describe_operator_photo(b"x", "me"))), {True})

    def test_the_check_of_her_private_plans(self):
        self.assertEqual(set(self.private_flags(lambda: generator.is_public_safe({"title": "x"}))), {True})

    def test_direct_messages_and_their_review(self):
        from agent.discussion import grounded_draft
        replies = iter([json.dumps({"text": "sounds good to me", "kind": "social", "claims": []}), "{}"])
        flags = []

        def call(system, user, **options):
            flags.append(options.get("private"))
            return next(replies), "m"
        with patch.object(generator, "_call_llm", side_effect=call), patch("agent.discussion.source_packet", return_value=[]):
            grounded_draft(generator, "s", "p", content_type="dm", private=True, untrusted=True)
        self.assertEqual(flags, [True, True])


if __name__ == "__main__":
    unittest.main()
