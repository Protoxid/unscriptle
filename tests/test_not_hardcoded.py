"""What belongs to her, her home or a provider comes from files, settings and where she lives, not from the code."""

import contextlib
import datetime as dt
import io
import json
import os
import pathlib
import re
import tempfile
import unittest
from unittest.mock import patch

from agent import context_engine as ce
from agent import holidays, image_engine, persona
from agent.config import AgentConfig

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestHolidays(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patcher in (patch.object(holidays, "CACHE_FILE", pathlib.Path(folder.name) / "holidays.json"), patch.dict(holidays._failed, clear=True)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_korea_comes_from_the_file(self):
        self.assertIn("설날", holidays.on(dt.date(2027, 2, 7), "KR"))
        self.assertIn("크리스마스", holidays.on(dt.date(2040, 12, 25), "KR"))
        self.assertIn("추석", holidays.on(dt.date(2028, 10, 3), "KR"))
        self.assertIn("개천절", holidays.on(dt.date(2028, 10, 3), "KR"))
        self.assertTrue(holidays.upcoming(dt.date(2026, 12, 24), "KR").startswith("tomorrow: Christmas"))
        self.assertIsNone(holidays.upcoming(dt.date(2026, 12, 25), "KR"))

    def test_another_country_is_looked_up_once_and_kept(self):
        answer = [{"date": "2027-04-25", "name": "Liberation Day", "localName": "Festa della Liberazione"}]
        with patch.object(holidays, "_offline", return_value=False), patch.object(holidays, "_fetch", return_value=answer) as fetch:
            self.assertEqual(holidays.on(dt.date(2027, 4, 25), "IT"), "Liberation Day (Festa della Liberazione)")
            self.assertIsNone(holidays.on(dt.date(2027, 4, 26), "IT"))
        fetch.assert_called_once_with("IT", 2027)

    def test_no_answer_means_no_holiday_and_offline_never_asks(self):
        with patch.object(holidays, "_offline", return_value=False), patch.object(holidays, "_fetch", side_effect=OSError), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(holidays.on(dt.date(2027, 4, 25), "IT"))
        with patch.object(holidays, "_fetch") as fetch:
            self.assertIsNone(holidays.on(dt.date(2027, 4, 25), "IT"))
        fetch.assert_not_called()

    def test_a_failed_lookup_is_not_repeated_right_away(self):
        with patch.object(holidays, "_offline", return_value=False), patch.object(holidays, "_fetch", side_effect=OSError) as fetch, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(holidays.upcoming(dt.date(2027, 4, 20), "PT"))
        fetch.assert_called_once()


class TestHomeClock(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name, value in (("HOME_CLOCK_FILE", pathlib.Path(folder.name) / "home_clock.json"), ("_home_clock", None)):
            patcher = patch.object(ce, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_her_day_is_seoul_until_she_lives_elsewhere(self):
        self.assertEqual(ce.home_now().utcoffset(), dt.timedelta(hours=9))
        self.assertEqual(ce.home_city(), "Seoul")
        ce.keep_home_clock({"timezone": "Europe/Lisbon", "utc_offset_seconds": 0})
        self.assertLess(ce.home_now().utcoffset(), dt.timedelta(hours=2))
        self.assertEqual(ce.home_city(), "Lisbon")
        ce._home_clock = None  # as after a restart
        self.assertEqual(ce.home_city(), "Lisbon")

    def test_a_trip_does_not_move_her_home(self):
        away = {"name": "Paris", "country_code": "FR", "lat": 48.0, "lon": 2.0, "timezone": "Europe/Paris", "utc_offset_seconds": 3600}
        with patch.object(ce, "_active_public_place", return_value="Paris"), patch.object(ce, "resolve_location", return_value=away), \
             patch.object(ce, "fetch_weather", return_value=ce.WeatherSnapshot(1.0, "clear sky", False, False, 0.0, "x")):
            ce.build_environment_context()
        self.assertEqual(ce.home_city(), "Seoul")


class TestSpendingDay(unittest.TestCase):
    def ledger(self, **values):
        from agent.budget_manager import BudgetManager
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        file = pathlib.Path(folder.name) / "ledger.json"
        file.write_text(json.dumps({"daily_spend_usd": 1.2, "monthly_spend_usd": 30.0, "daily_images_count": 2,
                                    "active_reservations": {}, "history": [], **values}), encoding="utf-8")
        return BudgetManager(file)

    def at(self, year, month, day):
        return patch.object(ce, "home_now", return_value=dt.datetime(year, month, day, 20, tzinfo=dt.timezone.utc))

    def test_the_spending_day_follows_her_home(self):
        with self.at(2026, 12, 23):
            data = self.ledger(current_day="2026-12-22", current_month="2026-12")._load_ledger()
        self.assertEqual((data["current_day"], data["daily_spend_usd"], data["monthly_spend_usd"]), ("2026-12-23", 0.0, 30.0))

    def test_moving_west_does_not_give_the_money_back(self):
        with self.at(2026, 12, 31):  # her old home was already in January
            data = self.ledger(current_day="2027-01-01", current_month="2027-01")._load_ledger()
        self.assertEqual((data["daily_spend_usd"], data["monthly_spend_usd"], data["daily_images_count"]), (1.2, 30.0, 2))


class TestPlacesAndPrices(unittest.TestCase):
    def test_rooms_are_the_folders_that_hold_pictures(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            for name, file in (("balcony", "balcony_01.png"), ("empty", "notes.txt")):
                (root / name).mkdir()
                (root / name / file).write_bytes(b"x")
            self.assertEqual(image_engine.available_locations(root), ["balcony"])
            self.assertEqual(image_engine.normalize_location(" Balcony ", root), "balcony")
            for odd in ("../balcony", "empty", "", ".", None):
                self.assertIsNone(image_engine.normalize_location(odd, root))

    def test_the_price_of_a_picture_is_a_setting(self):
        with patch.dict(os.environ, {"IMAGE_PRICE_USD": "0.08"}):
            self.assertEqual(AgentConfig().image_price_usd, 0.08)

    def test_fallback_image_models_default_to_seedream_and_are_settings(self):
        with patch.dict(os.environ, {"KIE_FALLBACK_IMAGE_MODEL": "", "KIE_FALLBACK_POV_MODEL": " "}):
            cfg = AgentConfig()
            self.assertEqual(cfg.kie_fallback_image_model, "seedream/5-5-image-to-image")
            self.assertEqual(cfg.kie_fallback_pov_model, "seedream/5-5-text-to-image")
        with patch.dict(os.environ, {"KIE_FALLBACK_IMAGE_MODEL": "custom/i2i", "KIE_FALLBACK_POV_MODEL": "custom/t2i"}):
            cfg = AgentConfig()
            self.assertEqual(cfg.kie_fallback_image_model, "custom/i2i")
            self.assertEqual(cfg.kie_fallback_pov_model, "custom/t2i")

    def test_comfyui_fallback_settings_come_from_env(self):
        with patch.dict(os.environ, {
            "COMFYUI_URL": "",
            "COMFYUI_WORKFLOW": "",
            "COMFYUI_LORA": "",
            "COMFYUI_LORA_STRENGTH": "",
            "COMFYUI_TRIGGER": "",
            "COMFYUI_BODY_ANCHOR": "",
            "COMFYUI_TIMEOUT": "",
        }):
            cfg = AgentConfig()
            self.assertEqual(cfg.comfyui_url, "")
            self.assertEqual(cfg.comfyui_workflow, "")
            self.assertEqual(cfg.comfyui_lora, "")
            self.assertEqual(cfg.comfyui_lora_strength, "")
            self.assertEqual(cfg.comfyui_trigger, "")
            self.assertEqual(cfg.comfyui_body_anchor, "")
            self.assertEqual(cfg.comfyui_timeout, 180.0)
        with patch.dict(os.environ, {
            "COMFYUI_URL": "http://127.0.0.1:8188/",
            "COMFYUI_WORKFLOW": "my_workflow",
            "COMFYUI_LORA": "char.safetensors",
            "COMFYUI_LORA_STRENGTH": "0.9",
            "COMFYUI_TRIGGER": "tok99",
            "COMFYUI_BODY_ANCHOR": "athletic slender build",
            "COMFYUI_TIMEOUT": "240",
        }):
            cfg = AgentConfig()
            self.assertEqual(cfg.comfyui_url, "http://127.0.0.1:8188")
            self.assertEqual(cfg.comfyui_workflow, "my_workflow")
            self.assertEqual(cfg.comfyui_lora, "char.safetensors")
            self.assertEqual(cfg.comfyui_lora_strength, "0.9")
            self.assertEqual(cfg.comfyui_trigger, "tok99")
            self.assertEqual(cfg.comfyui_body_anchor, "athletic slender build")
            self.assertEqual(cfg.comfyui_timeout, 240.0)

    def test_fanvue_settings_come_from_env(self):
        with patch.dict(os.environ, {
            "FANVUE_ENABLED": "",
            "FANVUE_AUDIENCE": "",
            "FANVUE_POST_EVERY_HOURS": "",
            "FANVUE_LOW_QUEUE_ALERT": "",
        }):
            cfg = AgentConfig()
            self.assertFalse(cfg.fanvue_enabled)
            self.assertEqual(cfg.fanvue_audience, "subscribers")
            self.assertEqual(cfg.fanvue_post_every_hours, 24.0)
            self.assertEqual(cfg.fanvue_low_queue_alert, 3)
        with patch.dict(os.environ, {
            "FANVUE_ENABLED": "true",
            "FANVUE_AUDIENCE": "followers-only",
            "FANVUE_POST_EVERY_HOURS": "12",
            "FANVUE_LOW_QUEUE_ALERT": "5",
        }):
            cfg = AgentConfig()
            self.assertTrue(cfg.fanvue_enabled)
            self.assertEqual(cfg.fanvue_audience, "followers-only")
            self.assertEqual(cfg.fanvue_post_every_hours, 12.0)
            self.assertEqual(cfg.fanvue_low_queue_alert, 5)


class TestPersonaFile(unittest.TestCase):
    def test_who_she_is_comes_from_one_file(self):
        from agent.memory_store import CANON_IDENTITY
        data = json.loads((ROOT / "tests" / "persona" / "persona.json").read_text(encoding="utf-8"))
        self.assertEqual((CANON_IDENTITY["full_name"], CANON_IDENTITY["birthday"], CANON_IDENTITY["handle"]),
                         (data["full_name"], data["birthday"], data["handle"]))
        self.assertEqual((persona.FULL_NAME, persona.NAME), (data["full_name"], data["given_name"]))

    def test_no_prompt_or_path_names_her_in_the_code(self):
        import ast
        found = []
        for file in sorted((ROOT / "agent").glob("*.py")):
            tree = ast.parse(file.read_text(encoding="utf-8"))
            docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))
                    and n.body and isinstance(n.body[0], ast.Expr)}
            found += [f"{file.name}:{n.lineno}" for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                      and id(n) not in docs and re.search(r"Mira|미라|mira-example", n.value)]
        self.assertEqual(found, [])

    def test_no_character_comfy_trigger_is_hardcoded_in_code(self):
        import ast
        from agent.comfy_engine import build_comfy_prompt_text

        comfy_tree = ast.parse((ROOT / "agent" / "comfy_engine.py").read_text(encoding="utf-8"))
        baked = [
            f"agent/comfy_engine.py:{n.lineno}"
            for n in ast.walk(comfy_tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and re.search(r"\.(?:safetensors|ckpt)\b", n.value, re.I)
        ]
        self.assertEqual(baked, [])
        with patch.dict(os.environ, {
            "COMFYUI_URL": "",
            "COMFYUI_WORKFLOW": "",
            "COMFYUI_LORA": "",
            "COMFYUI_LORA_STRENGTH": "",
            "COMFYUI_TRIGGER": "",
        }):
            cfg = AgentConfig()
            self.assertEqual((cfg.comfyui_url, cfg.comfyui_workflow, cfg.comfyui_lora, cfg.comfyui_lora_strength, cfg.comfyui_trigger), ("", "", "", "", ""))
        prompt = build_comfy_prompt_text("standing by the window", is_selfie=True, face_in_photo=True, trigger="")
        self.assertTrue(prompt.lower().startswith("front-camera phone selfie"), prompt)


if __name__ == "__main__":
    unittest.main()
