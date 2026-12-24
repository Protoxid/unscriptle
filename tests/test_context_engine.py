"""
tests/test_context_engine.py — Unit tests for the Dynamic Environment Context Engine.
"""

import datetime as dt
import json
import pathlib
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

from agent import context_engine as ce
from agent import holidays
from agent.context_engine import (
    build_environment_context,
    fetch_weather,
    get_circadian_phase,
    get_local_datetime,
    get_season,
    home_now,
    resolve_location,
)


class TestContextEngine(unittest.TestCase):
    def test_local_timezone(self):
        kst_dt = home_now()
        # UTC offset for KST must be +9 hours
        self.assertEqual(kst_dt.utcoffset(), dt.timedelta(hours=9))

    def test_circadian_phases(self):
        self.assertEqual(get_circadian_phase(6), "dawn")
        self.assertEqual(get_circadian_phase(9), "morning")
        self.assertEqual(get_circadian_phase(13), "midday")
        self.assertEqual(get_circadian_phase(15), "afternoon")
        self.assertEqual(get_circadian_phase(20), "evening")
        self.assertEqual(get_circadian_phase(23), "night")
        self.assertEqual(get_circadian_phase(2), "deep_night")

    def test_seasons(self):
        self.assertEqual(get_season(4), "spring")
        self.assertEqual(get_season(7), "summer")
        self.assertEqual(get_season(10), "autumn")
        self.assertEqual(get_season(1), "winter")
        # Southern hemisphere flip
        self.assertEqual(get_season(7, latitude=-33.8), "winter")
        self.assertEqual(get_season(1, latitude=-33.8), "summer")

    def test_korean_holidays(self):
        h_oct3 = holidays.on(dt.date(2026, 10, 3), "KR")
        self.assertIsNotNone(h_oct3)
        self.assertIn("개천절", h_oct3)

        h_xmas = holidays.on(dt.date(2026, 12, 25), "KR")
        self.assertIsNotNone(h_xmas)
        self.assertIn("Christmas", h_xmas)

    def test_environment_context_builder_blank_location(self):
        with patch("agent.memory_store.memory_store.home_place", return_value=""):
            ctx = build_environment_context(
                hours_since_last_post=5.0,
                hours_since_last_action=2.0,
                posts_today=1,
                replies_today=3,
                dms_today=1,
            )
        self.assertEqual(ctx.local_place, "")
        self.assertEqual(ctx.local_timezone, str(ce.home_timezone()))  # her clock does not wait for an address
        self.assertEqual(ctx.posts_today, 1)
        self.assertEqual(ctx.replies_today, 3)

        prompt_str = ctx.to_prompt_context()
        self.assertIn("not chosen yet", prompt_str)
        self.assertIn("Current Time:", prompt_str)
        self.assertNotIn("Seoul Time:", prompt_str)
        self.assertNotIn("Weather in Seoul:", prompt_str)

    def test_dynamic_location_timezone_weather_and_cache_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            loc_cache = root / "location_cache.json"
            weather_cache = root / "weather_cache.json"
            tokyo_info = {
                "query": "Shimokitazawa, Tokyo",
                "name": "Tokyo",
                "country_code": "JP",
                "lat": 35.6895,
                "lon": 139.6917,
                "timezone": "Asia/Tokyo",
                "utc_offset_seconds": 32400,
                "cached_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            paris_info = {
                "query": "Paris, France",
                "name": "Paris",
                "country_code": "FR",
                "lat": 48.8566,
                "lon": 2.3522,
                "timezone": "Europe/Paris",
                "utc_offset_seconds": 3600,
                "cached_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            loc_cache.write_text(json.dumps({
                "shimokitazawa, tokyo": tokyo_info,
                "paris, france": paris_info,
            }), encoding="utf-8")
            weather_cache.write_text(json.dumps({
                "temperature_c": 19.5,
                "description": "clear sky",
                "is_raining": False,
                "is_snowing": False,
                "windspeed_kmh": 4.0,
                "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "place": "shimokitazawa, tokyo",
                "country_code": "JP",
            }), encoding="utf-8")

            with patch.object(ce, "LOCATION_CACHE_FILE", loc_cache), \
                 patch.object(ce, "WEATHER_CACHE_FILE", weather_cache), \
                 patch.object(ce, "HOME_CLOCK_FILE", root / "home_clock.json"), patch.object(ce, "_home_clock", None), \
                 patch("agent.memory_store.memory_store.home_place", return_value="Shimokitazawa, Tokyo"):
                ctx = build_environment_context()
                self.assertEqual(ctx.local_place, "Shimokitazawa, Tokyo")
                self.assertEqual(ctx.local_timezone, "Asia/Tokyo")
                self.assertEqual(ctx.weather.description, "clear sky")
                self.assertIn("Current Location: Shimokitazawa, Tokyo", ctx.to_prompt_context())
                self.assertIn("Weather in Shimokitazawa, Tokyo:", ctx.to_prompt_context())
                # Non-KR locations do not inject Korean holidays
                self.assertIsNone(ctx.holiday_note)

                # Moving to Paris invalidates Tokyo weather cache and never makes network calls offline/test
                with patch("agent.context_engine.urllib.request.urlopen") as net:
                    snap = fetch_weather("Paris, France")
                net.assert_not_called()
                self.assertEqual(snap.description, "unavailable")

                # Local datetime respects timezone offset
                local_dt, _ = get_local_datetime("Paris, France", location_info=paris_info)
                self.assertIn(local_dt.utcoffset(), (dt.timedelta(hours=1), dt.timedelta(hours=2)))

    def _at(self, home, zone="Europe/Lisbon", found_zone="Europe/Lisbon"):
        """Her surroundings when only the city of her time zone can be looked up."""
        info = {"name": "Lisbon", "country_code": "PT", "lat": 38.7, "lon": -9.1, "timezone": found_zone, "utc_offset_seconds": 0}
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        self.asked = []

        def look_up(place):
            self.asked.append(place)
            return info if place == "Lisbon" else None
        weather = ce.WeatherSnapshot(14.0, "light rain", True, False, 8.0, now, place="lisbon", country_code="PT")
        with patch.object(ce, "_home_clock", {"timezone": zone}), patch.object(ce, "resolve_location", side_effect=look_up), \
             patch.object(ce, "keep_home_clock"), patch.object(ce, "_active_public_place", return_value=""), \
             patch.object(ce, "fetch_weather", return_value=weather), patch("agent.memory_store.memory_store.home_place", return_value=home):
            return build_environment_context()

    def test_a_home_that_names_no_town_has_the_weather_of_her_time_zone(self):
        ctx = self._at("two rooms over a bike shop")
        self.assertEqual(self.asked, ["two rooms over a bike shop", "Lisbon"])
        self.assertEqual(ctx.local_place, "two rooms over a bike shop")
        self.assertIn("Weather in Lisbon: 14°C, light rain", ctx.to_prompt_context())
        self.assertIn("The weather in Lisbon: 14°C, light rain", ctx.to_private_context())
        self.assertEqual(ctx.local_timezone, "Europe/Lisbon")

    def test_a_new_persona_has_weather_before_she_has_chosen_a_home(self):
        from agent.mind import build_picture
        ctx = self._at("")
        self.assertEqual(ctx.local_place, "")  # where she lives stays hers to decide
        self.assertIn("not chosen yet", ctx.to_private_context())
        self.assertIn("The weather in Lisbon: 14°C, light rain", ctx.to_private_context())
        self.assertIn("not chosen yet", ctx.to_prompt_context())
        self.assertIn("Weather in Lisbon: 14°C, light rain", ctx.to_prompt_context())
        picture, _ = build_picture(ctx, {}, [], {}, {})
        self.assertEqual(picture["now"]["weather"], "Lisbon: " + ctx.weather.summary())

    def test_a_town_of_that_name_somewhere_else_is_not_taken(self):
        ctx = self._at("two rooms over a bike shop", found_zone="America/Chicago")
        self.assertEqual(ctx.weather.description, "unavailable")
        self.assertNotIn("Lisbon", ctx.to_prompt_context())

    def test_without_a_known_place_the_clock_is_still_hers(self):
        for home in ("", "two rooms over a bike shop"):
            ctx = self._at(home, zone="Asia/Tokyo")
            self.assertEqual(dt.datetime.fromisoformat(ctx.local_time_iso).utcoffset(), dt.timedelta(hours=9))
            self.assertEqual(ctx.local_timezone, "Asia/Tokyo")
            self.assertNotIn("UTC", ctx.local_time_display)

    def test_an_ordinary_word_of_her_home_is_not_taken_for_a_town(self):
        """"two rooms over a bike shop" had the weather and the clock of a village in Asia."""
        asked = ce._location_query_candidates
        self.assertEqual(asked("two rooms over a bike shop"), ["two rooms over a bike shop"])
        self.assertEqual(asked("a flat by the sea in Busan"), ["a flat by the sea in Busan", "Busan"])
        self.assertEqual(asked("a loft above the Tram depot, quiet"), ["a loft above the Tram depot, quiet"])
        self.assertIn("seoul", asked("seoul, south korea"))  # all in small letters, as somebody types it

    def test_the_first_word_counts_only_in_her_own_time_zone(self):
        def found(zone):
            return MagicMock(__enter__=lambda s: MagicMock(read=lambda: json.dumps({"results": [
                {"name": "X", "latitude": 1, "longitude": 1, "timezone": zone}]}).encode()), __exit__=lambda *a: False)
        for zone, taken in (("Asia/Manila", False), ("Europe/Lisbon", True)):
            def answer(request, timeout=5):
                whole = "%20" in request.full_url
                return MagicMock(__enter__=lambda s: MagicMock(read=lambda: b"{}"), __exit__=lambda *a: False) if whole else found(zone)
            with tempfile.TemporaryDirectory() as tmp, patch.object(ce, "LOCATION_CACHE_FILE", pathlib.Path(tmp) / "l.json"), \
                 patch.object(ce, "_is_offline_or_test", return_value=False), patch.object(ce, "_home_clock", {"timezone": "Europe/Lisbon"}), \
                 patch("agent.context_engine.urllib.request.urlopen", side_effect=answer):
                self.assertEqual(bool(resolve_location("Two rooms over a bike shop")), taken)

    def test_offline_and_test_mode_never_call_geocoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            loc_cache = pathlib.Path(tmp) / "missing.json"
            with patch.object(ce, "LOCATION_CACHE_FILE", loc_cache), \
                 patch("agent.context_engine.urllib.request.urlopen") as net:
                self.assertIsNone(resolve_location("Lisbon, Portugal"))
            net.assert_not_called()

    def test_weather_summary_avoids_stutter_and_surfaces_wind_and_deltas(self):
        rainy = ce.WeatherSnapshot(
            temperature_c=14.0, description="moderate rain", is_raining=True, is_snowing=False,
            windspeed_kmh=28.0, retrieved_at="2026-12-18T00:00:00Z", weather_change="rain started",
        )
        s = rainy.summary()
        self.assertNotIn("moderate rain, raining", s)
        self.assertIn("windy (28 km/h)", s)
        self.assertIn("rain started", s)

        snowy = ce.WeatherSnapshot(
            temperature_c=-1.0, description="slight snow fall", is_raining=False, is_snowing=True,
            windspeed_kmh=44.0, retrieved_at="2026-12-18T00:00:00Z",
        )
        self.assertNotIn("snow fall, snowing", snowy.summary())
        self.assertIn("strong wind (44 km/h)", snowy.summary())

        humid_gusty = ce.WeatherSnapshot(
            temperature_c=29.0, description="partly cloudy", is_raining=False, is_snowing=False,
            windspeed_kmh=14.0, retrieved_at="2026-12-18T00:00:00Z",
            humidity_pct=84, wind_gusts_kmh=42.0,
        )
        self.assertIn("humid (84%)", humid_gusty.summary())
        self.assertIn("gusts 42 km/h", humid_gusty.summary())

        prev = ce.WeatherSnapshot(18.0, "clear sky", False, False, 10.0, "2026-12-18T00:00:00Z", pm2_5=15.0)
        curr = ce.WeatherSnapshot(12.0, "moderate rain", True, False, 27.0, "2026-12-18T03:00:00Z", pm2_5=40.0)
        delta = ce._describe_weather_change(prev, curr)
        self.assertIn("rain started", delta)
        self.assertIn("-6°C since earlier", delta)

    def test_daylight_note_and_upcoming_holiday(self):
        tz = dt.timezone(dt.timedelta(hours=9))
        snap = ce.WeatherSnapshot(
            10.0, "clear sky", False, False, 5.0, "2026-12-18T00:00:00Z",
            sunrise="2026-12-18T07:40", sunset="2026-12-18T17:15",
        )
        self.assertEqual(ce.daylight_note(snap, dt.datetime(2026, 12, 18, 16, 45, tzinfo=tz)), "sunset in 30m")
        self.assertEqual(ce.daylight_note(snap, dt.datetime(2026, 12, 18, 7, 50, tzinfo=tz)), "just after sunrise")
        self.assertEqual(ce.daylight_note(snap, dt.datetime(2026, 12, 18, 13, 0, tzinfo=tz)), "")
        self.assertEqual(holidays.upcoming(dt.date(2026, 12, 24), "KR"), "tomorrow: Christmas Day (크리스마스)")
        self.assertIsNone(holidays.upcoming(dt.date(2026, 12, 25), "KR"))

    def test_active_public_trip_overrides_home_place_but_private_plan_does_not(self):
        from agent.mind_state import MindStateStore

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            store = MindStateStore(root / "mind_state.json")
            loc_cache = root / "location_cache.json"
            weather_cache = root / "weather_cache.json"
            now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
            today = ce.home_now().date()
            trip = {"start_date": (today - dt.timedelta(days=1)).isoformat(), "end_date": (today + dt.timedelta(days=1)).isoformat()}
            loc_cache.write_text(json.dumps({
                "seoul, south korea": {"name": "Seoul", "country_code": "KR", "lat": 37.56, "lon": 126.97, "timezone": "Asia/Seoul", "utc_offset_seconds": 32400, "cached_at": now_iso},
                "busan, south korea": {"name": "Busan", "country_code": "KR", "lat": 35.18, "lon": 129.07, "timezone": "Asia/Seoul", "utc_offset_seconds": 32400, "cached_at": now_iso},
                "secret island": {"name": "Secret", "country_code": "JP", "lat": 35.0, "lon": 135.0, "timezone": "Asia/Tokyo", "utc_offset_seconds": 32400, "cached_at": now_iso},
            }), encoding="utf-8")

            priv = store.add_plan({
                "title": "SECRET", "place": "Secret Island", "visibility": "private_only", **trip,
                "public_steps": [{"when": "day 1", "what": "stay"}],
            })
            store.update_plan(priv["id"], status="in_progress")
            with patch("agent.mind_state.mind_store", return_value=store), \
                 patch.object(ce, "LOCATION_CACHE_FILE", loc_cache), \
                 patch.object(ce, "WEATHER_CACHE_FILE", weather_cache), \
                 patch("agent.memory_store.memory_store.home_place", return_value="Seoul, South Korea"):
                ctx_priv = build_environment_context()
            self.assertEqual(ctx_priv.local_place, "Seoul, South Korea")

            pub = store.add_plan({
                "title": "Busan weekend", "place": "Busan, South Korea", "visibility": "public_ok", **trip,
                "public_steps": [{"when": "day 1", "what": "train"}],
            })
            store.update_plan(pub["id"], status="in_progress")
            with patch("agent.mind_state.mind_store", return_value=store), \
                 patch.object(ce, "LOCATION_CACHE_FILE", loc_cache), \
                 patch.object(ce, "WEATHER_CACHE_FILE", weather_cache), \
                 patch("agent.memory_store.memory_store.home_place", return_value="Seoul, South Korea"):
                ctx_pub = build_environment_context()
            self.assertEqual(ctx_pub.local_place, "Busan, South Korea")

            # Expired in_progress trip falls back to home_place
            expired = store.add_plan({
                "title": "Old Jeju trip", "place": "Busan, South Korea", "visibility": "public_ok",
                "start_date": "2020-01-01", "end_date": "2020-01-03",
                "public_steps": [{"when": "day 1", "what": "fly"}],
            })
            store.update_plan(pub["id"], status="completed")
            store.update_plan(expired["id"], status="in_progress")
            with patch("agent.mind_state.mind_store", return_value=store), \
                 patch.object(ce, "LOCATION_CACHE_FILE", loc_cache), \
                 patch.object(ce, "WEATHER_CACHE_FILE", weather_cache), \
                 patch("agent.memory_store.memory_store.home_place", return_value="Seoul, South Korea"):
                ctx_exp = build_environment_context()
            self.assertEqual(ctx_exp.local_place, "Seoul, South Korea")

    def test_unavailable_weather_omitted_from_prompts_and_mind(self):
        from agent.mind import build_picture
        with patch("agent.memory_store.memory_store.home_place", return_value="Seoul, South Korea"), \
             patch.object(ce, "resolve_location", return_value=None):
            ctx = build_environment_context()
        self.assertEqual(ctx.local_place, "Seoul, South Korea")
        self.assertEqual(ctx.weather.description, "unavailable")

        priv = ctx.to_private_context()
        self.assertIn("in Seoul, South Korea.", priv)
        self.assertNotIn("unavailable", priv)
        self.assertNotIn("do not invent", priv)

        prompt = ctx.to_prompt_context()
        self.assertIn("Current Location: Seoul, South Korea", prompt)
        self.assertNotIn("unavailable", prompt)
        self.assertNotIn("Weather in Seoul, South Korea:", prompt)

        picture, _ = build_picture(ctx, {}, [], {}, {})
        self.assertIsNone(picture["now"]["weather"])

    def test_comma_place_resolves_city_and_matches_country_or_region(self):
        import urllib.parse
        paris_candidates = ce._location_query_candidates("Paris, France")
        self.assertLess(paris_candidates.index("Paris"), paris_candidates.index("France"))
        seoul_candidates = ce._location_query_candidates("Seongsu, Seoul, South Korea")
        self.assertLess(seoul_candidates.index("Seongsu"), seoul_candidates.index("South Korea"))
        self.assertLess(seoul_candidates.index("Seoul"), seoul_candidates.index("South Korea"))

        paris_results = [
            {
                "name": "Paris",
                "country": "United States",
                "country_code": "US",
                "admin1": "Texas",
                "latitude": 33.66,
                "longitude": -95.55,
                "timezone": "America/Chicago",
                "utc_offset_seconds": -21600,
            },
            {
                "name": "Paris",
                "country": "France",
                "country_code": "FR",
                "admin1": "Île-de-France",
                "latitude": 48.8566,
                "longitude": 2.3522,
                "timezone": "Europe/Paris",
                "utc_offset_seconds": 3600,
            },
        ]

        def fake_urlopen(req, timeout=5):
            parsed = urllib.parse.urlparse(req.full_url)
            name = urllib.parse.parse_qs(parsed.query).get("name", [""])[0]
            body = {"results": paris_results} if name == "Paris" else {"results": []}
            resp = Mock()
            resp.__enter__ = Mock(return_value=resp)
            resp.__exit__ = Mock(return_value=False)
            resp.read.return_value = json.dumps(body).encode("utf-8")
            return resp

        with tempfile.TemporaryDirectory() as tmp:
            loc_cache = pathlib.Path(tmp) / "location_cache.json"
            with patch.object(ce, "_is_offline_or_test", return_value=False), \
                 patch.object(ce, "LOCATION_CACHE_FILE", loc_cache), \
                 patch("agent.context_engine.urllib.request.urlopen", side_effect=fake_urlopen):
                fr = resolve_location("Paris, France")
                tx = resolve_location("Paris, Texas")

        self.assertIsNotNone(fr)
        self.assertEqual(fr["country_code"], "FR")
        self.assertEqual(fr["timezone"], "Europe/Paris")
        self.assertIsNotNone(tx)
        self.assertEqual(tx["country_code"], "US")
        self.assertEqual(tx["timezone"], "America/Chicago")


if __name__ == "__main__":
    unittest.main()
