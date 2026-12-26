"""
agent/context_engine.py — Real-World Environment & Dynamic Local Context Engine.

Provides contextual information adapted to wherever the persona currently lives:
  - Dynamic local date, time, timezone, weekday/weekend, circadian phase, and hemisphere-aware season.
  - Real-time weather & air quality via Open-Meteo geocoding + forecast with per-place caching.
  - Neutral fallback when she has not chosen a home location yet (zero hardcoded city lock).
  - Offline/test isolation (zero network requests when offline or under test).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict, fields
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

from .diagnostics import hidden
from .config import DATA_DIR, config



def parse_utc(value: Any, *, allow_naive: bool = True) -> Optional[dt.datetime]:
    """Parse an ISO-8601 timestamp string into an aware UTC datetime, or None on invalid input."""
    if not value or (not allow_naive and not isinstance(value, str)):
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except (ValueError, TypeError, OverflowError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc) if allow_naive else None
    return parsed.astimezone(dt.timezone.utc)


def age_on(birthday_iso: str, on_date: Optional[dt.date] = None) -> int:
    """Whole-year age on ``on_date`` (defaults to today at home)."""
    born = dt.date.fromisoformat(birthday_iso)
    today = on_date or home_now().date()
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


def prompt_context_without_mood(context: Any, weather: bool = True) -> Any:
    """Render ``context.to_prompt_context()`` without the pre-wakeup cached mood block."""
    try:
        return context.to_prompt_context(include_mood=False, **({} if weather else {"include_weather": False}))
    except TypeError:
        rendered = context.to_prompt_context()
        stale = getattr(context, "internal_state_desc", "")
        if isinstance(rendered, str) and stale:
            return rendered.replace(stale, "").rstrip()
        return rendered

WEATHER_CACHE_FILE = DATA_DIR / "weather_cache.json"
LOCATION_CACHE_FILE = DATA_DIR / "location_cache.json"
HOME_CLOCK_FILE = DATA_DIR / "home_clock.json"
_home_clock: Optional[Dict[str, Any]] = None
LOCATION_CACHE_TTL_SECONDS = 7 * 24 * 3600

# WMO Weather interpretation codes
WMO_CODES: Dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snow fall",
    73: "moderate snow fall",
    75: "heavy snow fall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


@dataclass
class WeatherSnapshot:
    temperature_c: float
    description: str
    is_raining: bool
    is_snowing: bool
    windspeed_kmh: float
    retrieved_at: str
    apparent_temperature_c: Optional[float] = None
    temp_min_c: Optional[float] = None
    temp_max_c: Optional[float] = None
    pm2_5: Optional[float] = None
    pm10: Optional[float] = None
    place: str = ""
    country_code: str = ""
    sunrise: Optional[str] = None
    sunset: Optional[str] = None
    weather_change: str = ""
    humidity_pct: Optional[int] = None
    wind_gusts_kmh: Optional[float] = None

    def summary(self) -> str:
        if self.description == "unavailable":
            return "unavailable; do not invent weather"
        desc_lower = self.description.lower()
        precip = ""
        if self.is_raining and not any(w in desc_lower for w in ("rain", "drizzle", "shower", "storm")):
            precip = ", raining"
        elif self.is_snowing and "snow" not in desc_lower:
            precip = ", snowing"
        base = f"{round(self.temperature_c)}°C, {self.description}{precip}"
        extras = []
        if self.apparent_temperature_c is not None and abs(self.apparent_temperature_c - self.temperature_c) >= 3.0:
            extras.append(f"feels like {round(self.apparent_temperature_c)}°C")
        if self.temp_min_c is not None and self.temp_max_c is not None and (self.temp_max_c - self.temp_min_c) >= 8.0:
            extras.append(f"daily {self.temp_min_c:.0f}–{self.temp_max_c:.0f}°C")
        if self.windspeed_kmh >= 40.0:
            extras.append(f"strong wind ({round(self.windspeed_kmh)} km/h)")
        elif self.windspeed_kmh >= 25.0:
            extras.append(f"windy ({round(self.windspeed_kmh)} km/h)")
        if self.wind_gusts_kmh is not None and self.wind_gusts_kmh >= 35.0 and self.wind_gusts_kmh >= self.windspeed_kmh + 10.0:
            extras.append(f"gusts {round(self.wind_gusts_kmh)} km/h")
        if self.humidity_pct is not None and self.humidity_pct >= 80:
            extras.append(f"humid ({self.humidity_pct}%)")
        is_kr = self.country_code.upper() == "KR"
        if (self.pm2_5 is not None and self.pm2_5 >= 76) or (self.pm10 is not None and self.pm10 >= 151):
            extras.append("fine dust very high (미세먼지 매우 나쁨)" if is_kr else "fine dust very high")
        elif (self.pm2_5 is not None and self.pm2_5 >= 36) or (self.pm10 is not None and self.pm10 >= 81):
            extras.append("fine dust high (미세먼지 나쁨)" if is_kr else "fine dust high")
        if self.weather_change:
            extras.append(self.weather_change)
        return f"{base}, {', '.join(extras)}" if extras else base


@dataclass
class EnvironmentContext:
    local_time_iso: str
    local_time_display: str
    date_display: str
    day_of_week: str
    is_weekend: bool
    circadian_phase: str  # dawn, morning, midday, afternoon, evening, night, deep_night
    season: str
    holiday_note: Optional[str]
    weather: WeatherSnapshot
    hours_since_last_post: float
    hours_since_last_action: float
    posts_today: int
    replies_today: int
    dms_today: int
    likes_today: int = 0
    city_texture: str = ""
    internal_state_desc: str = ""
    local_place: str = ""
    local_timezone: str = "UTC"
    daylight_note: str = ""
    upcoming_holiday: Optional[str] = None
    weather_place: str = ""  # where the weather is from, when that is not the place she lives in as she describes it

    def to_prompt_context(self, *, include_mood: bool = True, include_weather: bool = True) -> str:
        """Renders natural-language context summary for cognition and decision prompts."""
        time_str = self.local_time_display
        if self.local_place:
            lines = [
                f"- Current Location: {self.local_place}",
                f"- Local Time: {time_str} ({self.day_of_week}, {self.date_display})",
                f"- Circadian Phase: {self.circadian_phase} ({'weekend' if self.is_weekend else 'weekday'})",
                f"- Season: {self.season}",
                *([f"- Weather in {self.weather_place or self.local_place}: {self.weather.summary()}"] if include_weather and self.weather.description != "unavailable" else []),
            ]
        else:
            lines = [
                "- Location: not chosen yet (yours to decide where you live)",
                f"- Current Time: {time_str} ({self.day_of_week}, {self.date_display})",
                f"- Circadian Phase: {self.circadian_phase} ({'weekend' if self.is_weekend else 'weekday'})",
                f"- Season: {self.season}",
                *([f"- Weather in {self.weather_place}: {self.weather.summary()}"] if include_weather and self.weather_place and self.weather.description != "unavailable" else []),
            ]
        if self.city_texture:
            lines.append(f"- Ambient Local Textures: {self.city_texture}")
        if self.daylight_note:
            lines.append(f"- Daylight: {self.daylight_note}")
        if self.holiday_note:
            lines.append(f"- Calendar / Observance: {self.holiday_note}")
        elif self.upcoming_holiday:
            lines.append(f"- Upcoming Observance: {self.upcoming_holiday}")
        lines.append(f"- Recent Activity: last post {self.hours_since_last_post:.1f}h ago; {self.posts_today} posts today, {self.replies_today} replies today.")
        if include_mood and self.internal_state_desc:
            lines.append(self.internal_state_desc)
        return "\n".join(lines)

    def to_private_context(self) -> str:
        """Where and when she is, the way a person knows it: for her Telegram side."""
        when = f"It is {self.local_time_display} on {self.day_of_week}, {self.date_display}"
        if self.local_place and self.weather_place and self.weather.description != "unavailable":
            where = f", in {self.local_place}. The weather in {self.weather_place}: {self.weather.summary()}."
        elif self.local_place:
            where = (f", in {self.local_place} ({self.weather.summary()})."
                     if self.weather.description != "unavailable" else f", in {self.local_place}.")
        else:
            where = ". Where you live is not chosen yet (yours to decide)."
            if self.weather_place and self.weather.description != "unavailable":
                where += f" The weather in {self.weather_place}: {self.weather.summary()}."
        return when + where + (f" {self.holiday_note}" if self.holiday_note else "")


def home_timezone() -> dt.tzinfo:
    """The time zone of her home: where her days begin and end. A trip does not change it."""
    global _home_clock
    if _home_clock is None:
        from .storage import read_json
        kept = read_json(HOME_CLOCK_FILE, {})
        _home_clock = kept if isinstance(kept, dict) and kept.get("timezone") else {"timezone": config.home_timezone}
    try:
        return ZoneInfo(_home_clock["timezone"])
    except Exception:  # no time zone data on this computer
        seconds = _home_clock.get("utc_offset_seconds")
        return dt.timezone.utc if seconds is None else dt.timezone(dt.timedelta(seconds=seconds))


def keep_home_clock(info: Dict[str, Any]) -> None:
    """Remember the time zone of the place she lives in."""
    global _home_clock
    clock = {"timezone": str(info["timezone"]), "utc_offset_seconds": int(info.get("utc_offset_seconds") or 0)}
    home_timezone()
    if clock["timezone"] != (_home_clock or {}).get("timezone"):
        from .storage import write_json
        write_json(HOME_CLOCK_FILE, clock)
        _home_clock = clock


def home_city() -> str:
    """The city that names her time zone, to label times with."""
    home_timezone()
    return _home_clock["timezone"].split("/")[-1].replace("_", " ")


def _time_zone_city() -> Tuple[str, Optional[Dict[str, Any]]]:
    """The city that names her time zone, looked up: for a home she has not chosen, or described without naming a town."""
    zone, city = str(home_timezone()), home_city()
    info = resolve_location(city) if "/" in zone else None
    return (city, info) if info and info.get("timezone") == zone else ("", None)


def home_now() -> dt.datetime:
    """Now, by the clock of her home: every "today" of hers goes by it."""
    return dt.datetime.now(dt.timezone.utc).astimezone(home_timezone())


def get_circadian_phase(hour: int) -> str:
    """Categorizes the hour into natural human circadian phases."""
    if 5 <= hour < 7:
        return "dawn"
    elif 7 <= hour < 12:
        return "morning"
    elif 12 <= hour < 14:
        return "midday"
    elif 14 <= hour < 18:
        return "afternoon"
    elif 18 <= hour < 22:
        return "evening"
    elif 22 <= hour or hour < 1:
        return "night"
    else:
        return "deep_night"


def get_season(month: int, latitude: Optional[float] = None) -> str:
    if month in (3, 4, 5):
        northern = "spring"
    elif month in (6, 7, 8):
        northern = "summer"
    elif month in (9, 10, 11):
        northern = "autumn"
    else:
        northern = "winter"
    if latitude is not None and latitude < 0:
        return {"spring": "autumn", "summer": "winter", "autumn": "spring", "winter": "summer"}[northern]
    return northern


def _parse_local_clock(iso_stamp: Optional[str], tz: Optional[dt.tzinfo]) -> Optional[dt.datetime]:
    if not iso_stamp:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(iso_stamp))
    except ValueError:
        return None
    if parsed.tzinfo is None and tz is not None:
        parsed = parsed.replace(tzinfo=tz)
    return parsed


def daylight_note(weather: WeatherSnapshot, now_local: dt.datetime) -> str:
    """Factual twilight/sunrise/sunset note when local clock is within an hour of sunrise or sunset."""
    for label, stamp in (("sunrise", weather.sunrise), ("sunset", weather.sunset)):
        target = _parse_local_clock(stamp, now_local.tzinfo)
        if target is None:
            continue
        delta_min = round((target - now_local).total_seconds() / 60)
        if 1 <= delta_min <= 60:
            return f"{label} in {delta_min}m"
        if -20 <= delta_min <= 0:
            return f"just after {label}"
    return ""


def _describe_weather_change(prev: Optional[WeatherSnapshot], curr: WeatherSnapshot) -> str:
    """Plain factual transition between the last weather snapshot and now for the same place."""
    if prev is None or prev.description == "unavailable" or curr.description == "unavailable":
        return ""
    changes = []
    if curr.is_raining and not prev.is_raining:
        changes.append("rain started")
    elif prev.is_raining and not curr.is_raining:
        changes.append("rain cleared")
    if curr.is_snowing and not prev.is_snowing:
        changes.append("snow started")
    elif prev.is_snowing and not curr.is_snowing:
        changes.append("snow cleared")
    temp_diff = curr.temperature_c - prev.temperature_c
    if abs(temp_diff) >= 4.0:
        changes.append(f"{round(temp_diff):+d}°C since earlier")
    if curr.pm2_5 is not None and prev.pm2_5 is not None:
        if curr.pm2_5 >= 36.0 and prev.pm2_5 < 36.0:
            changes.append("fine dust rose")
        elif curr.pm2_5 < 25.0 and prev.pm2_5 >= 36.0:
            changes.append("air cleared")
    if curr.windspeed_kmh >= 25.0 and prev.windspeed_kmh < 18.0:
        changes.append("wind picked up")
    return ", ".join(changes[:2])


def _active_public_place() -> str:
    """If she has an active in-progress public plan with a place (e.g. a trip), use that place for local weather/clock."""
    try:
        from .mind_state import mind_store
        today_iso = home_now().date().isoformat()
        for p in mind_store().public_plans():
            if not p.get("private") and p.get("status") == "in_progress":
                end_date = str(p.get("end_date") or "").strip()
                if end_date and end_date < today_iso:
                    continue
                place = " ".join(str(p.get("place") or "").split()).strip()
                if place:
                    return place
    except Exception as error:
        hidden("place", error)
    return ""


def _is_offline_or_test() -> bool:
    from .runtime import MODE
    return MODE.get() == "offline" or os.environ.get("ENV") == "test"


def _location_query_candidates(place: str) -> list:
    """What to look up for a place in her own words: all of it, then the parts of it that are written like a name.

    Nearly every ordinary word is also a village somewhere, and its weather and clock would become hers.
    """
    def a_name(text):
        return not text[:1].islower() or place == place.lower()

    parts = [p.strip() for p in place.split(",") if p.strip()]
    candidates = [place.strip()]
    if len(parts) >= 2:
        for part in parts:
            if part not in candidates and a_name(part):
                candidates.append(part)
        for i in range(1, len(parts)):
            sub = ", ".join(parts[i:])
            if sub not in candidates and a_name(sub):
                candidates.append(sub)
    # Also try individual tokens (last first, then first) for phrases like "a flat by the sea in Busan".
    elif len(parts) == 1 and " " in place.strip():
        words = [w.strip(".,()") for w in place.strip().split() if len(w.strip(".,()")) >= 3]
        for w in reversed(words):
            if w not in candidates and not w[:1].islower():
                candidates.append(w)
    return candidates[:6]


def _pick_location_result(results: list, place: str) -> dict:
    hints = {p.strip().lower() for p in place.split(",") if p.strip()}
    if len(hints) >= 2:
        for r in results:
            if not isinstance(r, dict):
                continue
            labels = {
                str(r.get("country") or "").strip().lower(),
                str(r.get("country_code") or "").strip().lower(),
                str(r.get("admin1") or "").strip().lower(),
            }
            if any(label and label in hints for label in labels):
                return r
    return results[0]


def resolve_location(place: str) -> Optional[Dict[str, Any]]:
    """Resolve a free-form place string to {name, country_code, lat, lon, timezone, utc_offset_seconds} via Open-Meteo."""
    clean = " ".join(str(place or "").split()).strip()
    if not clean:
        return None
    cache_key = clean.lower()
    now_utc = dt.datetime.now(dt.timezone.utc)
    cache: Dict[str, Any] = {}
    known: Optional[Dict[str, Any]] = None  # places do not move: an old answer beats none when the lookup fails
    if LOCATION_CACHE_FILE.exists():
        try:
            loaded = json.loads(LOCATION_CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache = loaded
                entry = cache.get(cache_key)
                if isinstance(entry, dict) and entry.get("cached_at"):
                    cached_at = dt.datetime.fromisoformat(str(entry["cached_at"]))
                    if cached_at.tzinfo is None:
                        cached_at = cached_at.replace(tzinfo=dt.timezone.utc)
                    if (now_utc - cached_at).total_seconds() < LOCATION_CACHE_TTL_SECONDS:
                        return entry
                    known = entry
        except Exception as error:
            hidden("place", error)
            cache = {}

    if _is_offline_or_test():
        return known

    for candidate in _location_query_candidates(clean):
        try:
            q = urllib.parse.quote(candidate)
            url = f"https://geocoding-api.open-meteo.com/v1/search?name={q}&count=5&language=en&format=json"
            req = urllib.request.Request(url, headers={"User-Agent": "PersonaBase/1.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            results = payload.get("results") or []
            if results and isinstance(results[0], dict):
                r = _pick_location_result(results, clean)
                if candidate != clean and "," not in clean and clean.startswith(candidate) and r.get("timezone") != str(home_timezone()):
                    continue  # "Two rooms over a shop" begins with a capital letter, not with a town
                info = {
                    "query": clean,
                    "name": str(r.get("name") or candidate),
                    "country_code": str(r.get("country_code") or "").upper(),
                    "lat": float(r["latitude"]),
                    "lon": float(r["longitude"]),
                    "timezone": str(r.get("timezone") or "UTC"),
                    "utc_offset_seconds": int(r.get("utc_offset_seconds") or 0),
                    "cached_at": now_utc.isoformat(),
                }
                try:
                    from .storage import write_json
                    cache[cache_key] = info
                    # Keep cache bounded to recent 30 locations.
                    if len(cache) > 30:
                        oldest = sorted(cache.keys(), key=lambda k: str((cache[k] or {}).get("cached_at") or ""))
                        for k in oldest[:-30]:
                            cache.pop(k, None)
                    write_json(LOCATION_CACHE_FILE, cache)
                except Exception as exc:
                    print(f"[Location] Place cache not saved: {type(exc).__name__}")
                return info
        except Exception:
            continue
    return known


def get_local_datetime(place: Optional[str] = None, location_info: Optional[Dict[str, Any]] = None) -> Tuple[dt.datetime, str]:
    """Current datetime in the given place's timezone, or UTC when no place is resolved."""
    utc_now = dt.datetime.now(dt.timezone.utc)
    info = location_info or (resolve_location(place) if place else None)
    if not info:
        return utc_now, "UTC"
    tz_name = str(info.get("timezone") or "UTC")
    try:
        tz = ZoneInfo(tz_name)
        local_dt = utc_now.astimezone(tz)
        abbr = local_dt.tzname() or tz_name
        return local_dt, abbr
    except Exception:
        offset = int(info.get("utc_offset_seconds") or 0)
        tz = dt.timezone(dt.timedelta(seconds=offset))
        local_dt = utc_now.astimezone(tz)
        return local_dt, tz_name


def fetch_weather(place: str = "", location_info: Optional[Dict[str, Any]] = None) -> WeatherSnapshot:
    """Fetches real-time weather for the given place (or returns unavailable when undecided)."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    clean_place = " ".join(str(place or "").split()).strip()
    if not clean_place and not location_info:
        return WeatherSnapshot(0.0, "unavailable", False, False, 0.0, now_utc.isoformat())

    info = location_info or resolve_location(clean_place)
    if not info:
        return WeatherSnapshot(0.0, "unavailable", False, False, 0.0, now_utc.isoformat(), place=clean_place)

    lat = float(info["lat"])
    lon = float(info["lon"])
    tz_name = str(info.get("timezone") or "auto")
    country_code = str(info.get("country_code") or "").upper()
    cache_place = clean_place.lower() or f"{lat:.2f},{lon:.2f}"

    # Check cache (valid for 60 minutes AND must match the current place/coordinates)
    prior_same_place: Optional[WeatherSnapshot] = None
    if WEATHER_CACHE_FILE.exists():
        try:
            cached_data = json.loads(WEATHER_CACHE_FILE.read_text(encoding="utf-8"))
            cached_time = parse_utc(cached_data.get("retrieved_at"))
            if cached_time is None:
                raise ValueError("invalid cache timestamp")
            cached_place = str(cached_data.get("place") or "").lower()
            same_place = cached_place == cache_place
            age_seconds = (now_utc - cached_time).total_seconds()
            valid_keys = {f.name for f in fields(WeatherSnapshot)}
            cached_snap = WeatherSnapshot(**{k: v for k, v in cached_data.items() if k in valid_keys})
            if same_place and age_seconds < 3600:
                return cached_snap
            if same_place and age_seconds <= 12 * 3600:
                prior_same_place = cached_snap
        except Exception as error:
            hidden("weather", error)

    if _is_offline_or_test():
        return WeatherSnapshot(0.0, "unavailable", False, False, 0.0, now_utc.isoformat(), place=clean_place, country_code=country_code)

    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}"
        "&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m,wind_gusts_10m"
        f"&daily=temperature_2m_max,temperature_2m_min,sunrise,sunset&timezone={urllib.parse.quote(tz_name)}&forecast_days=1"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PersonaBase/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            offset = data.get("utc_offset_seconds")
            if isinstance(offset, int) and isinstance(info, dict) and info.get("utc_offset_seconds") != offset:
                info["utc_offset_seconds"] = offset
                if clean_place and LOCATION_CACHE_FILE.exists():
                    try:
                        from .storage import write_json
                        cached_locs = json.loads(LOCATION_CACHE_FILE.read_text(encoding="utf-8"))
                        if isinstance(cached_locs, dict) and clean_place.lower() in cached_locs:
                            cached_locs[clean_place.lower()]["utc_offset_seconds"] = offset
                            write_json(LOCATION_CACHE_FILE, cached_locs)
                    except Exception as error:
                        hidden("place", error)
                if clean_place and clean_place.lower() == (memory_store.home_place() or "").lower():
                    keep_home_clock(info)
            cw = data.get("current") or data.get("current_weather") or {}
            temp = float(cw.get("temperature_2m", cw.get("temperature")))  # without one there is no weather to report
            code = cw.get("weather_code", cw.get("weathercode"))
            wind = float(cw.get("wind_speed_10m", cw.get("windspeed", 5.0)))
            apparent_raw = cw.get("apparent_temperature")
            apparent = float(apparent_raw) if isinstance(apparent_raw, (int, float)) else None
            hum_raw = cw.get("relative_humidity_2m")
            humidity = int(round(hum_raw)) if isinstance(hum_raw, (int, float)) else None
            gusts_raw = cw.get("wind_gusts_10m")
            gusts = float(gusts_raw) if isinstance(gusts_raw, (int, float)) else None

            daily = data.get("daily") or {}
            mins = daily.get("temperature_2m_min") or []
            maxs = daily.get("temperature_2m_max") or []
            sunrises = daily.get("sunrise") or []
            sunsets = daily.get("sunset") or []
            t_min = float(mins[0]) if mins and isinstance(mins[0], (int, float)) else None
            t_max = float(maxs[0]) if maxs and isinstance(maxs[0], (int, float)) else None
            sunrise = str(sunrises[0]) if sunrises and isinstance(sunrises[0], str) else None
            sunset = str(sunsets[0]) if sunsets and isinstance(sunsets[0], str) else None

            pm2_5: Optional[float] = None
            pm10: Optional[float] = None
            try:
                aq_url = (
                    "https://air-quality-api.open-meteo.com/v1/air-quality"
                    f"?latitude={lat:.4f}&longitude={lon:.4f}&current=pm10,pm2_5"
                )
                aq_req = urllib.request.Request(aq_url, headers={"User-Agent": "PersonaBase/1.0"})
                with urllib.request.urlopen(aq_req, timeout=4) as aq_resp:
                    aq_curr = (json.loads(aq_resp.read().decode("utf-8")).get("current") or {})
                    if isinstance(aq_curr.get("pm2_5"), (int, float)):
                        pm2_5 = float(aq_curr["pm2_5"])
                    if isinstance(aq_curr.get("pm10"), (int, float)):
                        pm10 = float(aq_curr["pm10"])
            except Exception as error:
                hidden("weather", error)

            desc = WMO_CODES.get(code, "sky unknown")
            is_snow = "snow" in desc
            is_rain = not is_snow and any(w in desc for w in ("rain", "drizzle", "thunderstorm"))

            snapshot = WeatherSnapshot(
                temperature_c=temp,
                description=desc,
                is_raining=is_rain,
                is_snowing=is_snow,
                windspeed_kmh=wind,
                retrieved_at=now_utc.isoformat(),
                apparent_temperature_c=apparent,
                temp_min_c=t_min,
                temp_max_c=t_max,
                pm2_5=pm2_5,
                pm10=pm10,
                place=cache_place,
                country_code=country_code,
                sunrise=sunrise,
                sunset=sunset,
                humidity_pct=humidity,
                wind_gusts_kmh=gusts,
            )
            snapshot.weather_change = _describe_weather_change(prior_same_place, snapshot)

            DATA_DIR.mkdir(parents=True, exist_ok=True)
            from .storage import write_json
            write_json(WEATHER_CACHE_FILE, asdict(snapshot))
            return snapshot
    except Exception:
        return WeatherSnapshot(
            temperature_c=0.0,
            description="unavailable",
            is_raining=False,
            is_snowing=False,
            windspeed_kmh=6.0,
            retrieved_at=now_utc.isoformat(),
            place=cache_place,
            country_code=country_code,
        )


def build_environment_context(
    hours_since_last_post: float = 8.0,
    hours_since_last_action: float = 3.0,
    posts_today: int = 0,
    replies_today: int = 0,
    dms_today: int = 0,
    likes_today: int = 0,
) -> EnvironmentContext:
    """Builds a complete EnvironmentContext snapshot adapted to her current public place (active trip or home)."""
    place = _active_public_place()
    at_home = not place
    if at_home:
        try:
            from .memory_store import memory_store
            place = memory_store.home_place()
        except Exception as error:
            hidden("place", error)
            place = ""

    location_info = resolve_location(place) if place else None
    weather_place = ""
    if at_home and not location_info:
        weather_place, location_info = _time_zone_city()
    if location_info:
        if at_home:
            keep_home_clock(location_info)
        now_local, tz_label = get_local_datetime(place, location_info=location_info)
        weather = fetch_weather(weather_place or place, location_info=location_info)
        lat = float(location_info.get("lat") or 0.0)
        from . import holidays
        country = str(location_info.get("country_code") or "").upper()
        holiday = holidays.on(now_local.date(), country)
        upcoming_hol = holidays.upcoming(now_local.date(), country)
        local_tz_name = str(location_info.get("timezone") or tz_label)
        time_display = f"{now_local.strftime('%H:%M')} {tz_label}"
        twilight = daylight_note(weather, now_local)
    else:
        # Offline/test, geocoder unavailable, or no home chosen yet: her own clock all the same, and no invented weather.
        now_local = home_now()
        weather = WeatherSnapshot(0.0, "unavailable", False, False, 0.0, now_local.isoformat(), place=place or "")
        lat = 0.0
        holiday = None
        upcoming_hol = None
        local_tz_name = str(home_timezone())
        time_display = f"{now_local:%H:%M} {now_local.tzname() or local_tz_name}"
        twilight = ""

    weekday_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_str = weekday_names[now_local.weekday()]
    is_weekend = now_local.weekday() in (5, 6)
    circadian = get_circadian_phase(now_local.hour)
    season = get_season(now_local.month, latitude=lat if location_info else None)

    from .state_manager import state_manager
    state_desc = state_manager.format_prompt_state()

    return EnvironmentContext(
        local_time_iso=now_local.isoformat(),
        local_time_display=time_display,
        date_display=now_local.strftime("%Y-%m-%d"),
        day_of_week=weekday_str,
        is_weekend=is_weekend,
        circadian_phase=circadian,
        season=season,
        holiday_note=holiday,
        weather=weather,
        hours_since_last_post=hours_since_last_post,
        hours_since_last_action=hours_since_last_action,
        posts_today=posts_today,
        replies_today=replies_today,
        dms_today=dms_today,
        likes_today=likes_today,
        city_texture="",
        internal_state_desc=state_desc,
        local_place=place,
        local_timezone=local_tz_name,
        daylight_note=twilight,
        upcoming_holiday=upcoming_hol,
        weather_place=weather_place,
    )
