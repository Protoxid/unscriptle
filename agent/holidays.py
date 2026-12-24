"""Public holidays where she lives: from holidays.json, and from a public list for countries or years it does not cover.

The file comes first because the public list is wrong for some countries (for Korea it moves days to their substitute date).
"""
import datetime as dt
import json
import pathlib
import urllib.request
from typing import Optional

from .config import DATA_DIR
from .diagnostics import hidden
from .storage import read_json, write_json

KNOWN = json.loads((pathlib.Path(__file__).resolve().parent / "holidays.json").read_text(encoding="utf-8"))
CACHE_FILE = DATA_DIR / "holidays_cache.json"
RETRY_AFTER = dt.timedelta(hours=1)
_failed: dict = {}  # {country and year: when the lookup last failed}
LOOKUP = "https://date.nager.at/api/v3/PublicHolidays/{year}/{country}"  # gets only the year and the country


def _offline() -> bool:
    from .context_engine import _is_offline_or_test
    return _is_offline_or_test()


def _fetch(country: str, year: int) -> list:
    with urllib.request.urlopen(LOOKUP.format(year=year, country=country), timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def _looked_up(country: str, year: int) -> dict:
    """{date: name} from the public list, asked once per country and year."""
    key = f"{country}-{year}"
    now = dt.datetime.now(dt.timezone.utc)
    if key in _failed and now - _failed[key] < RETRY_AFTER:
        return {}
    try:
        kept = read_json(CACHE_FILE, {})
        if key not in kept and not _offline():
            days: dict = {}
            for row in _fetch(country, year):
                name, local = str(row["name"]), str(row.get("localName") or "")
                days[row["date"]] = name if not local or local == name else f"{name} ({local})"
            kept[key] = days
            write_json(CACHE_FILE, kept)
        return kept.get(key) or {}
    except Exception as error:
        hidden("place", error)
        _failed[key] = now
        return {}


def on(day: dt.date, country: str) -> Optional[str]:
    """The holiday on ``day`` in the country (two-letter code), or None."""
    if not country:
        return None
    known = KNOWN.get(country, {})
    names = [known.get("every_year", {}).get(f"{day:%m-%d}")]
    dated = known.get("dated", {})
    if any(d.startswith(f"{day.year}-") for d in dated):
        names.append(dated.get(day.isoformat()))
    elif not names[0]:
        names.append(_looked_up(country, day.year).get(day.isoformat()))
    return " / ".join(n for n in names if n) or None


def upcoming(day: dt.date, country: str, days_ahead: int = 3) -> Optional[str]:
    """The next holiday 1..days_ahead days away, or None (also when ``day`` is one)."""
    if on(day, country):
        return None
    for offset in range(1, days_ahead + 1):
        name = on(day + dt.timedelta(days=offset), country)
        if name:
            return f"tomorrow: {name}" if offset == 1 else f"in {offset} days: {name}"
    return None
