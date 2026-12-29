"""What each model costs and can do, from OpenRouter's own public list. Nothing about a model is written in code.

The list is read once a day. ``model_catalog.json`` next to this file is the last list bundled with the code, used until
the first live read; ``python -m agent.model_catalog MODEL ...`` renews it, adding the models named.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from . import local_llm
from .config import DATA_DIR, config
from .context_engine import _is_offline_or_test as offline, parse_utc
from .storage import write_json

BUNDLED = Path(__file__).with_name("model_catalog.json")
REFRESH_AFTER = dt.timedelta(days=1)
RETRY_AFTER = dt.timedelta(hours=1)
LONG_THINKING = {"high", "xhigh", "max"}


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _price(pricing: Dict[str, Any]) -> Dict[str, float]:
    return {"input_per_m": round(float(pricing["prompt"]) * 1_000_000, 6),
            "output_per_m": round(float(pricing["completion"]) * 1_000_000, 6)}


def _compact(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The few facts used here, or None for an entry without a usable price."""
    try:
        pricing = entry["pricing"]
        price = _price(pricing)
        if min(price.values()) < 0:  # routers have no price of their own
            return None
        thinking = entry.get("reasoning") or {}
        levels = [str(level) for level in thinking.get("supported_efforts") or []]
        return {
            **price,
            "long_prompt": [{"over": int(o["min_prompt_tokens"]), **_price(o)} for o in pricing.get("overrides") or []
                            if o.get("min_prompt_tokens") and "prompt" in o and "completion" in o],
            "keeps_an_hour": "input_cache_write_1h" in pricing,
            "thinks": bool(thinking.get("mandatory") or (levels and thinking.get("default_enabled") is not False)),
            "levels": levels,
            "default_level": thinking.get("default_effort"),
            "temperature": "temperature" in (entry.get("supported_parameters") or []),
            "sees": "image" in ((entry.get("architecture") or {}).get("input_modalities") or []),
        }
    except (KeyError, TypeError, ValueError):
        return None


def _download() -> Dict[str, Any]:
    request = urllib.request.Request(f"{config.openrouter_base_url.rstrip('/')}/models", headers={"User-Agent": "PersonaBase/1.0"})
    with urllib.request.urlopen(request, timeout=15) as answer:
        rows = json.loads(answer.read().decode("utf-8"))["data"]
    found = {row["id"]: _compact(row) for row in rows if isinstance(row, dict) and row.get("id")}
    found = {name: facts for name, facts in found.items() if facts}
    if not found:
        raise ValueError("empty model list")
    return {"read_at": _now().isoformat(), "models": found}


class ModelCatalog:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else DATA_DIR / "model_catalog.json"
        self._bundled = json.loads(BUNDLED.read_text(encoding="utf-8"))
        self._live: Dict[str, Any] = {}
        self._tried: Optional[dt.datetime] = None

    def _list(self) -> Dict[str, Any]:
        if not self._live and self.path.exists():
            try:
                stored = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(stored.get("models"), dict):
                    self._live = stored
            except (ValueError, OSError, AttributeError):
                print("[Models] The stored model list is unreadable; the bundled one is used.")
        return self._live

    def refresh(self) -> None:
        """Read the live list when the stored one is a day old. A failed read keeps what is known."""
        now = _now()
        read_at = parse_utc(self._list().get("read_at"))
        if offline() or (read_at and now - read_at < REFRESH_AFTER) or (self._tried and now - self._tried < RETRY_AFTER):
            return
        self._tried = now
        try:
            self._live = _download()
            write_json(self.path, self._live)
        except Exception as exc:
            print(f"[Models] The live model list was not read: {type(exc).__name__}")

    def get(self, model: str) -> Dict[str, Any]:
        """The facts about a model, or {} when nothing is known. Also found without its maker or with a routing suffix."""
        name = str(model or "")
        if local_llm.is_local(name):
            return local_llm.facts(name)
        for models in (self._list().get("models") or {}, self._bundled["models"]):
            for wanted in (name, name.split(":", 1)[0]):
                if wanted in models:
                    return models[wanted]
                if wanted and "/" not in wanted:
                    match = next((facts for key, facts in models.items() if key.split("/", 1)[-1] == wanted), None)
                    if match:
                        return match
        return {}

    def price(self, model: str, prompt_tokens: int = 0) -> Dict[str, float]:
        """Dollars per million tokens. An unknown model counts as the dearest bundled one, never as a cheap one."""
        facts = self.get(model) or max(self._bundled["models"].values(), key=lambda f: (f["output_per_m"], f["input_per_m"]))
        for tier in sorted(facts.get("long_prompt") or [], key=lambda t: t["over"], reverse=True):
            if prompt_tokens > tier["over"]:
                facts = tier
                break
        return {"input_per_m": facts["input_per_m"], "output_per_m": facts["output_per_m"]}

    def thinking(self, model: str, wanted: Optional[str] = None) -> Optional[str]:
        """The thinking level to ask for, or None to leave the model as it is.

        ``wanted`` is used when the model has it (else its shortest one). Without it, only a model that would think long
        about every short text is held back, to ``TEXT_EFFORT``.
        """
        facts = self.get(model)
        raw_levels = list(facts.get("levels") or [])
        if wanted == "none":
            return "none" if "none" in raw_levels else None
        levels = [level for level in raw_levels if level != "none"]
        if not facts:
            return wanted
        if not levels or not (wanted or (facts["thinks"] and facts.get("default_level") in LONG_THINKING)):
            return None
        wanted = wanted or config.text_effort
        if wanted in levels:
            return wanted
        rank = ("minimal", "low", "medium", "high", "xhigh", "max")
        return min(levels, key=lambda lv: rank.index(lv) if lv in rank else len(rank))


catalog = ModelCatalog()


if __name__ == "__main__":
    fresh = _download()["models"]
    names = sorted(set(json.loads(BUNDLED.read_text(encoding="utf-8"))["models"]) | set(sys.argv[1:]))
    BUNDLED.write_text(json.dumps({"read_at": _now().isoformat(), "models": {n: fresh[n] for n in names if n in fresh}},
                                  indent=1) + "\n", encoding="utf-8")
    print("Bundled:", ", ".join(n for n in names if n in fresh))
    print("Not listed any more:", ", ".join(n for n in names if n not in fresh) or "none")
