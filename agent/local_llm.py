"""Text models on the owner's own computer: LM Studio, llama.cpp's server, Ollama, or anything else that speaks the same way.

A model whose name starts with ``local/`` is asked at ``LOCAL_LLM_URL``; ``LOCAL_LLM_MODEL`` puts one in every place that is not
set otherwise. Such a call needs no key, costs nothing and is not in the ledger. What it cannot answer never goes on to a model
elsewhere (``in_turn``): who chose a local model for the private chat did not choose to send it out when that model is down.
"""
from __future__ import annotations

import ipaddress
import json
import re
import time
import urllib.request
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlsplit

LOCAL = "local/"
USUAL = ("http://127.0.0.1:1234/v1", "http://127.0.0.1:8080/v1", "http://127.0.0.1:11434/v1")  # LM Studio, llama.cpp, Ollama
# Every setting that names a text model, as in .env; the field in agent/config.py is the same in small letters.
ROLES = ("ORCHESTRATOR_MODEL", "OPERATOR_TEXT_MODEL", "FEELINGS_MODEL", "PEOPLE_MODEL", "CLASSIFIER_MODEL", "VISION_MODEL",
         "FALLBACK_TEXT_MODEL", "POST_TEXT_MODEL", "PRIMARY_TEXT_MODEL", "REPLY_TEXT_MODEL")
KNOWN_FOR = 600  # seconds that what a server said about its models is used again
SILENT_FOR = 30  # and a server that did not answer is left alone
ENOUGH = 32_768  # tokens a model should be loaded with: her decisions come with much of her life
SHORTEST_TOKEN = 5  # characters; no usual text has longer tokens than this on average
_NAMES_AT_HOME = (".local", ".lan", ".home", ".internal", ".home.arpa", ".localhost")
_seen: Dict[str, tuple] = {}


def is_local(model: Any) -> bool:
    return str(model or "").startswith(LOCAL)


def bare(model: str) -> str:
    """The name the server itself uses."""
    return str(model or "").strip().removeprefix(LOCAL)


def in_turn(models: Iterable[str]) -> List[str]:
    """The models to try, in order. After a local one only local ones follow."""
    order: List[str] = []
    for model in dict.fromkeys(m for m in models if m):
        if is_local(model) or not any(is_local(m) for m in order):
            order.append(model)
    return order


def address(given: Any) -> str:
    """The address as it is used, or "" for anything that is not in the owner's own network: chats would go there unencrypted."""
    text = str(given or "").strip()
    if text and "://" not in text:
        text = "http://" + text
    try:
        parts = urlsplit(text)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https") or not host or parts.username or parts.query or parts.fragment:
        return ""
    try:
        at_home = not ipaddress.ip_address(host).is_global
    except ValueError:
        at_home = re.fullmatch(r"[a-z0-9.-]+", host) is not None and ("." not in host or host.endswith(_NAMES_AT_HOME))
    if not at_home:
        return ""
    where = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{where}{f':{port}' if port else ''}{parts.path.rstrip('/') or '/v1'}"


def needs_openrouter(env: Dict[str, str]) -> bool:
    """Whether any step still runs at OpenRouter with these settings."""
    everywhere = bool((env.get("LOCAL_LLM_MODEL") or "").strip())
    return any(not is_local(env[name]) if (env.get(name) or "").strip() else not everywhere and name != "REPLY_TEXT_MODEL" for name in ROLES)


def used(env: Dict[str, str]) -> List[str]:
    """The local models these settings name, by the server's own names."""
    named = [env.get("LOCAL_LLM_MODEL") or ""] + [env.get(name) or "" for name in ROLES if is_local(env.get(name))]
    return list(dict.fromkeys(bare(n) for n in named if bare(n)))


# --- What a server says about itself ---

def _ask(url: str, body: Optional[dict] = None) -> Optional[dict]:
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=3) as answer:
            found = json.loads(answer.read(4_000_000))
        return found if isinstance(found, dict) else None
    except Exception:
        return None


def _rows(found: Optional[dict], name: str) -> List[dict]:
    rows = (found or {}).get(name)
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def look(url: str) -> Optional[Dict[str, Any]]:
    """{app, url, models: [{id, sees, context}]}, or None when nobody answers. ``context``: tokens it can hold as it is loaded now; None is unknown."""
    root = url.removesuffix("/v1")
    studio = _rows(_ask(root + "/api/v0/models"), "data")
    if studio:
        return {"app": "LM Studio", "url": url, "models": [
            {"id": str(m["id"]), "sees": m.get("type") == "vlm", "context": m.get("loaded_context_length") if m.get("state") == "loaded" else None}
            for m in studio if m.get("id") and m.get("type") != "embeddings"]}
    listed = [str(m["id"]) for m in _rows(_ask(url + "/models"), "data") if m.get("id")]
    if not listed:
        return None
    props = _ask(root + "/props")
    if props and isinstance(props.get("default_generation_settings"), dict):
        sees, context = bool((props.get("modalities") or {}).get("vision")), props["default_generation_settings"].get("n_ctx")
        return {"app": "llama.cpp", "url": url, "models": [{"id": name, "sees": sees, "context": context} for name in listed]}
    ollama = [str(m["name"]) for m in _rows(_ask(root + "/api/tags"), "models") if m.get("name")]
    if ollama:
        loaded = {m.get("name"): m.get("context_length") for m in _rows(_ask(root + "/api/ps"), "models")}
        return {"app": "Ollama", "url": url, "models": [
            {"id": name, "sees": "vision" in ((_ask(root + "/api/show", {"model": name}) or {}).get("capabilities") or []), "context": loaded.get(name)}
            for name in ollama]}
    return {"app": "", "url": url, "models": [{"id": name, "sees": None, "context": None} for name in listed]}


def find(also: str = "") -> List[Dict[str, Any]]:
    """The servers that answer: at the usual places, and at the address given."""
    return [found for found in (look(url) for url in dict.fromkeys(filter(None, (address(also), *USUAL)))) if found]


def forget() -> None:
    _seen.clear()


def called(models: List[Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    """The model with this name. Ollama lists one that was named without a tag as NAME:latest."""
    return next((m for wanted in (name, name + ":latest") for m in models if m["id"] == wanted), None)


def about(model: str, fresh: bool = False) -> Dict[str, Any]:
    """{sees, context} of a local model, as far as its server says. Never asks offline."""
    from .config import config
    from .context_engine import _is_offline_or_test
    from .runtime import MODE
    url = config.local_llm_url
    if not url or (_is_offline_or_test() if MODE.get() != "live" else False):
        return {}
    when, found = _seen.get(url, (None, None))
    if when is None or fresh or time.monotonic() - when > (KNOWN_FOR if found else SILENT_FOR):
        found = look(url)
        _seen[url] = (time.monotonic(), found)
    models = (found or {}).get("models") or []
    return called(models, bare(model)) or (models[0] if len(models) == 1 else {})  # a server with one model answers with it, whatever it is called


def facts(model: str) -> Dict[str, Any]:
    """The same facts as agent/model_catalog.py has about a model at OpenRouter."""
    return {"input_per_m": 0.0, "output_per_m": 0.0, "long_prompt": [], "keeps_an_hour": False, "thinks": False, "levels": [], "default_level": None,
            "temperature": True, "sees": about(model).get("sees") is True}


def too_long(model: str, characters: int) -> int:
    """The tokens the loaded model can hold when that is surely too few for this prompt, else 0."""
    context = about(model).get("context")
    if not context:  # known only once the model is loaded, which a question to it does
        context = about(model, fresh=True).get("context")
    return int(context) if context and characters / SHORTEST_TOKEN > int(context) else 0


def without_thoughts(text: str) -> str:
    """Some servers leave a model's thinking in its answer, often without its beginning. Thinking that never ended has no answer after it."""
    before, ended, answer = (text or "").partition("</think>")
    begun = before.lstrip().startswith("<think>")
    if ended and (begun or "<think>" not in before):
        return answer.strip()
    return "" if begun else (text or "").strip()
