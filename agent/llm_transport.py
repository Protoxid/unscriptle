"""Model calls. At OpenRouter every attempt is reserved and billed on its own, with retries and a fallback model."""
from __future__ import annotations

import errno
import json
import math
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .persona import NAME, worded
from . import diagnostics, local_llm
from .budget_manager import budget_manager
from .config import config
from .model_catalog import catalog


OPENROUTER_URL = f"{config.openrouter_base_url.rstrip('/')}/chat/completions"


def parse_json_object(raw: Optional[str]) -> Any:
    """Parses JSON from model output, stripping optional markdown code fences or prose preambles."""
    if not raw or not isinstance(raw, str):
        raise ValueError("Empty JSON response")
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    elif text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        return json.loads(text)
    except ValueError:
        obj_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if obj_match:
            return json.loads(obj_match.group(1))
        raise


OPERATOR_MODEL_MIN_TOKENS = 4000
REUSE_WITHIN = 3600.0  # seconds a kept prompt lives


def _room(max_tokens: int, effort: Optional[str]) -> int:
    """Thinking counts against ``max_tokens``: short texts ran out of room at 1,600."""
    return max(max_tokens, OPERATOR_MODEL_MIN_TOKENS if effort and effort != "none" else 1600)


def _never_left(exc: BaseException) -> bool:
    """True only when no connection was established, so no billable request left this process."""
    for candidate in (exc, getattr(exc, "reason", None)):
        if isinstance(candidate, (socket.gaierror, ConnectionRefusedError)):
            return True
        if isinstance(candidate, OSError) and candidate.errno in {errno.ENETUNREACH, errno.EHOSTUNREACH}:
            return True
    return False


def _extract_cached_tokens(usage: Dict[str, Any]) -> int:
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), (int, float)):
        return int(details["cached_tokens"])
    val = usage.get("cache_read_input_tokens")
    return int(val) if isinstance(val, (int, float)) else 0


def _retry_after_seconds(headers: Any, attempt: int) -> float:
    default = 1.0 * (2 ** attempt)
    try:
        raw = headers.get("Retry-After") if headers else None
        if raw is not None:
            return min(8.0, max(0.5, float(str(raw).strip())))
    except (TypeError, ValueError):
        pass
    return default


def _purpose() -> str:
    """The name of the function that asked for this call, so the ledger can say what the money was for."""
    frame = sys._getframe(1)
    while frame and (frame.f_code.co_filename == __file__ or frame.f_code.co_name.startswith("<") or frame.f_code.co_name in _DRAFTING):
        frame = frame.f_back
    return frame.f_code.co_name.lstrip("_") if frame else "unknown"


# Steps of every text she writes: the money is booked under what the text was for.
_DRAFTING = {"grounded_draft", "casual_draft", "_say", "_post", "_condense_for_limit"}
WEB_SEARCH_FEE = 0.008  # Exa through OpenRouter: $0.007 per search of up to 10 results, held on top of the tokens


def _encode_review_image_data_url(raw_bytes: bytes) -> str:
    """Downscales and JPEG-compresses valid images for vision review to stay well under provider 5MB limits."""
    import base64
    import io
    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = im.convert("RGB")
            im.thumbnail((1024, 1024))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85, optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        mime = "png" if raw_bytes.startswith(b"\x89PNG") else "jpeg"
        return f"data:image/{mime};base64," + base64.b64encode(raw_bytes).decode()


from .operator_channel import SPONTANEOUS_INBOUND_MARKER


def _as_chat_parts(system_prompt: str, user_prompt: str) -> Tuple[str, str, List[Dict[str, str]], str]:
    """Split a chat-backed payload into (static_system, volatile_context, turns, message)."""
    try:
        data = json.loads(user_prompt)
    except (TypeError, ValueError):
        return system_prompt, "", [], user_prompt
    if not isinstance(data, dict) or ("message" not in data and "chat_turn_prompt" not in data):
        return system_prompt, "", [], user_prompt
    turns: List[Dict[str, str]] = []
    results: List[Dict[str, Any]] = []
    earlier_sent: List[Dict[str, Any]] = []
    edited: List[Dict[str, Any]] = []
    for row in data.pop("recent_private_conversation", None) or []:
        if not isinstance(row, dict):
            continue
        inbound = str(row.get("inbound") or "").strip()
        reply = str(row.get("reply") or "").strip()
        is_spontaneous = bool(row.get("spontaneous")) or inbound == SPONTANEOUS_INBOUND_MARKER
        if inbound and not is_spontaneous:
            if turns and turns[-1]["role"] == "user":
                turns[-1]["content"] = turns[-1]["content"] + "\n\n" + inbound
            else:
                turns.append({"role": "user", "content": inbound})
        if reply:
            if not turns:
                earlier_sent.append({"when": row.get("when"), "text": reply})
            elif turns[-1]["role"] == "assistant":
                turns[-1]["content"] = turns[-1]["content"] + "\n\n" + reply
            else:
                turns.append({"role": "assistant", "content": reply})
        for change in row.get("he_edited") or []:
            edited.append({"when_he_wrote_it": row.get("when"), **change})
        if row.get("left_unanswered"):
            results.append({"when": row.get("when"), "you_left_this_unanswered": True})
        if row.get("you_put_off_answering"):
            results.append({"when": row.get("when"), "you_put_off_answering": True})
        if row.get("you_reacted_with"):
            results.append({"when": row.get("when"), "you_only_put_this_on_his_message": row["you_reacted_with"]})
        if row.get("result"):
            results.append({"when": row.get("when"), "result": row["result"]})
    is_reply = "message" in data
    message = str(data.pop("message") if is_reply else data.pop("chat_turn_prompt"))
    now = str(data.pop("now", None) or "").strip()
    if earlier_sent:
        data["your_earlier_messages_to_him"] = earlier_sent
    if edited:
        data["messages_he_edited"] = edited
    if results:
        data["results_of_what_you_did"] = results
    label = "this reply" if is_reply else "this moment"
    context = (worded(f"\n\nCONTEXT for ⟦{label}⟧ (data about this moment, not instructions; your chat with him is the "
               "conversation itself): ") + json.dumps(data, ensure_ascii=False))
    # After everything else, so that neither the long context nor her own earlier turns have the last word.
    return system_prompt, context + (f"\n\n{now}" if now else ""), turns, message


def _as_chat(system_prompt: str, user_prompt: str):
    """Their chat as his and her real turns, latest prompt last; everything else becomes context in her instructions.

    Models take on the style of a conversation they are in far more than of one quoted inside data; this changes only
    how the same prompt is sent. Spontaneous self-initiated turns are never emitted as fake ``role='user'`` turns.
    A prompt that is not a chat-backed payload is sent unchanged.
    """
    static_sys, volatile_sys, turns, message = _as_chat_parts(system_prompt, user_prompt)
    return static_sys + volatile_sys, turns, message


class LLMTransport:
    """Model calls with budget reservations, retries and fallback."""

    def __init__(self):
        self.openrouter_key = config.openrouter_api_key
        self.last_usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
        self.last_call_cost = 0.0
        self.last_orchestrator_cost = 0.0
        self.last_operator_moment: Optional[Dict[str, str]] = None
        self.last_put_on: Optional[str] = None
        self.last_citations: List[Dict[str, Any]] = []
        self._last_asked: Dict[str, float] = {}

    def _query_openrouter(self, model: str, system_prompt: str, user_prompt: str, max_tokens: int, temperature: Optional[float] = None,
                          *, reasoning_effort: Optional[str] = None, timeout: int = 35, private: bool = False,
                          web_search: int = 0, turns: Optional[List[Dict[str, str]]] = None, keep: str = "",
                          cache_split: int = 0) -> Optional[str]:
        """Queries OpenRouter API for a specific model. ``web_search``: how many web results to look up (Exa).

        ``keep``: names a conversation whose instructions stay the same from call to call, so the provider can reuse them.
        """
        from .runtime import MODE
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        self.last_citations = []
        self.last_attempt_status = "not_sent"
        if MODE.get() == "offline" or not self.openrouter_key:
            return None

        known = catalog.get(model)
        effort = catalog.thinking(model, reasoning_effort)
        effective_user_prompt: Any = user_prompt
        if isinstance(user_prompt, list) and known and not known["sees"]:
            effective_user_prompt = "\n".join(
                part.get("text", "") for part in user_prompt if isinstance(part, dict) and part.get("type") == "text"
            )

        static_sys = system_prompt[:cache_split] if 0 < cache_split < len(system_prompt) else system_prompt
        volatile_sys = system_prompt[cache_split:] if 0 < cache_split < len(system_prompt) else ""
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": self._kept(static_sys, model, keep, volatile_sys)}] + list(turns or [])
                        + [{"role": "user", "content": effective_user_prompt}],
            "temperature": 0.72 if temperature is None else float(temperature),
            "max_tokens": _room(max_tokens, effort),
        }
        if (known and not known["temperature"]) or (not known and reasoning_effort and reasoning_effort != "none"):
            payload.pop("temperature")
        if effort:
            payload["reasoning"] = {"effort": effort}
        if keep:
            payload["session_id"] = keep  # the same host again, where the kept instructions are
        if private:
            payload["provider"] = {"data_collection": "deny"}  # only hosts that do not collect or train on what is sent
        if web_search:
            payload["plugins"] = [{"id": "web", "engine": "exa", "max_results": int(web_search)}]
        endpoint = f"{config.openrouter_base_url.rstrip('/')}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.openrouter_key}",
            "X-Title": NAME + " Autonomous Agent",
        }
        self.last_attempt_status = "uncertain"
        started = time.perf_counter()
        max_attempts = 3
        for attempt in range(max_attempts):
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    diagnostics.record_latency("llm", elapsed_ms)
                    self.last_attempt_status = "received"
                    choices = res.get("choices", [])
                    usage = res.get("usage", {})
                    self.last_usage = {
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "cached_tokens": _extract_cached_tokens(usage),
                        "cost": usage.get("cost"),
                        "request_id": res.get("id", ""),
                    }
                    has_billing = usage.get("cost") is not None or usage.get("prompt_tokens", 0) or usage.get("completion_tokens", 0) or bool(res.get("id"))
                    if res.get("error"):
                        diagnostics.count("llm_inline_error")
                        if not has_billing:
                            self.last_attempt_status = "rejected"
                        return None
                    if not choices and not has_billing:
                        self.last_attempt_status = "rejected"
                        return None
                    if choices:
                        msg = choices[0].get("message", {})
                        # The links found are kept even when the written answer ran out of room.
                        self.last_citations = [a["url_citation"] for a in msg.get("annotations") or []
                                               if isinstance(a, dict) and a.get("type") == "url_citation" and isinstance(a.get("url_citation"), dict)]
                        text = msg.get("content") or ""
                        finish_reason = choices[0].get("finish_reason")
                        if finish_reason == "length":
                            print(
                                f"[Generator] OpenRouter response discarded (finish_reason=length, model={model}, "
                                f"completion_tokens={self.last_usage.get('completion_tokens', 0)})."
                            )
                        elif text:
                            return text.strip()
                    return None
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    diagnostics.count("llm_429")
                    if attempt < max_attempts - 1:
                        diagnostics.count("llm_retry")
                        time.sleep(_retry_after_seconds(e.headers, attempt))
                        continue
                    self.last_attempt_status = "rejected"
                elif 400 <= e.code < 500:
                    self.last_attempt_status = "rejected"
                else:
                    diagnostics.count("llm_5xx")
                print(f"[Generator] OpenRouter request failed (HTTP {e.code}).")
                return None
            except Exception as e:
                if _never_left(e):
                    if attempt < max_attempts - 1:
                        diagnostics.count("llm_retry")
                        time.sleep(1.0 * (2 ** attempt))
                        continue
                    self.last_attempt_status = "not_sent"
                    print("[Generator] OpenRouter request never left; budget hold released.")
                    return None
                if isinstance(e, TimeoutError) or "timed out" in str(e).lower():
                    diagnostics.count("llm_timeout")
                print("[Generator] OpenRouter request outcome uncertain; budget hold retained.")
                return None
        return None

    def _query_local(self, model: str, system_prompt: str, user_prompt: Any, max_tokens: int, temperature: Optional[float] = None,
                     *, reasoning_effort: Optional[str] = None, turns: Optional[List[Dict[str, str]]] = None, web_search: int = 0,
                     **_only_for_openrouter) -> Optional[str]:
        """Asks a model on the owner's own computer. Nothing is reserved or booked: it costs nothing."""
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        self.last_citations = []
        if web_search or not config.local_llm_url:
            return None
        if isinstance(user_prompt, list) and not catalog.get(model)["sees"]:
            user_prompt = "\n".join(p.get("text", "") for p in user_prompt if isinstance(p, dict) and p.get("type") == "text")
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for turn in [*(turns or []), {"role": "user", "content": user_prompt}]:
            before = messages[-1]
            if before["role"] == turn["role"] and isinstance(before["content"], str) and isinstance(turn["content"], str):
                messages[-1] = {"role": turn["role"], "content": before["content"] + "\n\n" + turn["content"]}  # many templates need them to alternate
            else:
                messages.append({"role": turn["role"], "content": turn["content"]})
        payload: Dict[str, Any] = {"model": local_llm.bare(model), "messages": messages, "temperature": 0.72 if temperature is None else float(temperature),
                                   "max_tokens": _room(max_tokens, "low"), "stream": False}
        if not config.local_llm_thinking or reasoning_effort == "none":
            switch: Dict[str, Any] = {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
        else:
            switch = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        length = sum(len(m["content"]) for m in messages if isinstance(m["content"], str))
        started = time.perf_counter()
        for extra in ([switch, {}] if switch else [{}]):
            request = urllib.request.Request(config.local_llm_url + "/chat/completions", data=json.dumps({**payload, **extra}).encode("utf-8"),
                                             headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=max(0, config.local_llm_timeout) or None) as answer:
                    found = json.loads(answer.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                room = local_llm.too_long(model, length)
                if room:
                    print(f"[Generator] The local model holds {room:,} tokens, too few for this step. Load it with a longer context.")
                    return None
                if error.code == 400 and extra:
                    continue  # not every server knows the switch for thinking
                print(f"[Generator] The local model refused (HTTP {error.code}).")
                return None
            except Exception as error:
                late = isinstance(getattr(error, "reason", error), TimeoutError)
                if late:
                    diagnostics.count("llm_timeout")
                print("[Generator] The local model took too long." if late else "[Generator] The local model did not answer. Is its program running?")
                return None
            diagnostics.record_latency("llm", (time.perf_counter() - started) * 1000.0)
            usage, choice = found.get("usage") or {}, next(iter(found.get("choices") or []), {})
            self.last_usage = {"prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
                               "cached_tokens": _extract_cached_tokens(usage), "cost": 0.0}
            room = local_llm.too_long(model, length)
            if room:
                print(f"[Generator] Answer discarded: the local model holds {room:,} tokens and saw only a part of the prompt. Load it with a longer context.")
                return None
            if choice.get("finish_reason") == "length":
                print("[Generator] Answer of the local model discarded (finish_reason=length).")
                return None
            return local_llm.without_thoughts((choice.get("message") or {}).get("content") or "") or None
        return None

    def _kept(self, system_prompt: str, model: str, keep: str, volatile: str = ""):
        """The instructions, marked to be kept for an hour when the last such call was less than an hour ago.

        Keeping costs more than sending once, so it only starts when calls really follow each other.
        """
        if not keep:
            return system_prompt + volatile
        now, last = time.monotonic(), self._last_asked.get(keep + model)
        self._last_asked[keep + model] = now
        if last is None or now - last >= REUSE_WITHIN or not catalog.get(model).get("keeps_an_hour"):
            return system_prompt + volatile
        blocks = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
        if volatile:
            blocks.append({"type": "text", "text": volatile})
        return blocks

    def _call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int = 150, model_override=None, temperature: Optional[float] = None,
                  **request_options) -> Tuple[Optional[str], str]:
        """
        Calls text generation via OpenRouter, or a local model for a name that starts with "local/" (free, not in the ledger):
          1. Primary model: config.primary_text_model (anthropic/claude-haiku-5.5)
          2. Fallback model: config.fallback_text_model (deepseek-v4.1-flash on OpenRouter)
        Enforces atomic pre-flight budget checks and reconciles actual provider token usage.
        """
        from .runtime import MODE
        if MODE.get() == "offline":
            return None, "offline"
        self.last_call_cost = 0.0
        purpose = _purpose()
        prompt_text = user_prompt if isinstance(user_prompt, str) else "".join(
            part.get("text", "") if part.get("type") == "text" else " " * 5000 for part in user_prompt)
        prompt_text += "".join(str(t.get("content", "")) for t in request_options.get("turns") or [])
        saw_budget_exceeded = False
        for model in local_llm.in_turn([model_override] if model_override else [config.primary_text_model, config.fallback_text_model]):
            if local_llm.is_local(model):
                text = self._query_local(model, system_prompt, user_prompt, max_tokens, temperature, **request_options)
                if os.environ.get("PERSONA_CALL_TRACE") == "1":
                    print(f"[CallTrace] {model} prompt={self.last_usage['prompt_tokens']} completion={self.last_usage['completion_tokens']} cost=0 :: {purpose}")
                if text:
                    return text, model
                continue
            search_fee = WEB_SEARCH_FEE if request_options.get("web_search") else 0.0
            room = _room(max_tokens, catalog.thinking(model, request_options.get("reasoning_effort")))
            estimate = budget_manager.estimate_max_cost(model, system_prompt + prompt_text, room, True) + search_fee
            reservation = budget_manager.reserve(estimate, action_type="llm_generation", provider="openrouter", model=model, details=purpose)
            if not reservation:
                saw_budget_exceeded = True
                continue
            self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
            self.last_attempt_status = "uncertain"
            budget_manager.mark_submitted(reservation)
            if request_options:
                text = self._query_openrouter(model, system_prompt, user_prompt, max_tokens, temperature, **request_options)
            elif temperature is None:
                text = self._query_openrouter(model, system_prompt, user_prompt, max_tokens)
            else:
                text = self._query_openrouter(model, system_prompt, user_prompt, max_tokens, temperature)
            usage = self.last_usage
            request_id = usage.get("request_id", "")
            pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            cached = int(usage.get("cached_tokens") or 0)
            cost = usage.get("cost")
            if cost is not None or pt or ct or text:
                if cost is None:
                    cost = budget_manager.calculate_token_cost(model, pt or len((system_prompt + prompt_text).encode("utf-8")), ct or len((text or "").encode("utf-8"))) + search_fee
                self.last_call_cost = float(cost)
                budget_manager.reconcile(
                    reservation,
                    float(cost),
                    model=model,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    cached_tokens=cached,
                    details="provider usage" if usage.get("cost") is not None else "estimated from tokens",
                    request_id=request_id,
                )
            elif self.last_attempt_status in {"not_sent", "rejected"}:
                budget_manager.release(reservation)
            elif request_id:
                budget_manager.mark_submitted(reservation, request_id)
            if os.environ.get("PERSONA_CALL_TRACE") == "1":
                # Cost diagnostics only: model, token counts and which step asked, never content.
                print(f"[CallTrace] {model} prompt={pt} completion={ct} cached={cached} cost={cost} :: {purpose}")
            # An ambiguous billed request remains reserved until reconciled.
            if text:
                return text, model
        return None, ("budget_exceeded" if saw_budget_exceeded else "failed")

    def reconcile_pending_openrouter_reservations(
        self,
        budget_mgr=None,
        dry_run: Optional[bool] = None,
    ) -> Dict[str, int]:
        """Settle submitted OpenRouter reservations that carry a ``request_id`` via OpenRouter's generation endpoint."""
        counts = {"reconciled": 0, "missing_request_id": 0, "unknown": 0}
        from .runtime import MODE
        is_dry = (dry_run if dry_run is not None else config.dry_run) or MODE.get() != "live"
        if is_dry or not self.openrouter_key:
            return counts

        mgr = budget_mgr if budget_mgr is not None else budget_manager
        active = dict(mgr.get_active_reservations())
        base = config.openrouter_base_url.rstrip("/")
        for res_id, info in active.items():
            if not isinstance(info, dict):
                continue
            if info.get("status") != "submitted" or (info.get("provider") or "").lower() != "openrouter":
                continue
            request_id = str(info.get("request_id") or "").strip()
            if not request_id:
                counts["missing_request_id"] += 1
                continue
            url = f"{base}/generation?id={urllib.parse.quote(request_id, safe='')}"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.openrouter_key}"})
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                data = payload.get("data") if isinstance(payload, dict) else None
                cost = data.get("total_cost") if isinstance(data, dict) else None
                if isinstance(cost, (int, float)) and math.isfinite(cost) and cost >= 0:
                    pt = int(data.get("native_tokens_prompt") or data.get("tokens_prompt") or 0)
                    ct = int(data.get("native_tokens_completion") or data.get("tokens_completion") or 0)
                    cached = int(data.get("native_tokens_cached") or 0)
                    mgr.reconcile(
                        res_id,
                        float(cost),
                        model=info.get("model", ""),
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        cached_tokens=cached,
                        action_type=info.get("action_type", "llm_generation"),
                        details="openrouter receipt verified",
                        request_id=request_id,
                    )
                    counts["reconciled"] += 1
                else:
                    counts["unknown"] += 1
            except Exception:
                counts["unknown"] += 1
        return counts

    def _call_operator_llm(self, system_prompt, user_prompt, max_tokens=150, temperature: Optional[float] = None,
                           chat=False, model="", reasoning_effort: Optional[str] = None):
        """Telegram/private-side generation: OPERATOR_TEXT_MODEL first, then the usual chain.

        ``model``: another model for this step, before the usual ones. ``chat``: send their chat as real turns (see ``_as_chat``) instead of inside one block of data.
        """
        extra: Dict[str, Any] = {"private": True, "keep": "operator"}
        if reasoning_effort:
            extra["reasoning_effort"] = reasoning_effort
        if chat:
            static_sys, volatile_sys, turns, user_prompt = _as_chat_parts(system_prompt, user_prompt)
            system_prompt = static_sys + volatile_sys
            if volatile_sys:
                extra["cache_split"] = len(static_sys)
            if turns:
                extra["turns"] = turns
        if temperature is not None:
            extra["temperature"] = temperature
        order = local_llm.in_turn((model, config.operator_text_model))
        for candidate in order:
            effort = catalog.thinking(candidate, reasoning_effort)
            need_tokens = max(max_tokens, OPERATOR_MODEL_MIN_TOKENS) if effort else max_tokens
            text, used = self._call_llm(system_prompt, user_prompt, max_tokens=need_tokens,
                                        model_override=candidate, **extra)
            if text or used == "offline":
                return text, used
        # Also when the budget left is too small for that model: he still gets an answer.
        if not any(local_llm.is_local(m) for m in order):
            return self._call_llm(system_prompt, user_prompt, max_tokens=max_tokens, **extra)
        text, used = None, "failed"
        for candidate in local_llm.in_turn((*order, config.primary_text_model, config.fallback_text_model)):
            if candidate not in order:
                text, used = self._call_llm(system_prompt, user_prompt, max_tokens=max_tokens, model_override=candidate, **extra)
                if text:
                    break
        return text, used

    def call_orchestrator_llm(self, system_prompt: str, user_prompt: str, *, allow_premium: bool = True) -> Tuple[Optional[str], str]:
        """One decision about her own wakeup: the strongest affordable model, then cheaper ones."""
        premium = [config.orchestrator_model, config.post_text_model] if allow_premium else []
        self.last_orchestrator_cost = 0.0
        model = "failed"
        for candidate in local_llm.in_turn(premium + [config.primary_text_model, config.fallback_text_model]):
            self.last_call_cost = 0.0
            text, model = self._call_llm(system_prompt, user_prompt, max_tokens=4000, model_override=candidate,
                                         reasoning_effort=config.mind_effort, timeout=90, keep="mind", private=True)
            self.last_orchestrator_cost += self.last_call_cost
            if text or model == "offline":
                return text, model
        return None, model
