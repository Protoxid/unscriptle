"""
agent/budget_manager.py — Cost Control & Budget Protection Manager.

Enforces spending caps and monitors API consumption:
  - Atomic budget reservations preventing concurrent overages.
  - Reconciles actual token usage based on provider pricing.
  - Strict single-entry accounting (prevents double charging).
  - Limits daily and monthly dollar budgets.
  - Limits daily image generation counts.
  - Automatic circuit breaker if spending reaches thresholds.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import pathlib
import uuid
from typing import Any, Dict, Optional, Tuple

from .config import DATA_DIR, config
from .model_catalog import catalog
from .storage import write_json, serialized

BUDGET_LEDGER_FILE = DATA_DIR / "budget_ledger.json"
MAX_RECONCILED_IDS = 500



class BudgetManager:
    def __init__(self, ledger_file: pathlib.Path = BUDGET_LEDGER_FILE):
        self.ledger_file = ledger_file
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._ensure_ledger()

    @staticmethod
    def _today() -> str:
        """The date at her home."""
        from .context_engine import home_now
        return home_now().date().isoformat()

    @serialized("ledger_file")
    def _ensure_ledger(self) -> None:
        if not self.ledger_file.exists():
            today_str = self._today()
            initial_data = {
                "current_day": today_str,
                "current_month": today_str[:7],
                "daily_spend_usd": 0.0,
                "monthly_spend_usd": 0.0,
                "daily_images_count": 0,
                "daily_tokens": 0,
                "monthly_tokens": 0,
                "daily_cached_tokens": 0,
                "monthly_cached_tokens": 0,
                "active_reservations": {},
                "history": [],
            }
            write_json(self.ledger_file, initial_data)

    @serialized("ledger_file")
    def _load_ledger(self) -> Dict[str, Any]:
        self._ensure_ledger()
        try:
            data = json.loads(self.ledger_file.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise RuntimeError("Budget ledger unreadable; spending blocked") from exc

        today_str = self._today()
        # After a move west her date can be a day back: that day is not a new one, and its spending stays counted.
        tomorrow = (dt.date.fromisoformat(today_str) + dt.timedelta(days=1)).isoformat()
        if data.get("current_day") == tomorrow:
            today_str = tomorrow
        current_month = today_str[:7]

        # Reset daily spend on a new day
        if data.get("current_day") != today_str:
            data["current_day"] = today_str
            data["daily_spend_usd"] = 0.0
            data["daily_images_count"] = 0
            data["daily_tokens"] = 0
            data["daily_cached_tokens"] = 0

        # Reset monthly spend on new month
        if data.get("current_month") != current_month:
            data["current_month"] = current_month
            data["monthly_spend_usd"] = 0.0
            data["monthly_tokens"] = 0
            data["monthly_cached_tokens"] = 0
            data["month_by_purpose"] = {}

        if "active_reservations" not in data or not isinstance(data["active_reservations"], dict):
            data["active_reservations"] = {}

        # Expire stale reservations (> 15 mins old) from interrupted or crashed runner executions
        now_utc = dt.datetime.now(dt.timezone.utc)
        stale_cutoff = now_utc - dt.timedelta(minutes=15)
        active_res = data["active_reservations"]
        expired_keys = []
        for res_id, res_info in list(active_res.items()):
            ts_str = res_info.get("timestamp")
            if ts_str:
                from .context_engine import parse_utc
                ts = parse_utc(ts_str)
                if ts is None:
                    expired_keys.append(res_id)
                elif ts < stale_cutoff and res_info.get("status") == "held":
                    expired_keys.append(res_id)

        if expired_keys:
            for k in expired_keys:
                print(f"[BudgetManager] Expiring stale reservation {k} from prior interrupted execution.")
                del active_res[k]
            self._save_ledger(data)

        return data

    def _save_ledger(self, data: Dict[str, Any]) -> None:
        write_json(self.ledger_file, data)

    def get_reserved_amount(self) -> float:
        """Returns the total dollar amount currently held under active reservations."""
        data = self._load_ledger()
        return sum(r.get("amount_usd", 0.0) for r in data.get("active_reservations", {}).values())

    def _held(self, data: Dict[str, Any]) -> Tuple[float, float]:
        """Dollars held against (today, this month).

        A sent request whose charge nobody confirmed never expires: a receipt can still settle it. It used up the day it
        was sent on, so from the next day it counts for the month only.
        """
        from .context_engine import home_timezone, parse_utc
        day = min(data["current_day"], self._today())
        today = month = 0.0
        for row in (data.get("active_reservations") or {}).values():
            amount = row.get("amount_usd", 0.0)
            month += amount
            at = parse_utc(row.get("timestamp"))
            if row.get("status") != "submitted" or at is None or at.astimezone(home_timezone()).date().isoformat() >= day:
                today += amount
        return today, month

    def get_active_reservations(self) -> Dict[str, Any]:
        """Returns the dictionary of currently active reservations."""
        data = self._load_ledger()
        return data.get("active_reservations", {})

    def calculate_token_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculates exact dollar cost for token usage according to provider pricing."""
        pricing = catalog.price(model, prompt_tokens)
        cost = (prompt_tokens / 1_000_000.0) * pricing["input_per_m"] + \
               (completion_tokens / 1_000_000.0) * pricing["output_per_m"]
        return round(cost, 6)

    def estimate_max_cost(
        self,
        model: str,
        prompt_text: str = "",
        max_tokens: int = 150,
        is_reasoning: bool = True,
    ) -> float:
        """
        Estimates upper-bound dollar cost of an LLM request before execution,
        accounting for prompt tokens, maximum completion tokens, reasoning tokens,
        and a 25% uncertainty margin.
        """
        # Every byte counted as a token: more than any prompt can cost.
        approx_prompt_tokens = max(50, len(prompt_text.encode("utf-8"))) if prompt_text else 350

        pricing = catalog.price(model, approx_prompt_tokens)

        # Enforce reasoning token headroom for models like Claude Sonnet 5.5
        effective_output_tokens = max(max_tokens, 700) if is_reasoning else max_tokens

        raw_estimate = (approx_prompt_tokens / 1_000_000.0) * pricing["input_per_m"] + \
                       (effective_output_tokens / 1_000_000.0) * pricing["output_per_m"]

        conservative_estimate = raw_estimate * 1.25
        return round(max(0.002, conservative_estimate), 6)

    @serialized("ledger_file")
    def can_spend(self, estimated_cost: float = 0.005) -> Tuple[bool, str]:
        """Checks if estimated spend (plus active reservations) is within caps."""
        data = self._load_ledger()
        held_today, held_month = self._held(data)
        daily = data.get("daily_spend_usd", 0.0) + held_today
        monthly = data.get("monthly_spend_usd", 0.0) + held_month

        if daily + estimated_cost > config.daily_ai_budget:
            return False, f"Daily budget reached (${daily:.3f} / ${config.daily_ai_budget:.2f})"

        if monthly + estimated_cost > config.monthly_ai_budget:
            return False, f"Monthly budget reached (${monthly:.3f} / ${config.monthly_ai_budget:.2f})"

        return True, "Within budget limits"

    @serialized("ledger_file")
    def can_generate_image(self, counts_toward_limit: bool = True, estimated_cost: Optional[float] = None) -> Tuple[bool, str]:
        """Checks if an image generation is permitted today.

        ``counts_toward_limit=False`` (images the operator orders) skips the daily image count;
        ALLOW_IMAGES and the spending caps still apply.
        """
        if not config.allow_images:
            return False, "Image generation disabled via ALLOW_IMAGES=false."
        if estimated_cost is None:
            estimated_cost = config.image_price_usd
        if not counts_toward_limit:
            return self.can_spend(estimated_cost)

        data = self._load_ledger()
        img_count = data.get("daily_images_count", 0)
        pending = self._pending_limited_images(data)
        if img_count + pending >= config.image_cap:
            return False, f"Daily image limit reached ({img_count} used, {pending} pending / {config.image_cap})."

        return self.can_spend(estimated_cost)

    @staticmethod
    def _pending_limited_images(data: Dict[str, Any]) -> int:
        """Held image reservations that count toward the daily image limit."""
        return sum(
            r.get("action_type") == "image_generation" and r.get("counts_toward_image_limit", True)
            for r in (data.get("active_reservations") or {}).values()
        )

    @serialized("ledger_file")
    def reserve(
        self,
        amount_usd: float = 0.005,
        action_type: str = "llm",
        details: str = "",
        provider: str = "openrouter",
        model: str = "",
        counts_toward_image_limit: bool = True,
    ) -> Optional[str]:
        """
        Atomically checks availability and durably records reservation in the ledger
        prior to starting an API call. Survives runner restarts.
        Returns reservation_id if approved, None if budget exhausted.
        """
        if not math.isfinite(amount_usd) or amount_usd < 0:
            raise ValueError("Negative reservation")
        data = self._load_ledger()
        held_today, held_month = self._held(data)
        daily = data.get("daily_spend_usd", 0.0) + held_today
        monthly = data.get("monthly_spend_usd", 0.0) + held_month
        if action_type == "image_generation" and counts_toward_image_limit:
            if data.get("daily_images_count", 0) + self._pending_limited_images(data) >= config.image_cap:
                return None

        if daily + amount_usd > config.daily_ai_budget:
            return None
        if monthly + amount_usd > config.monthly_ai_budget:
            return None

        res_id = f"res_{uuid.uuid4().hex[:12]}"
        reservation_record = {
            "reservation_id": res_id,
            "amount_usd": round(amount_usd, 6),
            "action_type": action_type,
            "provider": provider,
            "model": model,
            "details": details,
            "status": "held",
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        if action_type == "image_generation" and not counts_toward_image_limit:
            reservation_record["counts_toward_image_limit"] = False

        if "active_reservations" not in data:
            data["active_reservations"] = {}
        data["active_reservations"][res_id] = reservation_record
        self._save_ledger(data)
        return res_id

    @serialized("ledger_file")
    def reconcile(
        self,
        reservation_id: Optional[str],
        actual_cost_usd: float,
        model: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        action_type: str = "llm_generation",
        details: str = "",
        request_id: str = "",
    ) -> float:
        """
        Reconciles an active reservation with actual incurred cost, releasing the reserve
        and committing the single definitive charge to the ledger.
        """
        if not math.isfinite(actual_cost_usd) or actual_cost_usd < 0:
            raise ValueError("Negative charge")
        data = self._load_ledger()
        if reservation_id in data.get("reconciled_ids", []):
            return 0.0
        prior_res = (data.get("active_reservations") or {}).get(reservation_id, {}) if reservation_id else {}
        effective_request_id = request_id or prior_res.get("request_id", "")
        if reservation_id:
            reconciled = data.setdefault("reconciled_ids", [])
            reconciled.append(reservation_id)
            if len(reconciled) > MAX_RECONCILED_IDS:
                data["reconciled_ids"] = reconciled[-MAX_RECONCILED_IDS:]
        if reservation_id and "active_reservations" in data and reservation_id in data["active_reservations"]:
            del data["active_reservations"][reservation_id]

        data["daily_spend_usd"] = round(data.get("daily_spend_usd", 0.0) + actual_cost_usd, 4)
        data["monthly_spend_usd"] = round(data.get("monthly_spend_usd", 0.0) + actual_cost_usd, 4)
        purpose = str(prior_res.get("details") or action_type)
        by_purpose = data.setdefault("month_by_purpose", {})
        by_purpose[purpose] = round(by_purpose.get(purpose, 0.0) + actual_cost_usd, 6)

        if action_type == "image_generation" and (actual_cost_usd > 0 or "completion" in (details or "").lower()):
            count_today = prior_res.get("counts_toward_image_limit", True) if isinstance(prior_res, dict) else True
            prior_ts = prior_res.get("timestamp") if isinstance(prior_res, dict) else None
            if prior_ts:
                from .context_engine import home_timezone, parse_utc
                parsed = parse_utc(prior_ts)
                if parsed is not None:
                    sent_on = parsed.astimezone(home_timezone()).date().isoformat()
                    count_today = count_today and sent_on in (data.get("current_day"), self._today())
            if count_today:
                data["daily_images_count"] = data.get("daily_images_count", 0) + 1

        total_tokens = prompt_tokens + completion_tokens
        if total_tokens > 0:
            data["daily_tokens"] = data.get("daily_tokens", 0) + total_tokens
            data["monthly_tokens"] = data.get("monthly_tokens", 0) + total_tokens
        if cached_tokens > 0:
            data["daily_cached_tokens"] = data.get("daily_cached_tokens", 0) + int(cached_tokens)
            data["monthly_cached_tokens"] = data.get("monthly_cached_tokens", 0) + int(cached_tokens)

        entry = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            "cost_usd": actual_cost_usd,
            "action_type": action_type,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "details": details,
            "purpose": purpose,
        }
        if reservation_id:
            entry["reservation_id"] = reservation_id
        if effective_request_id:
            entry["request_id"] = effective_request_id
        hist = data.get("history", [])
        hist.append(entry)
        data["history"] = hist[-100:]

        self._save_ledger(data)
        return actual_cost_usd

    @serialized("ledger_file")
    def release(self, reservation_id: Optional[str]) -> None:
        """Releases an active reservation without committing any charges (e.g. on call failure)."""
        if not reservation_id:
            return
        data = self._load_ledger()
        if "active_reservations" in data and reservation_id in data["active_reservations"]:
            del data["active_reservations"][reservation_id]
            self._save_ledger(data)

    @serialized("ledger_file")
    def mark_submitted(self, reservation_id, request_id=""):
        data = self._load_ledger()
        if reservation_id in data["active_reservations"]:
            data["active_reservations"][reservation_id].update(status="submitted", request_id=request_id)
            self._save_ledger(data)
            import os
            if os.environ.get("PERSONA_GIT_CHECKPOINT") == "1":
                from .delivery import checkpoint
                checkpoint()

    def get_summary(self) -> Dict[str, Any]:
        data = self._load_ledger()
        return {
            "daily_spend_usd": data.get("daily_spend_usd", 0.0),
            "daily_budget_usd": config.daily_ai_budget,
            "monthly_spend_usd": data.get("monthly_spend_usd", 0.0),
            "monthly_budget_usd": config.monthly_ai_budget,
            "active_reservations_usd": round(self.get_reserved_amount(), 4),
            "daily_images_count": data.get("daily_images_count", 0),
            "max_daily_images": config.image_cap if math.isfinite(config.image_cap) else None,
            "daily_tokens": data.get("daily_tokens", 0),
            "monthly_tokens": data.get("monthly_tokens", 0),
            "daily_cached_tokens": data.get("daily_cached_tokens", 0),
            "monthly_cached_tokens": data.get("monthly_cached_tokens", 0),
            "month_by_purpose": dict(sorted((data.get("month_by_purpose") or {}).items(), key=lambda row: -row[1])),
        }


budget_manager = BudgetManager()
