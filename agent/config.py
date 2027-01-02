"""
agent/config.py — Every setting, read from the environment and .env.

Handles environment variables, feature flags, safety limits, model choices,
and operational parameters for the always-on daemon and local execution.
"""

from __future__ import annotations

import math
import os
import pathlib
from dataclasses import dataclass, field

from . import local_llm, places, safe_http, sealed
from .persona import EXISTS, PERSONA, problems

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = pathlib.Path(os.environ.get("PERSONA_DATA_DIR", str(places.home() / "data")))
MEMORY_DIR = DATA_DIR / "memory"
LOGS_DIR = DATA_DIR / "logs"

_ENV_INITIALIZED = False


def _load_env_files() -> None:
    """Loads environment variables from .env files if present. A persona with its own folder never sees the keys of another one."""
    if os.environ.get("ENV") == "test" or os.environ.get("PERSONA_MODE") == "offline":
        return
    for p in [places.home() / ".env"] if places.own() else [PROJECT_ROOT / ".env", pathlib.Path(".env")]:
        if p.exists() and p.is_file():
            try:
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip().strip("'\"")
                        if k and k not in os.environ:
                            try:
                                os.environ[k] = sealed.unseal_value(v)
                            except sealed.SealError as error:
                                print(f"[Config] {k} in .env {error}. Enter it again in Studio.")
            except Exception:
                pass


def init_environment(*, force: bool = False) -> None:
    """Install safe HTTP redirects and load .env files once (idempotent unless force=True)."""
    global _ENV_INITIALIZED
    if _ENV_INITIALIZED and not force:
        return
    safe_http.install()
    _load_env_files()
    _ENV_INITIALIZED = True


init_environment()


def _get_str(key: str, default: str) -> str:
    """An undefined GitHub variable, or a line left blank in .env, arrives as an empty string: that means the default."""
    return os.environ.get(key, "").strip() or default


def _get_bool(key: str, default: bool) -> bool:
    val = os.environ.get(key)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("true", "1", "yes", "on")


def _get_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    if val is None:
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    val = os.environ.get(key)
    if val is None:
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


def _text_model(key: str, default: str) -> str:
    """The model for one step: the one set for it, else the local one for everything, else the usual one at OpenRouter."""
    everywhere = local_llm.bare(_get_str("LOCAL_LLM_MODEL", ""))
    return _get_str(key, local_llm.LOCAL + everywhere if everywhere else default)


def _default_custom_feeds() -> list[str]:
    raw = os.environ.get("BSKY_CUSTOM_FEEDS", "").strip()
    if raw:
        return [u.strip() for u in raw.split(",") if u.strip().startswith("at://")]
    return []  # none chosen for her: she has the account's saved feeds and finds others through what she is curious about


@dataclass
class AgentConfig:
    # --- Operator Switches ---
    autonomous_mode: bool = field(default_factory=lambda: _get_bool("AUTONOMOUS_MODE", True))
    emergency_stop: bool = field(default_factory=lambda: _get_bool("EMERGENCY_STOP", False))
    dry_run: bool = field(default_factory=lambda: _get_bool("DRY_RUN", False))

    # --- Permitted Action Flags ---
    allow_posts: bool = field(default_factory=lambda: _get_bool("ALLOW_POSTS", True))
    allow_replies: bool = field(default_factory=lambda: _get_bool("ALLOW_REPLIES", True))
    allow_likes: bool = field(default_factory=lambda: _get_bool("ALLOW_LIKES", True))
    allow_reposts: bool = field(default_factory=lambda: _get_bool("ALLOW_REPOSTS", True))
    allow_follows: bool = field(default_factory=lambda: _get_bool("ALLOW_FOLLOWS", True))
    allow_dms: bool = field(default_factory=lambda: _get_bool("ALLOW_DMS", True))
    allow_images: bool = field(default_factory=lambda: _get_bool("ALLOW_IMAGES", True))

    # --- Budget & Safety Controls ---
    daily_ai_budget: float = field(default_factory=lambda: _get_float("DAILY_AI_BUDGET", 5.00))  # in USD
    monthly_ai_budget: float = field(default_factory=lambda: _get_float("MONTHLY_AI_BUDGET", 60.00))

    # --- Model Configuration ---
    # Local/self-hosted LLM defaults (no API key or per-token billing needed).
    # LOCAL_LLM_MODEL overrides every step that has no explicit model set.
    local_llm_url: str = field(default_factory=lambda: local_llm.address(os.environ.get("LOCAL_LLM_URL")))
    local_llm_model: str = field(default_factory=lambda: local_llm.bare(_get_str("LOCAL_LLM_MODEL", "")))
    # Off: a model that can think first is asked not to. One message takes several steps, and thinking at home is slow.
    local_llm_thinking: bool = field(default_factory=lambda: _get_bool("LOCAL_LLM_THINKING", False))
    local_llm_timeout: int = field(default_factory=lambda: _get_int("LOCAL_LLM_TIMEOUT", 300))  # seconds for one answer; 0 waits as long as it takes
    # Optional OpenRouter cloud defaults (used when OPENROUTER_API_KEY is set and no local/ model is chosen).
    # _text_model() resolves each role in order: explicit per-role env var -> LOCAL_LLM_MODEL (as local/<id>) ->
    # default OpenRouter ID below. If a default cloud model ID is unavailable or rotated, set its per-role env var
    # (or LOCAL_LLM_MODEL for all roles); FALLBACK_TEXT_MODEL handles runtime fallback on OpenRouter errors.
    # Anthropic Claude Haiku 5.5 for nuanced, intelligent persona writing at 20x lower cost than Sonnet 5.5
    primary_text_model: str = field(
        default_factory=lambda: _text_model("PRIMARY_TEXT_MODEL", "anthropic/claude-haiku-5.5")
    )
    # Her own posts are few, so they can use a stronger writer than high-volume replies.
    post_text_model: str = field(
        default_factory=lambda: _text_model("POST_TEXT_MODEL", "anthropic/claude-sonnet-5.6")
    )
    # Optional override for direct replies/quotes/DMs (empty defaults to primary_text_model).
    reply_text_model: str = field(
        default_factory=lambda: os.environ.get("REPLY_TEXT_MODEL", "")
    )
    # How long a model may think about one text when it would otherwise think long (see agent/model_catalog.py).
    text_effort: str = field(default_factory=lambda: _get_str("TEXT_EFFORT", "low"))
    # Reasoning effort for final Telegram replies/outreach ("none" avoids over-polished literary essays).
    chat_effort: str = field(default_factory=lambda: _get_str("CHAT_EFFORT", "none"))
    # How long her mind thinks about one moment.
    mind_effort: str = field(default_factory=lambda: _get_str("MIND_EFFORT", "low"))
    # OpenRouter model that plays the fictional people, places, ripples, and chance in her life (cross-family for separation; override via PEOPLE_MODEL).
    people_model: str = field(default_factory=lambda: _text_model("PEOPLE_MODEL", "x-ai/grok-4.20"))
    people_every_hours: float = field(default_factory=lambda: _get_float("PEOPLE_EVERY_HOURS", 1.0))
    # How many things happen to her by chance in a day, on average; 0 turns chance off.
    chance_events_per_day: float = field(default_factory=lambda: _get_float("CHANCE_EVENTS_PER_DAY", 2.0))
    # How often a feeling comes over her that nothing brought on, in a day, on average; 0 turns this off.
    unprompted_feelings_per_day: float = field(default_factory=lambda: _get_float("UNPROMPTED_FEELINGS_PER_DAY", 1.0))
    # OpenRouter model for emotional appraisal and subtext before replying (override via FEELINGS_MODEL).
    feelings_model: str = field(default_factory=lambda: _text_model("FEELINGS_MODEL", "moonshotai/kimi-k3.1-pro"))
    # OpenRouter model for narrow JSON classifiers (directive parsing, photo-promise check; override via CLASSIFIER_MODEL).
    classifier_model: str = field(default_factory=lambda: _text_model("CLASSIFIER_MODEL", "anthropic/claude-haiku-5.5"))
    # Optional local voice-note transcription via faster-whisper (off by default).
    voice_stt: bool = field(default_factory=lambda: _get_bool("VOICE_STT", False))
    voice_stt_model: str = field(default_factory=lambda: _get_str("VOICE_STT_MODEL", "small"))
    voice_stt_device: str = field(default_factory=lambda: _get_str("VOICE_STT_DEVICE", "cpu"))
    voice_stt_compute_type: str = field(default_factory=lambda: _get_str("VOICE_STT_COMPUTE_TYPE", "int8"))
    # Optional local hybrid semantic recall inside memory_index.db via fastembed (off by default).
    semantic_memory: bool = field(default_factory=lambda: _get_bool("SEMANTIC_MEMORY", False))
    semantic_memory_model: str = field(default_factory=lambda: _get_str("SEMANTIC_MEMORY_MODEL", "intfloat/multilingual-e5-small"))
    # OpenRouter model for everything written to the operator on Telegram (private side)
    # and for private photo scenes. Bluesky never uses it (override via OPERATOR_TEXT_MODEL).
    operator_text_model: str = field(
        default_factory=lambda: _text_model("OPERATOR_TEXT_MODEL", "moonshotai/kimi-k3.1-pro")
    )
    # OpenRouter API Endpoint (supports https://openrouter.ai/api/v1 or https://eu.openrouter.ai/api/v1)
    openrouter_base_url: str = field(
        default_factory=lambda: _get_str("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    )
    # Secondary resilient fallback on OpenRouter (override via FALLBACK_TEXT_MODEL or LOCAL_LLM_MODEL if rotated).
    fallback_text_model: str = field(
        default_factory=lambda: _text_model("FALLBACK_TEXT_MODEL", "deepseek/deepseek-v4.1-flash")
    )
    # Image generator models via Kie.ai API (GPT Image 2.6 Sunburst)
    kie_image_model: str = field(
        default_factory=lambda: _get_str("KIE_IMAGE_MODEL", "gpt-image-2-6/sunburst-image-to-image")
    )
    kie_pov_model: str = field(
        default_factory=lambda: _get_str("KIE_POV_MODEL", "gpt-image-2-6/sunburst-text-to-image")
    )
    kie_resolution: str = field(default_factory=lambda: _get_str("KIE_RESOLUTION", "1K"))
    kie_quality: str = field(default_factory=lambda: _get_str("KIE_QUALITY", "medium"))
    # Fallback image generator models via Kie.ai API when GPT Image refuses (Seedream 5.5)
    kie_fallback_image_model: str = field(
        default_factory=lambda: _get_str("KIE_FALLBACK_IMAGE_MODEL", "seedream/5-5-image-to-image")
    )
    kie_fallback_pov_model: str = field(
        default_factory=lambda: _get_str("KIE_FALLBACK_POV_MODEL", "seedream/5-5-text-to-image")
    )
    # Optional local ComfyUI engine (fallback after GPT Image refusal by default; primary when COMFYUI_PRIMARY=true)
    comfyui_primary: bool = field(default_factory=lambda: _get_bool("COMFYUI_PRIMARY", False))
    comfyui_url: str = field(default_factory=lambda: os.environ.get("COMFYUI_URL", "").strip().rstrip("/"))
    comfyui_workflow: str = field(default_factory=lambda: os.environ.get("COMFYUI_WORKFLOW", "").strip())
    comfyui_lora: str = field(default_factory=lambda: os.environ.get("COMFYUI_LORA", "").strip())
    comfyui_lora_strength: str = field(default_factory=lambda: os.environ.get("COMFYUI_LORA_STRENGTH", "").strip())
    comfyui_trigger: str = field(default_factory=lambda: os.environ.get("COMFYUI_TRIGGER", "").strip())
    comfyui_body_anchor: str = field(default_factory=lambda: os.environ.get("COMFYUI_BODY_ANCHOR", "").strip())
    comfyui_timeout: float = field(default_factory=lambda: _get_float("COMFYUI_TIMEOUT", 180.0))
    # --- Optional Fanvue Official OAuth 2.0 API & Hybrid Photo Queue ---
    fanvue_enabled: bool = field(default_factory=lambda: _get_bool("FANVUE_ENABLED", False))
    fanvue_client_id: str = field(default_factory=lambda: os.environ.get("FANVUE_CLIENT_ID", "").strip())
    fanvue_client_secret: str = field(default_factory=lambda: os.environ.get("FANVUE_CLIENT_SECRET", "").strip())
    fanvue_refresh_token: str = field(default_factory=lambda: os.environ.get("FANVUE_REFRESH_TOKEN", "").strip())
    fanvue_audience: str = field(default_factory=lambda: _get_str("FANVUE_AUDIENCE", "subscribers"))
    fanvue_post_every_hours: float = field(default_factory=lambda: _get_float("FANVUE_POST_EVERY_HOURS", 24.0))
    fanvue_low_queue_alert: int = field(default_factory=lambda: _get_int("FANVUE_LOW_QUEUE_ALERT", 3))
    fanvue_api_base: str = field(default_factory=lambda: _get_str("FANVUE_API_BASE", "https://api.fanvue.com").rstrip("/"))
    fanvue_auth_url: str = field(default_factory=lambda: _get_str("FANVUE_AUTH_URL", "https://auth.fanvue.com/oauth2/token"))
    fanvue_authorize_url: str = field(default_factory=lambda: _get_str("FANVUE_AUTHORIZE_URL", "https://auth.fanvue.com/oauth2/auth"))
    fanvue_api_version: str = field(default_factory=lambda: _get_str("FANVUE_API_VERSION", "2025-06-26"))
    fanvue_redirect_uri: str = field(default_factory=lambda: _get_str("FANVUE_REDIRECT_URI", "http://127.0.0.1:8766/callback"))
    # --- the mind: one decision per wakeup; false pauses her own wakeups (Telegram and forced actions keep working) ---
    enable_wakeups: bool = field(default_factory=lambda: _get_bool("ENABLE_WAKEUPS", True))
    # Default OpenRouter orchestrator for mind wakeups (override via ORCHESTRATOR_MODEL or LOCAL_LLM_MODEL if rotated).
    orchestrator_model: str = field(
        default_factory=lambda: _text_model("ORCHESTRATOR_MODEL", "anthropic/claude-opus-5.6")
    )
    # Her own wakeups switch to the cheaper models past this, so they never use up what is needed to answer him.
    wakeup_daily_budget: float = field(default_factory=lambda: _get_float("WAKEUP_DAILY_BUDGET", 1.50))
    wakeup_max_delay_minutes: float = field(default_factory=lambda: _get_float("WAKEUP_MAX_DELAY_MINUTES", 8.0))
    # 0 = no limit: how much she posts is hers, within the budget.
    wakeup_max_posts_per_day: int = field(default_factory=lambda: _get_int("WAKEUP_MAX_POSTS_PER_DAY", 0))
    wakeup_max_images_per_day: int = field(default_factory=lambda: _get_int("WAKEUP_MAX_IMAGES_PER_DAY", 0))
    wakeup_max_replies_per_day: int = field(default_factory=lambda: _get_int("WAKEUP_MAX_REPLIES_PER_DAY", 0))
    wakeup_max_likes_per_day: int = field(default_factory=lambda: _get_int("WAKEUP_MAX_LIKES_PER_DAY", 0))
    wakeup_max_dms_per_day: int = field(default_factory=lambda: _get_int("WAKEUP_MAX_DMS_PER_DAY", 0))
    wakeup_max_telegram_per_day: int = field(default_factory=lambda: _get_int("WAKEUP_MAX_TELEGRAM_PER_DAY", 0))
    wakeup_max_telegram_photos_per_day: int = field(default_factory=lambda: _get_int("WAKEUP_MAX_TELEGRAM_PHOTOS_PER_DAY", 0))
    enable_continuity: bool = field(default_factory=lambda: _get_bool("ENABLE_CONTINUITY", True))
    # Default OpenRouter vision model for photo review (override via VISION_MODEL or LOCAL_LLM_MODEL if rotated).
    vision_model: str = field(default_factory=lambda: _text_model("VISION_MODEL", "anthropic/claude-haiku-5.5"))

    # --- Bluesky Credentials ---
    # While Studio tries the persona out (studio/chat.py) there is no Bluesky, and Telegram is a stand-in on this computer.
    test_chat: str = field(default_factory=places.test_chat)
    bsky_handle: str = field(
        default_factory=lambda: "" if places.test_chat() else _get_str("BSKY_HANDLE", PERSONA["handle"])
    )
    bsky_app_password: str = field(
        default_factory=lambda: "" if places.test_chat() else os.environ.get("BSKY_APP_PASSWORD", "")
    )
    bsky_xrpc_base: str = field(
        default_factory=lambda: _get_str("BSKY_XRPC_BASE", "https://bsky.social/xrpc")
    )
    bsky_chat_base: str = field(
        default_factory=lambda: _get_str("BSKY_CHAT_BASE", "https://api.bsky.chat/xrpc")
    )

    # --- Discovery ---
    custom_feed_uris: list[str] = field(default_factory=_default_custom_feeds)
    enable_custom_feed_discovery: bool = field(
        default_factory=lambda: _get_bool("ENABLE_CUSTOM_FEED_DISCOVERY", True)
    )
    # Her own web searches (agent/reading.py): off unless the WEB_SEARCH variable is true.
    web_search: bool = field(default_factory=lambda: _get_bool("WEB_SEARCH", False))

    # --- Outbound Operator Communication (Telegram) ---
    # When the persona needs guidance, approval, or unknown facts, she sends a Telegram message
    telegram_bot_token: str | None = field(
        default_factory=lambda: os.environ.get("TELEGRAM_BOT_TOKEN")
    )
    telegram_chat_id: str = field(
        default_factory=lambda: os.environ.get("TELEGRAM_CHAT_ID", "")
    )
    operator_telegram_handle: str = field(
        default_factory=lambda: os.environ.get("OPERATOR_TELEGRAM_HANDLE", "")
    )
    # Where she lives once she chooses a place (blank by default; hers to decide).
    home_place: str = field(
        default_factory=lambda: os.environ.get("HOME_PLACE", "").strip()
    )
    # Language of her private Telegram messages to the operator (check-ins; fallback for replies).
    operator_language: str = field(
        default_factory=lambda: _get_str("OPERATOR_LANGUAGE", PERSONA["operator"]["language"])
    )
    # Where the operator is, for the time of day there; empty when it should not be known.
    operator_timezone: str = field(default_factory=lambda: _get_str("OPERATOR_TIMEZONE", PERSONA["operator"]["timezone"]))
    allow_spontaneous_telegram: bool = field(
        default_factory=lambda: _get_bool("ALLOW_SPONTANEOUS_TELEGRAM", True)
    )
    max_unanswered_spontaneous_telegram: int = field(
        default_factory=lambda: _get_int("MAX_UNANSWERED_SPONTANEOUS_TELEGRAM", 0)
    )
    # When an unanswered message starts to feel like silence, until she knows how fast he usually answers.
    silence_hours: float = field(default_factory=lambda: _get_float("SILENCE_HOURS", 8.0))
    # Her days begin and end by this clock until her home has a place of its own (agent/context_engine.py).
    home_timezone: str = field(default_factory=lambda: _get_str("HOME_TIMEZONE", PERSONA["home_timezone"]))
    # What one Kie picture is booked at; Kie's answer does not say what it charged.
    image_price_usd: float = field(default_factory=lambda: _get_float("IMAGE_PRICE_USD", 0.045))
    # Posts of others she has seen are kept this long, and longer when one of her memories relies on them.
    observation_days: int = field(default_factory=lambda: _get_int("OBSERVATION_DAYS", 30))

    # --- API Keys ---
    kie_api_key: str | None = field(default_factory=lambda: os.environ.get("KIE_API_KEY") or None)
    openrouter_api_key: str | None = field(
        default_factory=lambda: os.environ.get("OPENROUTER_API_KEY")
    )

    @property
    def post_cap(self) -> float:
        """Own posts per day; infinity when there is no limit."""
        return self.wakeup_max_posts_per_day or math.inf

    @property
    def reply_cap(self) -> float:
        return self.wakeup_max_replies_per_day or math.inf

    @property
    def like_cap(self) -> float:
        return self.wakeup_max_likes_per_day or math.inf

    @property
    def dm_cap(self) -> float:
        return self.wakeup_max_dms_per_day or math.inf

    @property
    def image_cap(self) -> float:
        """Images per day she makes on her own; infinity when there is no limit (the spending budget still applies)."""
        return self.wakeup_max_images_per_day or math.inf

    @property
    def telegram_api(self) -> str:
        return self.test_chat or "https://api.telegram.org"

    @property
    def uses_bluesky(self) -> bool:
        """Whether there is a Bluesky account. Half of one counts: is_operational() then refuses to start, so a lost
        password never turns into a life without the account. Offline no password is loaded and the handle decides."""
        return bool(self.bsky_handle or self.bsky_app_password)

    @property
    def uses_fanvue(self) -> bool:
        """Whether Fanvue Official OAuth 2.0 posting is enabled and configured."""
        return bool(
            self.fanvue_enabled
            and self.fanvue_client_id
            and self.fanvue_client_secret
            and self.fanvue_refresh_token
        )

    def is_operational(self) -> tuple[bool, str]:
        """Checks if the agent can run."""
        if self.emergency_stop:
            return False, "EMERGENCY_STOP is active. All outbound agent activities are disabled."
        if not self.autonomous_mode:
            return False, "AUTONOMOUS_MODE is disabled."
        if os.environ.get("ENV") == "test":
            return True, "Operational (test mode)"
        if not EXISTS:
            return False, "There is no persona yet. Run: python studio.py"
        wrong = problems(PERSONA)
        if wrong:
            return False, "persona.json needs attention: " + "; ".join(f"{k}: {v}" for k, v in wrong.items())
        if not self.local_llm_url and any(local_llm.is_local(getattr(self, role.lower())) for role in local_llm.ROLES):
            return False, "A local model is chosen, but LOCAL_LLM_URL is not an address on this computer or in your own network."
        if self.uses_bluesky and not (self.bsky_handle and self.bsky_app_password):
            return False, "The Bluesky account needs both its handle and its app password, or neither (BSKY_HANDLE / BSKY_APP_PASSWORD)."
        if not self.uses_bluesky and not (self.telegram_bot_token and self.telegram_chat_id):
            return False, "Neither the Telegram chat nor a Bluesky account is set up. Run: python studio.py"
        return True, "Operational"


# Global singleton instance
config = AgentConfig()
