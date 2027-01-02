# Changelog

What changed in each version, newest first. Studio shows this list when there is a newer version than yours.

Before 1.0.0 the middle number goes up when something new is added, the last one when only something was repaired.

## 0.7.2 - 2027-01-02

- Isolated `MindStateStore`, `LifeJournal`, `StateManager`, `OperatorChannel`, and `_mind_background` in `tests/test_fanvue.py` and `tests/test_without_bluesky.py` wakeup tests (plus temp queue/state paths for live-cache tests), fixing cross-test state leakage that failed `test_without_bluesky` and `test_engagement_improvements` when run in the same worker process
- Added explicit `decide` and `is_public_safe` assertions to the blocked-privacy subcase of `test_wakeup_executes_mind_chosen_post_fanvue_and_skips_blind_background_posting` so it cannot silently pass via `should_stay_away`

## 0.7.1 - 2027-01-02

- Expanded `mypy` type checking in CI across `agent/contracts.py`, `agent/app_context.py`, `agent/net_utils.py`, `agent/media_utils.py`, `agent/prompts`, `agent/habits.py`, `agent/voice.py`, `agent/diagnostics.py`, and `studio/presets.py`
- Relaxed `SCENE_CORE_INTRO` in `agent/prompts/photo.py` so ordinary uncurated backgrounds stay sharp by default while permitting naturally soft or motion-blurred backgrounds when a shot calls for it
- Added backwards-compatible frozen `AppContext` runtime collaborator container (`agent/app_context.py`) with lazy `AppContext.default()` loading and optional `app_context` injection in `agent/daemon.py`, `agent/runner_cli.py`, and `agent/wakeup.py` while keeping all existing module-level singletons and default signatures unchanged

## 0.7.0 - 2027-01-02

- Authentic smartphone photo realism: private snaps now allow candid throwaway frames (silly faces, partial crops, 0.5x wide lens distortion, dim grain, motion blur), ComfyUI optics and negative prompts adapt to requested blur, vision QC accepts intentional candid imperfections while rejecting real AI defects, photo habit mirroring stays purely observational, and large photo prompts moved to `agent/prompts/photo.py`
- Natural human texting pragmatics: expanded observational mirrors in `agent/habits.py`, broadened casual bubble/fragment permission in `agent/voice.py`, simplified `op_instructions` and kept `private_life_block` terse in `agent/private_writing.py`, extracted private prompts to `agent/prompts/private.py`, and added `tests/test_texting_pragmatics.py` plus eval fixtures
- Typed contracts, mypy, multi-Python CI, and packaging: added `agent/contracts.py` (`ScenePlan`, `MindDecision`, `FanvueSnapshot`, `OperatorTurn`), lightweight `agent/prompts/` package with extracted `agent/prompts/mind.py`, `[tool.mypy]` and `mypy agent/contracts.py` CI check, Python 3.11-3.13 matrix across Linux and Windows, `pip install --no-deps .` packaging smoke test, and a Mermaid architecture diagram plus commercial-licensing contact path in `README.md`
- Studio observability and model presets: added local token-protected `GET /api/diagnostics` (counts, latency, token/cost breakdown, fallback/refusal counts, hold-back reasons with zero private text) and `GET /api/presets` (`Budget`, `Balanced`, `Best Quality`, `100% Local`) with optional live OpenRouter catalog validation

## 0.6.1 - 2027-01-02

- CI lint gate: added `ruff check .` to `.github/workflows/ci.yml` and cleaned up lint findings across `agent/`, `studio/`, `scripts/`, and `tests/`
- Fanvue publish refactor: decomposed `publish_chosen_post()` in `agent/fanvue_queue.py` into focused private helpers without changing behavior or signatures
- Privacy guard cleanup: cached compiled handle and chat-ID regexes with bounded `functools.lru_cache` helpers so repeated `_prepare_records()` calls reuse compiled patterns
- Config docs: clarified how `_text_model()`, `LOCAL_LLM_MODEL`, per-role env overrides, and `FALLBACK_TEXT_MODEL` handle unavailable or rotated OpenRouter default model IDs

## 0.6.0 - 2027-01-02

- Everyday image fallback chain (`COMFYUI_PRIMARY=false`): GPT Image 2.6 runs first, falls back to local ComfyUI on soft refusal or Kie unavailability (missing key, HTTP 401/402/429/5xx, network timeout, or ref upload failure), retries face-only GPT Image on soft refusal, and lastly falls back to Seedream 5.5; hard safety refusals never fall back, and ComfyUI completions reconcile budget reservations to `$0.00`
- Locking and security hardening: serialized `MemoryStore` (`recent_context_file` and `users_file`) and `TelegramTransport._log_to_outbox()` with `file_lock`, removed the contradictory `BSKY_APP_PASSWORD` vault-key fallback, reaped Studio's `show_memory_key` subprocess handle on a daemon thread, moved `FANVUE_REDIRECT_URI` default to port `8766` (avoiding Studio's `8765`), and removed unused `read:fan` scope and unreferenced Fanvue read helpers
- Caching and performance: moved Fanvue live-page TTL cache from a process-global dict onto `FanvueClient` instances, added stat-keyed caching to `privacy_guard._collect()` (skipping unchanged reads/tokenization with safe bypass for mocks), and added `(mtime_ns, size, ino)` stat checks before SHA-256 hashing in `MemoryIndex._follow()`
- Shared helpers and cleaner structure: extracted `agent/net_utils.py`, `agent/media_utils.py`, and frozen `ImagePromptRequest`; decomposed `generate_image`, `determine_image_scene`, `process_operator_inbox`, `_run_mind_tick`, and helpers in `mind.py` and `operator_channel.py`; wrapped `.env` loading and `safe_http.install()` in idempotent `config.init_environment()` with clear local vs. OpenRouter defaults
- Tooling, CI, and docs: added `pyproject.toml` (with `[tool.ruff]`), added `windows-latest` to `.github/workflows/ci.yml` with cross-platform clean-tree checks, documented the image fallback order in `docs/COMFYUI.md` and `docs/FANVUE.md`, and clarified PolyForm Noncommercial 1.0.0 vs. monetized Fanvue creator use

## 0.5.0 - 2027-01-02

- Fanvue REST read endpoints and live profile awareness (`read:self`, `read:post`, `read:insights`, `read:fan`, `read:media`, `read:chat`): the character can inspect its own Fanvue profile, recent posts, and stats instead of guessing
- Smarter selfie and scene planning: keep `COMFYUI_BODY_ANCHOR` active on clothed selfies, filter stale saved looks, block double-phone artifacts in mirror selfies, and stop the scene planner from forcing chat or activity props into unrelated photos
- Fixed a false-positive privacy block on internal Fanvue prompt scaffolding, and improved GPT Image 2.6 moderation handling and retries
- Hot-path optimizations across mind, memory, photo, and queue loops, fixed a dry-run Fanvue leak, ensured sockets close cleanly, and removed dead code
- Linked the companion `training-photoreal-character-lora` skill in `README.md` and `docs/COMFYUI.md`

## 0.4.0 - 2027-01-01

- Fanvue posting through the official OAuth 2.0 API (`scripts/fanvue_auth.py` and [guide](docs/FANVUE.md)): rotating single-use refresh tokens stay sealed in `.env`, and uncertain deliveries pause rather than duplicate
- Autonomous Fanvue creator engine: the character decides when to post, picks audience tier and optional PPV pricing, generates coherent 1 to 3 photo sets on local ComfyUI when reachable, or falls back to single photos from `persona/pictures/fanvue_queue/` when offline
- Open-ended Telegram requests for Fanvue (`/fanvue` or plain words), including late-night operator orders while autonomous posts keep their quiet hours and cooldowns
- Adult-creator Fanvue pipeline: Fanvue captions, scene planning and visual checks allow adult creator themes while keeping every privacy rule intact, isolate Fanvue shoots from everyday clothes and saved looks, and prefer minimal neutral indoor backgrounds
- Better ComfyUI and MOSS workflow support: linked `Seed (rgthree)` and `RandomNoise` seeds without 32-bit overflow, `ResolutionSelector` labels, `Power Lora Loader (rgthree)` helper LoRAs, automatic `PreviewBridge` cleanup, optional `COMFYUI_BODY_ANCHOR` and `COMFYUI_TIMEOUT` in Studio
- More natural selfies and stricter photo review: asymmetric candid framing, matte skin and no-phone negatives, skipping body anchors under loose clothes, sanitizing phone and self-timer phrasing, rejecting visible phones in non-mirror selfies, and faster vision checks with logged rejection reasons
- Natural Fanvue captions without em dashes or en dashes, and a fix for a `they/them` operator placeholder error in Mind

## 0.3.1 - 2026-12-29

- Studio no longer opens a second time while it is open: on Windows, the link of the second one was refused. It now says that Studio is open already

## 0.3.0 - 2026-12-29

- Local models: text can come from a model on your own computer, through LM Studio, llama.cpp or Ollama, for all steps or only some
- Studio has a test chat that works like Telegram, with a copy of the character's memory or an empty one; nothing from it reaches Telegram, Bluesky or the real memory
- Studio can start a character from a character card (PNG, JSON or CHARX), as SillyTavern and similar programs share them
- Studio can test your own ComfyUI, and there is a [guide](docs/COMFYUI.md). A workflow in which the prompt has no clear place is no longer used: it could draw an unrelated picture
- Notes a model makes up, such as [PHOTO_SENT], no longer end up in the chat
- A character's folder can be renamed in Studio, under Launch
- Studio has a new look and a logo
- The character notices when you edit a Telegram message
- Something the character read on the web can leave it with a question, which it looks into on another day (only with web search on)
- Chance no longer brings the same kind of event again and again: it sees everything it brought in the past month
- Versions have numbers and a changelog, and Studio's notice about a new version shows it

## 0.2.0 - 2026-12-26

- Studio opens with a double-click on Windows, and starts and stops characters
- Studio says when there is a new version
- Now and then a feeling comes over the character by itself, for no clear reason
- The character decides what it is wearing, and photos, chat and daily life keep to it
- Private messages no longer drift into neat capitals and full stops
- Selfies show only the clothes that are in the picture
- Repairs to photos, privacy checks, sending messages and saving the memory

## 0.1.0 - 2026-12-24

- First public version: a character that chats on Telegram, can post on Bluesky, and has a memory, moods and a life of its own
- When it cannot talk now, it can say so and answer later
