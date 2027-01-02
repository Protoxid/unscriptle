# Changelog

What changed in each version, newest first. Studio shows this list when there is a newer version than yours.

Before 1.0.0 the middle number goes up when something new is added, the last one when only something was repaired.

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
