# Posting to Fanvue (Official OAuth 2.0 API + ComfyUI / Hybrid Queue)

Optional. When enabled, the persona posts to Fanvue using Fanvue's **official OAuth 2.0 Developer API** with no browser automation or cookies needed on a VPS.

How it operates:
- **Bluesky** runs normally via Unscriptle (live everyday snapshots via ComfyUI or Kie.ai).
- **Fanvue** is driven by the persona's **Mind decision engine** (`post_fanvue`) and open-ended operator requests (`DO_ON_FANVUE` / `/fanvue`).
  - When local **ComfyUI** is reachable (`GET /system_stats` returns HTTP 200, including over a reverse SSH tunnel to a VPS), the persona generates fresh coherent 1 to 3 photo sets directly on ComfyUI (carrying outfit, room, and lighting across frames; never calling Kie).
  - When ComfyUI is offline, it automatically falls back to single-photo posts from `persona/pictures/fanvue_queue/` (or text-only updates). Multi-photo sets fail closed when ComfyUI is offline so unrelated pool images are never stitched together.
  - Captions are screened with `allow_adult=True` so adult, flirty, lingerie, and boudoir creator themes are allowed while all real privacy rules remain enforced.
  - Fanvue shoots (`allow_adult=True`) use `POST_TEXT_MODEL` for subject-first scene planning, stay isolated from everyday `wearing` and `saved_looks`, prefer minimal neutral indoor backgrounds for multi-photo consistency, and run visual review (`VISION_MODEL`) on generated frames.
  - Live page awareness reads `GET /users/me` and `GET /notifications` (and optionally `GET /posts` and `GET /insights/earnings/summary` when those scopes are granted) with a 5-minute cache so the Mind engine and Telegram read-only orders see real follower/subscriber/like counts and recent engagement.

## 1. Create a Fanvue OAuth 2.0 App

1. Open the Fanvue Developer Portal and create a confidential OAuth 2.0 app.
2. Add redirect URI `http://127.0.0.1:8766/callback` (or your custom `FANVUE_REDIRECT_URI`).
3. Enable scopes: `openid`, `offline_access`, `offline`, `read:self`, `write:post`, `write:media`, `read:media`, `read:post`, `read:insights`. (`read:self` already provides your live profile, follower/subscriber/like/post counts, and notifications; `read:post` and `read:insights` add live post engagement and earnings summary.)

## 2. Store Credentials & Authorize Once

Add `FANVUE_CLIENT_ID` and `FANVUE_CLIENT_SECRET` in Studio (or in the persona's `.env`, then run `python scripts/maintain.py --persona NAME lock-files`).

Then run the one-time PKCE authorization helper:

```bash
python scripts/fanvue_auth.py --persona NAME
```

Open the printed URL in your browser, approve the app, and the script saves the sealed `FANVUE_REFRESH_TOKEN` directly into `.env` (never printed). Fanvue refresh tokens are single-use and automatically rotate on every refresh; `agent/fanvue_client.py` persists each rotated token sealed back to `.env`.

## 3. Add Fallback Photos to the Queue Pool

Drop `.png`, `.jpg`, `.jpeg`, or `.webp` files into:

```text
characters/NAME/persona/pictures/fanvue_queue/
```

Files starting with `_` or `.` (like `_contact_sheet.jpg`) are ignored. They are used once each as fallback when ComfyUI is offline.

Optional `<stem>.json` sidecar file next to any image:

```json
{
  "audience": "subscribers",
  "price": 700,
  "caption_hint": "soft morning light in bed"
}
```

- `audience`: `subscribers`, `followers-and-subscribers`, or `followers-only` (defaults to `FANVUE_AUDIENCE`).
- `price`: optional paid unlock price in **cents** (minimum `300`, requires attached media).
- `caption_hint`: optional cue passed to the caption writer (otherwise derived from the filename).

## 4. Settings

| Setting | Default | Description |
| --- | --- | --- |
| `FANVUE_ENABLED` | `false` | Turns Fanvue posting on/off |
| `FANVUE_AUDIENCE` | `subscribers` | Default post audience |
| `FANVUE_POST_EVERY_HOURS` | `24` | Minimum interval between automatic posts (`0` disables) |
| `FANVUE_LOW_QUEUE_ALERT` | `3` | Sends one Telegram note when unposted queue count drops to or below this number |
| `FANVUE_REDIRECT_URI` | `http://127.0.0.1:8766/callback` | OAuth 2.0 callback URL used by `scripts/fanvue_auth.py` |

Autonomous posts are skipped during `deep_night` in the persona's home timezone and respect `FANVUE_POST_EVERY_HOURS`. Explicit operator requests (`/fanvue` or plain-language Telegram orders) can run during `deep_night` and bypass the cooldown, while still pausing automatically (`pending_uncertain`) if `POST /posts` times out or returns an uncertain status.

## 5. Image Generation Fallback Order

- **Everyday / SFW photos (`COMFYUI_PRIMARY=false`, recommended default):** GPT Image 2.6 first, then local ComfyUI fallback on soft refusal or Kie unavailability (missing `KIE_API_KEY`, HTTP `402` out of credits, `401`/`429`/`5xx`, network error or timeout, or reference upload failure), then a face-only GPT Image retry, then Seedream 5.5 on soft refusal. Hard safety refusals never fall back.
- **Opt-in `COMFYUI_PRIMARY=true`:** local ComfyUI first, then Kie.ai fallback.
- **Fanvue creator shoots:** ComfyUI-first coherent 1 to 3 photo sets when reachable, or single-photo queue fallback from `persona/pictures/fanvue_queue/` when offline. Multi-photo sets fail closed when ComfyUI is offline.

See [docs/COMFYUI.md](COMFYUI.md) for local ComfyUI setup.

## 6. License

Unscriptle is licensed under the [PolyForm Noncommercial License 1.0.0](../LICENSE.md). Personal, hobby, and noncommercial testing are permitted. Commercial use, including monetized Fanvue creator operations, requires separate commercial permission from the author.
