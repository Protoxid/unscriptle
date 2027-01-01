# Posting to Fanvue (Official OAuth 2.0 API + Hybrid Queue)

Optional. When enabled, the persona posts pre-generated photos from `persona/pictures/fanvue_queue/` to Fanvue using Fanvue's **official OAuth 2.0 Developer API**—no browser automation or cookies needed on a VPS.

In hybrid mode on a VPS:
- **Bluesky** runs normally via Unscriptle (live everyday snapshots via Kie.ai or remote ComfyUI).
- **Fanvue** is driven directly by the persona's **Mind decision engine** (`post_fanvue`): on each wakeup it inspects `fanvue.upcoming_photos` and `fanvue.recent_posts`, matches photo lighting/mood to the local hour, applies creator strategy (free follower teasers vs subscriber retention vs sparing PPV unlocks `>= 300` cents, peak engagement hours, avoiding `deep_night`), drafts a conversational caption screened by the privacy guard, and sends a single Telegram reminder when the queue gets low.

## 1. Create a Fanvue OAuth 2.0 App

1. Open the Fanvue Developer Portal and create a confidential OAuth 2.0 app.
2. Add redirect URI `http://127.0.0.1:8765/callback` (or your custom `FANVUE_REDIRECT_URI`).
3. Enable scopes: `write:post`, `write:media`, `read:media`, `offline_access`.

## 2. Store Credentials & Authorize Once

Add `FANVUE_CLIENT_ID` and `FANVUE_CLIENT_SECRET` in Studio (or in the persona's `.env`, then run `python scripts/maintain.py --persona NAME lock-files`).

Then run the one-time PKCE authorization helper:

```bash
python scripts/fanvue_auth.py --persona NAME
```

Open the printed URL in your browser, approve the app, and the script saves the sealed `FANVUE_REFRESH_TOKEN` directly into `.env` (never printed). Fanvue refresh tokens are single-use and automatically rotate on every refresh; `agent/fanvue_client.py` persists each rotated token sealed back to `.env`.

## 3. Add Photos to the Hybrid Queue

Drop `.png`, `.jpg`, `.jpeg`, or `.webp` files into:

```text
characters/NAME/persona/pictures/fanvue_queue/
```

Files starting with `_` or `.` (like `_contact_sheet.jpg`) are ignored. They are posted in alphabetical order, once each.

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
| `FANVUE_ENABLED` | `false` | Turns automatic queue posting on/off |
| `FANVUE_AUDIENCE` | `subscribers` | Default post audience |
| `FANVUE_POST_EVERY_HOURS` | `24` | Minimum interval between automatic posts (`0` disables) |
| `FANVUE_LOW_QUEUE_ALERT` | `3` | Sends one Telegram note when unposted queue count drops to or below this number |

Posts are skipped during `deep_night` in the persona's home timezone. If `POST /posts` times out or returns an uncertain status, the queue pauses automatically (`pending_uncertain`) instead of retrying and creating duplicates.
