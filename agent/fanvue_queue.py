"""Hybrid local-photo-queue posting for Fanvue via the official OAuth 2.0 API.

Reads pre-generated images (for example from local ComfyUI/LoRA batches) under
``persona/pictures/fanvue_queue/``. The persona's Mind chooses when to post,
which queued photo fits the hour and mood, which audience tier to target, and
whether to price the post (PPV >= 300 cents). Captions are drafted in the
persona's public voice and screened by the privacy guard before upload.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import re
from typing import Dict, List, Optional

from . import privacy_guard
from .config import config
from .fanvue_client import VALID_AUDIENCES, fanvue_client
from .persona import NAME, PICTURES
from .private_prompts import private_prompt
from .storage import read_json, write_json

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
DEFAULT_QUEUE_DIR = PICTURES / "fanvue_queue"


def _default_state_path() -> pathlib.Path:
    from .vault import vault
    return vault.vault_dir / "fanvue_state.json"


def _load_state(path: pathlib.Path) -> dict:
    raw = read_json(path, {})
    if not isinstance(raw, dict):
        raw = {}
    return {
        "posted_files": list(raw.get("posted_files") or []),
        "last_post_at": raw.get("last_post_at"),
        "posts_history": list(raw.get("posts_history") or []),
        "pending_uncertain": raw.get("pending_uncertain"),
        "low_queue_alerted_at": raw.get("low_queue_alerted_at"),
    }


def _save_state(path: pathlib.Path, state: dict, *, save_vault: bool = False) -> None:
    write_json(path, state)
    if save_vault:
        try:
            from .vault import vault
            vault.save_vault()
        except Exception as exc:
            print(f"[Fanvue] Vault save notice: {type(exc).__name__}.")


def queued_items(queue_dir: pathlib.Path, posted_files: List[str]) -> List[pathlib.Path]:
    """Sorted list of unposted image files, skipping ``_*`` and ``.*`` files."""
    if not queue_dir.is_dir():
        return []
    done = set(posted_files or ())
    return sorted(
        p for p in queue_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and not p.name.startswith(("_", "."))
        and p.name not in done
    )


def _load_sidecar(img_path: pathlib.Path) -> dict:
    sidecar = img_path.with_suffix(".json")
    if not sidecar.is_file():
        return {}
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _cue_from_filename(img_path: pathlib.Path) -> str:
    stem = re.sub(r"^\d+[_-]+", "", img_path.stem)
    return re.sub(r"[_-]+", " ", stem).strip()


def _parse_iso(stamp: Optional[str]) -> Optional[dt.datetime]:
    if not stamp:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def _hours_since(stamp: Optional[str], current: dt.datetime) -> Optional[float]:
    parsed = _parse_iso(stamp)
    if parsed is None:
        return None
    return round(max(0.0, (current - parsed).total_seconds() / 3600.0), 1)


def mind_snapshot(
    *,
    queue_dir: Optional[pathlib.Path] = None,
    state_path: Optional[pathlib.Path] = None,
    now: Optional[dt.datetime] = None,
    limit: int = 6,
) -> Dict[str, object]:
    """Public-safe Fanvue queue state shown to the Mind decision engine."""
    current = now or dt.datetime.now(dt.timezone.utc)
    qdir = pathlib.Path(queue_dir) if queue_dir is not None else DEFAULT_QUEUE_DIR
    spath = pathlib.Path(state_path) if state_path is not None else _default_state_path()
    state = _load_state(spath)
    remaining = queued_items(qdir, state["posted_files"])
    hours_ago = _hours_since(state.get("last_post_at"), current)
    min_interval = float(config.fanvue_post_every_hours or 0.0)
    pending_unc = bool(state.get("pending_uncertain"))
    cooldown_ok = hours_ago is None or hours_ago >= min_interval
    can_post = bool(config.uses_fanvue and min_interval > 0 and not pending_unc and remaining and cooldown_ok)

    upcoming = []
    for p in remaining[:max(1, limit)]:
        sidecar = _load_sidecar(p)
        aud = str(sidecar.get("audience") or config.fanvue_audience or "subscribers").strip()
        if aud not in VALID_AUDIENCES:
            aud = "subscribers"
        raw_price = sidecar.get("price")
        price_val = int(raw_price) if isinstance(raw_price, (int, float)) and int(raw_price) >= 300 else None
        upcoming.append({
            "file": p.name,
            "cue": str(sidecar.get("caption_hint") or "").strip()[:120] or _cue_from_filename(p),
            "audience": aud,
            "price": price_val,
        })

    recent = []
    for entry in (state.get("posts_history") or [])[-5:]:
        if not isinstance(entry, dict):
            continue
        recent.append({
            "file": str(entry.get("file") or ""),
            "audience": str(entry.get("audience") or ""),
            "price": entry.get("price"),
            "hours_ago": _hours_since(entry.get("at"), current),
            **({"caption": str(entry["caption"])[:120]} if entry.get("caption") else {}),
        })

    return {
        "can_post": can_post,
        "pending_uncertain": pending_unc,
        "hours_since_last_post": hours_ago,
        "min_interval_hours": min_interval,
        "default_audience": config.fanvue_audience,
        "queued_count": len(remaining),
        "upcoming_photos": upcoming,
        "recent_posts": recent,
    }


def _draft_caption(
    img_path: pathlib.Path,
    sidecar: dict,
    context,
    gen,
    *,
    impulse: str = "",
    audience: str = "subscribers",
    price_cents: Optional[int] = None,
) -> str:
    """Draft a short, natural, conversational Fanvue caption using public persona context only."""
    public_voice = private_prompt("public_personality", f"You are {NAME}, openly an AI persona.")
    cue = str(sidecar.get("caption_hint") or "").strip() or _cue_from_filename(img_path)
    tier_note = (
        "This is a free teaser post for followers and subscribers to spark curiosity. Keep it flirty and natural, never salesy."
        if audience in ("followers-and-subscribers", "followers-only")
        else (
            "This is a paid PPV unlock post. Give a playful, intimate tease that makes opening it feel personal and worth it, never pushy."
            if price_cents
            else "This is an exclusive subscriber-feed post. Keep it warm, close, and conversational, inviting replies."
        )
    )
    system = (
        f"{public_voice}\n\n"
        f"{tier_note}\n"
        "Write one short, natural, understated caption for a Fanvue photo post you are uploading now. "
        "Write like a real person texting. Never use em dashes or en dashes. "
        "Keep it casual, warm, and slightly playful, never spammy, corporate, or full of hashtags or emojis. "
        "Use only the public photo cue, your own impulse (if given), and time/weather below; do not invent private chats or real meetings. "
        "Output ONLY the caption text (1-2 short sentences, no quotes)."
    )
    user = json.dumps({
        "photo_cue": cue,
        "your_impulse": (impulse or "").strip()[:300],
        "audience": audience,
        "price_cents": price_cents,
        "local_time": getattr(context, "local_time_display", ""),
        "day": getattr(context, "day_of_week", ""),
        "phase": getattr(context, "circadian_phase", ""),
    }, ensure_ascii=False)
    try:
        raw, _ = gen._call_llm(system, user, max_tokens=120, temperature=0.8)
    except Exception as exc:
        print(f"[Fanvue] Caption generation failed: {type(exc).__name__}.")
        return ""
    caption = (raw or "").strip().strip('"').strip("'")
    return caption[:1000]


def choose_photo_for_order(
    upcoming_photos: List[dict],
    topic_hint: str,
    context,
    gen=None,
) -> Dict[str, object]:
    """Choose the best queued photo, audience tier, and optional PPV price for an operator order."""
    if not upcoming_photos:
        return {"file": None, "audience": None, "price": None}
    valid_files = [str(p.get("file") or "") for p in upcoming_photos if p.get("file")]
    if not valid_files:
        return {"file": None, "audience": None, "price": None}
    fallback = {"file": valid_files[0], "audience": None, "price": None}
    if gen is None or (len(valid_files) == 1 and not (topic_hint or "").strip()):
        return fallback

    from .generator import parse_json_object
    system = (
        "Choose the single best queued photo from upcoming_photos for this Fanvue post request. "
        "Match lighting and mood to the current local hour and the request, and honor any explicit audience "
        "or PPV price requested. Return ONLY a JSON object: "
        '{"file": "<exact filename from upcoming_photos>", '
        '"audience": "subscribers"|"followers-and-subscribers"|"followers-only"|null, '
        '"price": <integer cents >= 300 or null>}.'
    )
    user = json.dumps({
        "request": (topic_hint or "").strip()[:300],
        "local_time": getattr(context, "local_time_display", ""),
        "day": getattr(context, "day_of_week", ""),
        "phase": getattr(context, "circadian_phase", ""),
        "upcoming_photos": upcoming_photos,
    }, ensure_ascii=False)
    try:
        raw, _ = gen._call_llm(system, user, max_tokens=120, temperature=0.2)
        parsed = parse_json_object(raw)
        if not isinstance(parsed, dict):
            return fallback
        chosen_file = str(parsed.get("file") or "").strip()
        if chosen_file not in valid_files:
            chosen_file = valid_files[0]
        raw_aud = str(parsed.get("audience") or "").strip()
        chosen_aud = raw_aud if raw_aud in VALID_AUDIENCES else None
        raw_price = parsed.get("price")
        chosen_price = (
            int(raw_price)
            if isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool) and int(raw_price) >= 300
            else None
        )
        return {"file": chosen_file, "audience": chosen_aud, "price": chosen_price}
    except Exception as exc:
        print(f"[Fanvue] Photo selection failed, falling back to first queued item: {type(exc).__name__}.")
        return fallback


def publish_chosen_post(
    context,
    *,
    filename: Optional[str] = None,
    audience: Optional[str] = None,
    price_cents: Optional[int] = None,
    impulse: str = "",
    dry_run: bool = False,
    client=None,
    gen=None,
    note=None,
    queue_dir: Optional[pathlib.Path] = None,
    state_path: Optional[pathlib.Path] = None,
    now: Optional[dt.datetime] = None,
) -> Dict[str, object]:
    """Upload and publish one specific queued photo (or the next queued photo) chosen by the Mind."""
    if not config.uses_fanvue:
        return {"status": "disabled"}

    current = now or dt.datetime.now(dt.timezone.utc)
    qdir = pathlib.Path(queue_dir) if queue_dir is not None else DEFAULT_QUEUE_DIR
    spath = pathlib.Path(state_path) if state_path is not None else _default_state_path()
    state = _load_state(spath)

    if state.get("pending_uncertain"):
        return {"status": "pending_uncertain", "file": state["pending_uncertain"].get("file")}

    remaining = queued_items(qdir, state["posted_files"])
    if not remaining:
        return {"status": "empty_queue"}

    if filename:
        img_path = next((p for p in remaining if p.name == filename), None)
        if img_path is None:
            return {"status": "file_not_queued", "file": filename}
    else:
        img_path = remaining[0]

    sidecar = _load_sidecar(img_path)
    chosen_audience = str(audience or sidecar.get("audience") or config.fanvue_audience or "subscribers").strip()
    if chosen_audience not in VALID_AUDIENCES:
        chosen_audience = "subscribers"
    if price_cents is not None:
        chosen_price = int(price_cents) if int(price_cents) >= 300 else None
    else:
        raw_price = sidecar.get("price")
        chosen_price = int(raw_price) if isinstance(raw_price, (int, float)) and int(raw_price) >= 300 else None

    if dry_run:
        return {"status": "dry_run", "file": img_path.name, "audience": chosen_audience, "price": chosen_price, "remaining": len(remaining)}

    if gen is None:
        from .generator import generator as gen
    if client is None:
        client = fanvue_client
    if note is None:
        from .notifier import notifier as note

    caption = _draft_caption(img_path, sidecar, context, gen, impulse=impulse, audience=chosen_audience, price_cents=chosen_price)
    if not caption:
        return {"status": "caption_unavailable", "file": img_path.name}

    found = privacy_guard.screen(caption, dry_run=False)
    if found:
        print("[Fanvue] Caption held back by privacy check.")
        return {"status": "held_back", "file": img_path.name, "found": found}

    image_bytes = img_path.read_bytes()
    media_uuid = client.upload_media(image_bytes, img_path.name, name=_cue_from_filename(img_path) or img_path.stem)
    if not media_uuid:
        return {"status": "upload_failed", "file": img_path.name}

    created = client.create_post(
        caption,
        [media_uuid],
        audience=chosen_audience,
        price_cents=chosen_price,
    )
    if not created:
        if getattr(client, "last_outcome", "") == "uncertain":
            state["pending_uncertain"] = {
                "file": img_path.name,
                "media_uuid": media_uuid,
                "at": current.isoformat(),
            }
            _save_state(spath, state, save_vault=(state_path is None))
            return {"status": "post_uncertain", "file": img_path.name}
        return {"status": "post_failed", "file": img_path.name}

    post_uuid = str(created.get("uuid") or "")
    state["posted_files"].append(img_path.name)
    state["last_post_at"] = current.isoformat()
    state["posts_history"] = (state["posts_history"] + [{
        "file": img_path.name,
        "post_uuid": post_uuid,
        "audience": chosen_audience,
        "price": chosen_price,
        "caption": caption[:160],
        "at": current.isoformat(),
    }])[-50:]

    left_after = len(remaining) - 1
    if left_after <= config.fanvue_low_queue_alert and not state.get("low_queue_alerted_at"):
        state["low_queue_alerted_at"] = current.isoformat()
        try:
            note.ask_operator(
                f"Fanvue photo queue is running low: {left_after} image(s) left in fanvue_queue/.",
                context="Fanvue queue alert",
                dry_run=False,
            )
        except Exception as exc:
            print(f"[Fanvue] Low-queue alert failed: {type(exc).__name__}.")
    elif left_after > config.fanvue_low_queue_alert and state.get("low_queue_alerted_at"):
        state["low_queue_alerted_at"] = None

    _save_state(spath, state, save_vault=(state_path is None))
    print(f"[Fanvue] Posted {img_path.name} (audience={chosen_audience}, remaining={left_after}).")
    return {"status": "posted", "file": img_path.name, "post_uuid": post_uuid, "caption": caption[:160], "remaining": left_after}


def run_fanvue_step(
    context,
    *,
    dry_run: bool = False,
    client=None,
    gen=None,
    note=None,
    queue_dir: Optional[pathlib.Path] = None,
    state_path: Optional[pathlib.Path] = None,
    now: Optional[dt.datetime] = None,
) -> Dict[str, object]:
    """Timer-based fallback runner that checks cooldown/deep_night and delegates to ``publish_chosen_post``."""
    if not config.uses_fanvue or config.fanvue_post_every_hours <= 0:
        return {"status": "disabled"}

    current = now or dt.datetime.now(dt.timezone.utc)
    spath = pathlib.Path(state_path) if state_path is not None else _default_state_path()
    state = _load_state(spath)

    if state.get("pending_uncertain"):
        return {"status": "pending_uncertain", "file": state["pending_uncertain"].get("file")}

    if getattr(context, "circadian_phase", "") == "deep_night":
        return {"status": "deep_night"}

    last_at = _parse_iso(state.get("last_post_at"))
    if last_at is not None:
        elapsed_h = (current - last_at).total_seconds() / 3600.0
        if elapsed_h < config.fanvue_post_every_hours:
            return {"status": "cooldown", "hours_remaining": round(config.fanvue_post_every_hours - elapsed_h, 2)}

    return publish_chosen_post(
        context,
        dry_run=dry_run,
        client=client,
        gen=gen,
        note=note,
        queue_dir=queue_dir,
        state_path=state_path,
        now=current,
    )
