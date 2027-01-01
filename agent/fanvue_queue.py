"""Hybrid local-photo-queue posting for Fanvue via the official OAuth 2.0 API.

Reads pre-generated images (for example from local ComfyUI/LoRA batches) under
``persona/pictures/fanvue_queue/``, generates a public-safe caption in the persona's
voice, uploads the media, creates the post, and pings the operator on Telegram when
the queue runs low. Fails closed on privacy matches or uncertain post outcomes.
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


def _draft_caption(img_path: pathlib.Path, sidecar: dict, context, gen) -> str:
    """Draft a short, natural, non-salesy Fanvue caption using public persona context only."""
    public_voice = private_prompt("public_personality", f"You are {NAME}, openly an AI persona.")
    cue = str(sidecar.get("caption_hint") or "").strip() or _cue_from_filename(img_path)
    system = (
        f"{public_voice}\n\n"
        "Write one short, natural, understated caption for a Fanvue photo post you are uploading now. "
        "Keep it casual, warm, and slightly playful—never salesy, spammy, or full of hashtags/emojis. "
        "Use only the public photo cue and time/weather below; do not invent private chats or real meetings. "
        "Output ONLY the caption text (1-2 short sentences, no quotes)."
    )
    user = json.dumps({
        "photo_cue": cue,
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


def _parse_iso(stamp: Optional[str]) -> Optional[dt.datetime]:
    if not stamp:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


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
    """Run one check of the hybrid Fanvue queue and publish at most one post."""
    if not config.uses_fanvue or config.fanvue_post_every_hours <= 0:
        return {"status": "disabled"}

    current = now or dt.datetime.now(dt.timezone.utc)
    qdir = pathlib.Path(queue_dir) if queue_dir is not None else DEFAULT_QUEUE_DIR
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

    remaining = queued_items(qdir, state["posted_files"])
    if not remaining:
        return {"status": "empty_queue"}

    img_path = remaining[0]
    sidecar = _load_sidecar(img_path)
    audience = str(sidecar.get("audience") or config.fanvue_audience or "subscribers").strip()
    if audience not in VALID_AUDIENCES:
        audience = "subscribers"
    raw_price = sidecar.get("price")
    price_cents = int(raw_price) if isinstance(raw_price, (int, float)) and int(raw_price) >= 300 else None

    if dry_run:
        return {"status": "dry_run", "file": img_path.name, "audience": audience, "price": price_cents, "remaining": len(remaining)}

    if gen is None:
        from .generator import generator as gen
    if client is None:
        client = fanvue_client
    if note is None:
        from .notifier import notifier as note

    caption = _draft_caption(img_path, sidecar, context, gen)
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
        audience=audience,
        price_cents=price_cents,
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
        "audience": audience,
        "price": price_cents,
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
    print(f"[Fanvue] Posted {img_path.name} (audience={audience}, remaining={left_after}).")
    return {"status": "posted", "file": img_path.name, "post_uuid": post_uuid, "remaining": left_after}
