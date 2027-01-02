"""Fanvue posting engine via the official OAuth 2.0 API.

Prefers live local ComfyUI generation for fresh coherent 1 to 3 photo sets
whenever ComfyUI is reachable (never calling Kie), and automatically falls
back to pre-generated single photos under ``persona/pictures/fanvue_queue/``
when ComfyUI is offline. Multi-photo sets fail closed when ComfyUI is offline
so unrelated pool images are never stitched together.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import pathlib
import re
import time
from typing import Any

from PIL import Image

from . import comfy_engine, privacy_guard
from .config import config
from .fanvue_client import LIVE_CACHE_TTL, VALID_AUDIENCES, FanvueClient, fanvue_client
from .persona import NAME, PICTURES
from .private_prompts import private_prompt
from .storage import read_json, write_json

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
DEFAULT_QUEUE_DIR = PICTURES / "fanvue_queue"
_LIVE_CACHE_TTL = LIVE_CACHE_TTL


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


def queued_items(queue_dir: pathlib.Path, posted_files: list[str]) -> list[pathlib.Path]:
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


def _parse_iso(stamp: str | None) -> dt.datetime | None:
    if not stamp:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC)
    except ValueError:
        return None


def _hours_since(stamp: str | None, current: dt.datetime) -> float | None:
    parsed = _parse_iso(stamp)
    if parsed is None:
        return None
    return round(max(0.0, (current - parsed).total_seconds() / 3600.0), 1)


def mind_snapshot(
    *,
    queue_dir: pathlib.Path | None = None,
    state_path: pathlib.Path | None = None,
    now: dt.datetime | None = None,
    limit: int = 6,
    comfy_available: bool | None = None,
    include_live: bool = False,
    client=None,
) -> dict[str, object]:
    """Public-safe Fanvue state shown to the Mind decision engine."""
    current = now or dt.datetime.now(dt.UTC)
    qdir = pathlib.Path(queue_dir) if queue_dir is not None else DEFAULT_QUEUE_DIR
    spath = pathlib.Path(state_path) if state_path is not None else _default_state_path()
    state = _load_state(spath)
    remaining = queued_items(qdir, state["posted_files"])
    hours_ago = _hours_since(state.get("last_post_at"), current)
    min_interval = float(config.fanvue_post_every_hours or 0.0)
    pending_unc = bool(state.get("pending_uncertain"))
    cooldown_ok = hours_ago is None or hours_ago >= min_interval
    comfy_live = comfy_engine.is_comfyui_available() if comfy_available is None else bool(comfy_available)
    can_post = bool(config.uses_fanvue and min_interval > 0 and not pending_unc and (comfy_live or remaining) and cooldown_ok)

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
            "source": str(entry.get("source") or "queue"),
            "photo_count": int(entry.get("photo_count") or 1),
            "audience": str(entry.get("audience") or ""),
            "price": entry.get("price"),
            "hours_ago": _hours_since(entry.get("at"), current),
            **({"caption": str(entry["caption"])[:120]} if entry.get("caption") else {}),
        })

    snap: dict[str, object] = {
        "can_post": can_post,
        "comfyui_available": comfy_live,
        "pending_uncertain": pending_unc,
        "hours_since_last_post": hours_ago,
        "min_interval_hours": min_interval,
        "default_audience": config.fanvue_audience,
        "queued_count": len(remaining),
        "upcoming_photos": upcoming,
        "recent_posts": recent,
    }
    if include_live and config.uses_fanvue:
        target_client = fanvue_client if client is None else client
        if isinstance(target_client, FanvueClient):
            live_data = target_client.cached_live_page_overview(post_limit=5, ttl=_LIVE_CACHE_TTL)
        elif client is None and hasattr(target_client, "__dict__"):
            # Backwards-compatibility for tests patching fanvue_queue.fanvue_client with a mock object.
            cache = target_client.__dict__.get("_fanvue_live_cache")
            if isinstance(cache, dict) and cache.get("data") and (time.monotonic() - float(cache.get("at") or 0.0)) < _LIVE_CACHE_TTL:
                live_data = cache["data"]
            else:
                live_data = target_client.live_page_overview(post_limit=5)
                if live_data:
                    target_client.__dict__["_fanvue_live_cache"] = {"at": time.monotonic(), "data": dict(live_data)}
        else:
            live_data = target_client.live_page_overview(post_limit=5)
        if isinstance(live_data, dict):
            for key in ("live_profile", "live_posts", "earnings_summary", "recent_notifications"):
                if live_data.get(key) is not None:
                    snap[key] = live_data[key]
    return snap


def _invalidate_live_cache(client=None) -> None:
    target = fanvue_client if client is None else client
    if isinstance(target, FanvueClient):
        target.invalidate_live_cache()
    elif hasattr(target, "__dict__"):
        target.__dict__.pop("_fanvue_live_cache", None)


def _draft_caption(
    cues: object,
    context,
    gen,
    *,
    impulse: str = "",
    audience: str = "subscribers",
    price_cents: int | None = None,
    text_only: bool = False,
) -> str:
    """Draft a short, natural, conversational Fanvue caption using public persona context only."""
    public_voice = private_prompt("public_personality", f"You are {NAME}, openly an AI persona.")
    if isinstance(cues, (list, tuple)):
        cue_list = [str(c).strip() for c in cues if str(c).strip()]
    else:
        cue_list = [str(cues).strip()] if str(cues or "").strip() else []
    tier_note = (
        "This is a free teaser post for followers and subscribers to spark curiosity. Keep it flirty and natural, never salesy."
        if audience in ("followers-and-subscribers", "followers-only")
        else (
            "This is a paid PPV unlock post. Give a playful, intimate tease that makes opening it feel personal and worth it, never pushy."
            if price_cents
            else "This is an exclusive subscriber-feed post. Keep it warm, close, and conversational, inviting replies."
        )
    )
    kind_note = (
        "Write one short, natural, understated text-only update for your Fanvue feed. "
        if text_only
        else "Write one short, natural, understated caption for a Fanvue photo post you are uploading now. "
    )
    system = (
        f"{public_voice}\n\n"
        f"{tier_note}\n"
        f"{kind_note}"
        "Write like a real person texting. Never use em dashes or en dashes. "
        "Keep it casual, warm, and slightly playful, never spammy, corporate, or full of hashtags or emojis. "
        "Use only the public photo cue(s), your own impulse (if given), and time/weather below; do not invent private chats or real meetings. "
        "Output ONLY the caption text (1-2 short sentences, no quotes)."
    )
    user = json.dumps({
        "photo_cues": cue_list,
        "photo_count": 0 if text_only else max(1, len(cue_list)),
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


def generate_coherent_fanvue_photos(
    scene_idea: str,
    count: int,
    context,
    *,
    gen=None,
    comfy_fn=None,
    dry_run: bool = False,
    ordered: bool = False,
) -> tuple[list[tuple[bytes, str, str]], str, list[str]]:
    """Generate 1 to 3 coherent frames exclusively through local ComfyUI.

    Carries earlier frames' scene/outfit notes into later frames so multi-photo
    sets share the same clothes, room, and lighting. Never calls Kie.
    Returns ``(frames, status, scene_notes)``.
    """
    from .social_actions import scene_note

    if gen is None:
        from .generator import generator as gen
    render = comfy_fn or comfy_engine.generate_via_comfyui
    wanted = max(1, min(int(count or 1), 3))
    base_idea = (scene_idea or "").strip() or "candid Fanvue photo moment"

    frames: list[tuple[bytes, str, str]] = []
    earlier_scenes: list[str] = []

    for index in range(wanted):
        if wanted == 1:
            photo_hint = base_idea
        else:
            prior = f"\nEarlier frame(s) in this same post: {' | '.join(earlier_scenes)}" if earlier_scenes else ""
            photo_hint = (
                f"{base_idea}{prior}\n"
                f"(photo {index + 1} of {wanted}: same outfit, room, and lighting; "
                "a slightly different angle or pose of the exact same moment)"
            )
        scene_desc = gen.determine_image_scene(base_idea, context, hint=photo_hint, image_kind="selfie", allow_adult=True)
        scene = dict(getattr(gen, "last_scene", {}) or {})
        if not scene_desc:
            return [], "scene_unavailable", earlier_scenes

        from .visual_identity import scene_text_for_privacy
        screened_text = scene_text_for_privacy(scene_desc, scene)
        if privacy_guard.screen(screened_text, ordered=ordered, dry_run=dry_run):
            return [], "held_back", earlier_scenes

        if dry_run:
            buf = io.BytesIO()
            Image.new("RGB", (400, 533), color=(215, 210, 205)).save(buf, format="PNG")
            frames.append((buf.getvalue(), f"fanvue_comfy_{index + 1}.png", scene_desc[:120]))
            note_txt = scene_note(scene) or scene_desc[:160]
            earlier_scenes.append(note_txt)
            continue

        accepted = False
        last_status = "comfy_failed"
        for _attempt in range(2):
            img_bytes, _, _, _ = render(
                scene_desc,
                aspect=scene.get("aspect") or "3:4",
                is_selfie=bool(scene.get("is_selfie", True)),
                place=scene.get("place"),
                expression=scene.get("expression"),
                face_in_photo=scene.get("face_in_photo") is not False,
                light=scene.get("light"),
            )
            if not img_bytes:
                last_status = "comfy_failed"
                break
            review_caption = f"Frame {index + 1} of {wanted}: {base_idea}" if wanted > 1 else base_idea
            approved, alt_text = gen.review_image(img_bytes, review_caption, scene_desc, allow_adult=True)
            if approved:
                frames.append((img_bytes, f"fanvue_comfy_{index + 1}.png", str(alt_text or scene_desc[:120])))
                earlier_scenes.append(scene_note(scene) or scene_desc[:160])
                accepted = True
                break
            print(f"[Fanvue] Review rejected frame {index + 1}: {getattr(gen, 'last_review_reason', '') or 'unknown'}")
            last_status = "review_rejected"
        if not accepted:
            return [], last_status, earlier_scenes

    return frames, "ok", earlier_scenes


def _maybe_low_queue_alert(state: dict, left_after: int, current: dt.datetime, note) -> None:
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


def _finalize_fanvue_post(
    *,
    client,
    caption: str,
    media_uuids: list[str],
    audience: str,
    price_cents: int | None,
    publish_at: str | None,
    source: str,
    photo_count: int,
    file_name: str | None,
    state: dict[str, Any],
    spath: pathlib.Path,
    save_vault: bool,
    current: dt.datetime,
    pending_extra: dict[str, Any] | None = None,
    extra_result: dict[str, Any] | None = None,
    mark_posted_file: bool = False,
    low_queue_left: int | None = None,
    note=None,
) -> dict[str, Any]:
    """Create a Fanvue post, persist durable state, clear the live cache, and return the result."""
    created = client.create_post(
        caption,
        media_uuids,
        audience=audience,
        price_cents=price_cents,
        publish_at=publish_at,
    )
    tag: dict[str, Any] = {} if source == "text" else {"source": source}
    if file_name:
        tag["file"] = file_name
    if not created:
        if getattr(client, "last_outcome", "") == "uncertain":
            pending: dict[str, Any] = {"file": file_name, "source": source, "at": current.isoformat()}
            if pending_extra:
                pending.update(pending_extra)
            state["pending_uncertain"] = pending
            _save_state(spath, state, save_vault=save_vault)
            return {"status": "post_uncertain", **tag}
        return {"status": "post_failed", **tag}

    post_uuid = str(created.get("uuid") or "")
    if mark_posted_file and file_name:
        state["posted_files"].append(file_name)
    state["last_post_at"] = current.isoformat()
    state["posts_history"] = (state["posts_history"] + [{
        "file": file_name or "",
        "source": source,
        "photo_count": photo_count,
        "post_uuid": post_uuid,
        "audience": audience,
        "price": price_cents,
        "caption": caption[:160],
        "at": current.isoformat(),
    }])[-50:]
    if low_queue_left is not None:
        _maybe_low_queue_alert(state, low_queue_left, current, note)
    _save_state(spath, state, save_vault=save_vault)
    _invalidate_live_cache(client)
    result: dict[str, Any] = {
        "status": "posted",
        "source": source,
        "photo_count": photo_count,
        "post_uuid": post_uuid,
        "caption": caption[:160],
    }
    if file_name:
        result["file"] = file_name
    if extra_result:
        result.update(extra_result)
    return result


def _normalize_audience(audience: str | None, sidecar_audience: object | None = None) -> str:
    chosen = str(audience or sidecar_audience or config.fanvue_audience or "subscribers").strip()
    return chosen if chosen in VALID_AUDIENCES else "subscribers"


def _draft_and_screen_caption(
    cues: object,
    context,
    gen,
    *,
    impulse: str,
    audience: str,
    price_cents: int | None,
    ordered: bool,
    tag: dict[str, object],
    text_only: bool = False,
) -> tuple[str | None, dict[str, object] | None]:
    """Draft a Fanvue caption and screen it through privacy_guard.

    Returns ``(caption, None)`` on pass, or ``(None, error_result)`` on failure/hold.
    """
    caption = _draft_caption(
        cues,
        context,
        gen,
        impulse=impulse,
        audience=audience,
        price_cents=price_cents,
        text_only=text_only,
    )
    if not caption:
        return None, {"status": "caption_unavailable", **tag}
    found = privacy_guard.screen(caption, ordered=ordered, dry_run=False)
    if found:
        print("[Fanvue] Caption held back by privacy check.")
        return None, {"status": "held_back", **tag, "found": found}
    return caption, None


def _publish_text_post(
    context,
    *,
    chosen_audience: str,
    impulse: str,
    publish_at: str | None,
    dry_run: bool,
    ordered: bool,
    client,
    gen,
    state: dict[str, Any],
    spath: pathlib.Path,
    save_vault: bool,
    current: dt.datetime,
) -> dict[str, object]:
    if dry_run:
        return {"status": "dry_run", "source": "text", "photo_count": 0, "audience": chosen_audience, "price": None}
    caption, error = _draft_and_screen_caption(
        [],
        context,
        gen,
        impulse=impulse,
        audience=chosen_audience,
        price_cents=None,
        ordered=ordered,
        tag={},
        text_only=True,
    )
    if error is not None or caption is None:
        return error or {"status": "caption_unavailable"}
    out = _finalize_fanvue_post(
        client=client,
        caption=caption,
        media_uuids=[],
        audience=chosen_audience,
        price_cents=None,
        publish_at=publish_at,
        source="text",
        photo_count=0,
        file_name=None,
        state=state,
        spath=spath,
        save_vault=save_vault,
        current=current,
    )
    if out["status"] == "posted":
        print(f"[Fanvue] Posted text-only update (audience={chosen_audience}).")
    return out


def _publish_comfyui_post(
    context,
    *,
    wanted: int,
    remaining: list[pathlib.Path],
    scene_idea: str,
    chosen_audience: str,
    price_cents: int | None,
    impulse: str,
    publish_at: str | None,
    dry_run: bool,
    ordered: bool,
    client,
    gen,
    comfy_fn,
    state: dict[str, Any],
    spath: pathlib.Path,
    save_vault: bool,
    current: dt.datetime,
) -> dict[str, object] | None:
    """Attempt a coherent 1-3 photo ComfyUI post.

    Returns ``None`` only when a single-photo connectivity failure should fall
    back to the queue.
    """
    chosen_price = int(price_cents) if price_cents is not None and int(price_cents) >= 300 else None
    if dry_run:
        return {
            "status": "dry_run",
            "source": "comfyui",
            "photo_count": wanted,
            "audience": chosen_audience,
            "price": chosen_price,
            "remaining": len(remaining),
        }
    frames, gen_status, scene_notes = generate_coherent_fanvue_photos(
        scene_idea or impulse,
        wanted,
        context,
        gen=gen,
        comfy_fn=comfy_fn,
        dry_run=False,
        ordered=ordered,
    )
    if gen_status != "ok" or len(frames) != wanted:
        # Fall back to queue only for a single-photo ComfyUI connectivity failure
        if wanted == 1 and gen_status == "comfy_failed" and remaining:
            print("[Fanvue] ComfyUI generation failed for single photo; falling back to fanvue_queue/.")
            return None
        return {"status": gen_status or "generation_failed", "source": "comfyui"}

    cues = [alt for _, _, alt in frames] or scene_notes
    caption, error = _draft_and_screen_caption(
        cues,
        context,
        gen,
        impulse=impulse,
        audience=chosen_audience,
        price_cents=chosen_price,
        ordered=ordered,
        tag={"source": "comfyui"},
    )
    if error is not None or caption is None:
        return error or {"status": "caption_unavailable", "source": "comfyui"}
    media_uuids: list[str] = []
    for img_bytes, fname, alt in frames:
        mid = client.upload_media(img_bytes, fname, name=alt[:80] or fname)
        if not mid:
            return {"status": "upload_failed", "source": "comfyui"}
        media_uuids.append(mid)
    out = _finalize_fanvue_post(
        client=client,
        caption=caption,
        media_uuids=media_uuids,
        audience=chosen_audience,
        price_cents=chosen_price,
        publish_at=publish_at,
        source="comfyui",
        photo_count=wanted,
        file_name=None,
        state=state,
        spath=spath,
        save_vault=save_vault,
        current=current,
        pending_extra={"photo_count": wanted},
        extra_result={"remaining": len(remaining)},
    )
    if out["status"] == "posted":
        print(f"[Fanvue] Posted {wanted} ComfyUI frame(s) (audience={chosen_audience}).")
    return out


def _publish_queue_post(
    context,
    *,
    filename: str | None,
    wanted: int,
    remaining: list[pathlib.Path],
    audience: str | None,
    price_cents: int | None,
    impulse: str,
    publish_at: str | None,
    dry_run: bool,
    ordered: bool,
    client,
    gen,
    note,
    state: dict[str, Any],
    spath: pathlib.Path,
    save_vault: bool,
    current: dt.datetime,
) -> dict[str, object]:
    """Publish a single photo from ``fanvue_queue/`` (offline or single-photo fallback)."""
    if wanted > 1:
        return {"status": "comfyui_unavailable_for_multiphoto"}
    if not remaining:
        return {"status": "empty_queue"}

    if filename:
        img_path = next((p for p in remaining if p.name == filename), None)
        if img_path is None:
            return {"status": "file_not_queued", "file": filename}
    else:
        img_path = remaining[0]

    sidecar = _load_sidecar(img_path)
    chosen_audience = _normalize_audience(audience, sidecar.get("audience"))
    if price_cents is not None:
        chosen_price = int(price_cents) if int(price_cents) >= 300 else None
    else:
        raw_price = sidecar.get("price")
        chosen_price = int(raw_price) if isinstance(raw_price, (int, float)) and int(raw_price) >= 300 else None

    if dry_run:
        return {
            "status": "dry_run",
            "source": "queue",
            "file": img_path.name,
            "photo_count": 1,
            "audience": chosen_audience,
            "price": chosen_price,
            "remaining": len(remaining),
        }

    cue = str(sidecar.get("caption_hint") or "").strip() or _cue_from_filename(img_path)
    caption, error = _draft_and_screen_caption(
        cue,
        context,
        gen,
        impulse=impulse,
        audience=chosen_audience,
        price_cents=chosen_price,
        ordered=ordered,
        tag={"file": img_path.name},
    )
    if error is not None or caption is None:
        return error or {"status": "caption_unavailable", "file": img_path.name}

    image_bytes = img_path.read_bytes()
    media_uuid = client.upload_media(image_bytes, img_path.name, name=_cue_from_filename(img_path) or img_path.stem)
    if not media_uuid:
        return {"status": "upload_failed", "file": img_path.name}

    left_after = len(remaining) - 1
    out = _finalize_fanvue_post(
        client=client,
        caption=caption,
        media_uuids=[media_uuid],
        audience=chosen_audience,
        price_cents=chosen_price,
        publish_at=publish_at,
        source="queue",
        photo_count=1,
        file_name=img_path.name,
        state=state,
        spath=spath,
        save_vault=save_vault,
        current=current,
        pending_extra={"media_uuid": media_uuid},
        extra_result={"remaining": left_after},
        mark_posted_file=True,
        low_queue_left=left_after,
        note=note,
    )
    if out["status"] == "posted":
        print(f"[Fanvue] Posted {img_path.name} (audience={chosen_audience}, remaining={left_after}).")
    return out


def publish_chosen_post(
    context,
    *,
    filename: str | None = None,
    photos: int = 1,
    scene_idea: str = "",
    text_only: bool = False,
    publish_at: str | None = None,
    audience: str | None = None,
    price_cents: int | None = None,
    impulse: str = "",
    dry_run: bool = False,
    ordered: bool = False,
    client=None,
    gen=None,
    note=None,
    queue_dir: pathlib.Path | None = None,
    state_path: pathlib.Path | None = None,
    now: dt.datetime | None = None,
    comfy_available: bool | None = None,
    comfy_fn=None,
) -> dict[str, object]:
    """Publish a Fanvue post: coherent ComfyUI set when live, queue fallback when offline, or text-only."""
    if not config.uses_fanvue:
        return {"status": "disabled"}

    current = now or dt.datetime.now(dt.UTC)
    qdir = pathlib.Path(queue_dir) if queue_dir is not None else DEFAULT_QUEUE_DIR
    spath = pathlib.Path(state_path) if state_path is not None else _default_state_path()
    state = _load_state(spath)

    if state.get("pending_uncertain"):
        return {"status": "pending_uncertain", "file": state["pending_uncertain"].get("file")}

    chosen_audience = _normalize_audience(audience)
    if gen is None:
        from .generator import generator as gen
    if client is None:
        client = fanvue_client
    if note is None:
        from .notifier import notifier as note
    save_vault = state_path is None

    if text_only:
        return _publish_text_post(
            context,
            chosen_audience=chosen_audience,
            impulse=impulse,
            publish_at=publish_at,
            dry_run=dry_run,
            ordered=ordered,
            client=client,
            gen=gen,
            state=state,
            spath=spath,
            save_vault=save_vault,
            current=current,
        )

    wanted = max(1, min(int(photos or 1), 3))
    remaining = queued_items(qdir, state["posted_files"])
    use_comfy = comfy_engine.is_comfyui_available() if comfy_available is None else bool(comfy_available)

    if use_comfy:
        comfy_out = _publish_comfyui_post(
            context,
            wanted=wanted,
            remaining=remaining,
            scene_idea=scene_idea,
            chosen_audience=chosen_audience,
            price_cents=price_cents,
            impulse=impulse,
            publish_at=publish_at,
            dry_run=dry_run,
            ordered=ordered,
            client=client,
            gen=gen,
            comfy_fn=comfy_fn,
            state=state,
            spath=spath,
            save_vault=save_vault,
            current=current,
        )
        if comfy_out is not None:
            return comfy_out

    return _publish_queue_post(
        context,
        filename=filename,
        wanted=wanted,
        remaining=remaining,
        audience=audience,
        price_cents=price_cents,
        impulse=impulse,
        publish_at=publish_at,
        dry_run=dry_run,
        ordered=ordered,
        client=client,
        gen=gen,
        note=note,
        state=state,
        spath=spath,
        save_vault=save_vault,
        current=current,
    )


def run_fanvue_step(
    context,
    *,
    dry_run: bool = False,
    ordered: bool = False,
    client=None,
    gen=None,
    note=None,
    queue_dir: pathlib.Path | None = None,
    state_path: pathlib.Path | None = None,
    now: dt.datetime | None = None,
) -> dict[str, object]:
    """Timer-based fallback runner that checks cooldown/deep_night and delegates to ``publish_chosen_post``."""
    if not config.uses_fanvue or config.fanvue_post_every_hours <= 0:
        return {"status": "disabled"}

    current = now or dt.datetime.now(dt.UTC)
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
