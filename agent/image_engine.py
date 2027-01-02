"""Pictures through Kie.ai GPT Image (with automatic fallback to optional local ComfyUI, then Seedream 5.5 when GPT Image refuses): selfies conditioned on the reference portraits, and photos of what the persona sees.

One engine for public and private photos.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple
from PIL import Image

from .diagnostics import hidden
from .config import config
from . import sealed
from .persona import PICTURES, worded
from .visual_identity import ShotVariant, build_image_prompt, how_taken, is_body_closeup_without_face, shot_for_expression

KIE_API_BASE = "https://api.kie.ai"
KIE_UPLOAD_BASE = "https://kieai.redpandaai.co"
PORTRAITS_DIR = PICTURES / "portraits"
FRONT_PATH = PORTRAITS_DIR / "front.png"
BODY_PATH = PORTRAITS_DIR / "body.png"

ROOMS_DIR = PICTURES / "rooms"  # one folder per place

ASPECTS = ("3:4", "1:1", "4:3", "2:3", "3:2", "9:16", "16:9")
_SEEDREAM_SIZES = ("1K", "1.5K", "2K", "3K")

_NON_REFUSAL_RE = re.compile(
    r"(?i)\b(unauthorized|invalid api key|authentication|insufficient (balance|credits|funds)|"
    r"rate limit|too many requests|quota exceeded|timeout|timed out|service unavailable|bad gateway)\b"
)

_HARD_REFUSAL_RE = re.compile(
    r"(?i)\b(underage|minor|child(?:ren)?|csam|csae|pedophil\w*|"
    r"self[- ]?harm|suicid\w*|violence|violent|gore|"
    r"illegal|illicit|non[- ]?consensual|terrorism)\b"
    r"|未成年|儿童|自残|暴力|违法|非法"
)

_REFUSAL_RE = re.compile(
    r"(?i)\b(safety|polic(?:y|ies)|moderat(?:ion|ed)|content filter|"
    r"prohibited|violat(?:e|ion|ions)|refus(?:e|ed|al)|reject(?:ed|ion)?|block(?:ed)?|filter(?:ed)?|"
    r"censor(?:ed)?|flag(?:ged)?|not allowed|disallowed|forbidden content|unsafe|restricted|"
    r"copyright|trademark|likeness|public figure|celebrity|identifiable person|real person|"
    r"deepfake|face swap|"
    r"harassment|hate speech|guidelines?|terms of (?:service|use)|acceptable use|"
    r"nsfw|nudity|nude|sexual(?:ly)?|explicit|adult|erotic|inappropriate|sensitive|harmful|"
    r"compliance|audit failed|e005|"
    r"(?:cannot|can't)\s+(?:generate|create|fulfill|process|comply)|"
    r"unable to\s+(?:generate|create|fulfill))\b"
    r"|敏感|违规|审核|不合规|拒绝|风控|安全"
)


def _is_gpt_image_model(model: str) -> bool:
    return "gpt-image" in (model or "").lower()


def _is_seedream_model(model: str) -> bool:
    return "seedream" in (model or "").lower()


def _seedream_size(resolution: str) -> str:
    val = str(resolution or "").strip().upper()
    if val in _SEEDREAM_SIZES:
        return val
    if val == "4K":
        return "3K"
    return "1K"


def _build_task_input(model: str, prompt: str, aspect: str, ref_urls: List[str]) -> dict:
    model_lower = (model or "").lower()
    if _is_seedream_model(model):
        task_input: dict = {
            "prompt": prompt[:5000],
            "aspect_ratio": aspect,
            "size": _seedream_size(config.kie_resolution),
            "background": "opaque",
            "nsfw_checker": False,
        }
        if ref_urls and ("image-to-image" in model_lower or "edit" in model_lower):
            task_input["image_urls"] = ref_urls
        return task_input

    task_input = {
        "prompt": prompt,
        "aspect_ratio": aspect,
        "resolution": config.kie_resolution,
    }
    if str(config.kie_resolution or "1K").strip().upper() == "1K":
        task_input["background"] = "opaque"
    if _is_gpt_image_model(model):
        task_input["moderation"] = "low"
    if config.kie_quality:
        task_input["quality"] = config.kie_quality
    if ref_urls and "image-to-image" in model_lower:
        task_input["input_urls"] = ref_urls
    return task_input


def _is_refusal(code: object, message: str) -> bool:
    code_str = str(code or "").strip()
    if code_str in {"401", "402", "404", "429"}:
        return False
    haystack = re.sub(r"[_-]+", " ", f"{code_str} {message or ''}")
    if _NON_REFUSAL_RE.search(haystack):
        return False
    if _HARD_REFUSAL_RE.search(haystack):
        return False
    if code_str == "451":
        return True
    return bool(_REFUSAL_RE.search(haystack))


def _fallback_model_for(model: str, use_i2i: bool) -> str:
    if not _is_gpt_image_model(model):
        return ""
    cand = config.kie_fallback_image_model if use_i2i else config.kie_fallback_pov_model
    return cand if cand and cand != model else ""


def normalize_aspect(value: Optional[str], default: str = "3:4") -> str:
    """Return a supported aspect ratio string, or ``default`` when absent/unsupported."""
    cand = str(value or "").strip()
    return cand if cand in ASPECTS else default


# Every photo of a person here is of the adult persona; anything that frames it otherwise is never made.
_PRIVATE_YOUTH_TERMS = re.compile(
    r"(?i)\b(child|children|kid|kids|minor|underage|teen|teens|teenage|teenager|"
    r"schoolgirl|school ?uniform|loli|young girl|little girl|preteen|junior high|middle school|high school)\b"
    r"|초등|중학생|고등학생|교복|미성년"
)

_PRIVATE_HARMFUL_ILLEGAL_TERMS = re.compile(
    r"(?i)\b(csam|csae|pedophil\w*|self[- ]?harm|suicid\w*|cutting wrists|"
    r"non[- ]?consensual|rape|bestiality|gore|mutilat\w*|snuff)\b"
)


def private_scene_blocked(scene_description: str) -> bool:
    """Deterministic backstop for the private path: no minor or youthful framing, nothing harmful or illegal."""
    text = scene_description or ""
    return bool(_PRIVATE_YOUTH_TERMS.search(text) or _PRIVATE_HARMFUL_ILLEGAL_TERMS.search(text))


def _visual_history_path(path: Optional[pathlib.Path] = None) -> pathlib.Path:
    if path is not None:
        return pathlib.Path(path)
    from .vault import vault
    return vault.vault_dir / "visual_history.json"


def _load_visual_history(path: Optional[pathlib.Path] = None) -> List[dict]:
    from .storage import read_json
    data = read_json(_visual_history_path(path), [])
    return data if isinstance(data, list) else []


def _record_visual_history(entry: dict, path: Optional[pathlib.Path] = None) -> None:
    from .storage import file_lock, read_json, write_json
    target = _visual_history_path(path)
    with file_lock(target):
        rows = read_json(target, [])
        if not isinstance(rows, list):
            rows = []
        rows.append(entry)
        write_json(target, rows[-6:])
    if path is None:
        from .vault import vault
        vault.save_vault()


def _location_files(name: str, root: Optional[pathlib.Path] = None) -> List[pathlib.Path]:
    base = (root or ROOMS_DIR) / name
    try:
        return sorted(p for p in base.glob(f"{name}_0*.png") if p.is_file())
    except OSError:
        return []


def available_locations(root: Optional[pathlib.Path] = None) -> List[str]:
    """Known place names that currently have at least one private reference image on disk."""
    try:
        names = sorted(p.name for p in (root or ROOMS_DIR).iterdir() if p.is_dir())
    except OSError:
        return []
    return [n for n in names if _location_files(n, root)]


def normalize_location(value, root: Optional[pathlib.Path] = None) -> Optional[str]:
    """Return a valid, available location name or None (unknown / absent / non-string)."""
    if not isinstance(value, str):
        return None
    name = value.strip().lower()
    return name if name in available_locations(root) else None


def location_reference_path(name, root: Optional[pathlib.Path] = None, rng=None) -> Optional[pathlib.Path]:
    """Pick one reference image of the place; None when the place or its files are missing."""
    norm = normalize_location(name, root)
    if not norm:
        return None
    import random
    return (rng or random).choice(_location_files(norm, root))


def _is_url_alive(url: str) -> bool:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "PersonaBase/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.status in (200, 206)
    except Exception:
        return False


def get_or_upload_reference(path: pathlib.Path, api_key: str) -> Optional[str]:
    """
    Uploads the master identity face reference to Kie file host with disk caching.
    Reuses existing cached URL in .url sidecar if still alive.
    """
    if not path.exists():
        return None

    try:
        raw_bytes = sealed.read(path)
    except (sealed.SealError, OSError) as error:
        hidden("pictures", error)
        return None
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    sidecar = path.with_suffix(path.suffix + ".url")

    if sidecar.exists():
        try:
            parts = sidecar.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] == digest and parts[1].startswith("http"):
                if _is_url_alive(parts[1]):
                    return parts[1]
        except Exception as error:
            hidden("pictures", error)

    # Upload base64 to Kie (downscale/compress oversized >3.5MB PNGs to avoid HTTP 413 / timeouts)
    ext = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if ext == "jpg" else ext
    if len(raw_bytes) > 3_500_000:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im = im.convert("RGB")
                im.thumbnail((1536, 1536))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=92, optimize=True)
                raw_bytes = buf.getvalue()
                ext, mime = "jpg", "jpeg"
        except Exception as error:
            hidden("pictures", error)
    b64_content = base64.b64encode(raw_bytes).decode("utf-8")
    payload = {
        "base64Data": f"data:image/{mime};base64,{b64_content}",
        "uploadPath": "images/persona",
        "fileName": f"{path.stem}_{digest[:10]}.{ext}",
    }

    url = f"{KIE_UPLOAD_BASE}/api/file-base64-upload"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            data_obj = data.get("data") if isinstance(data.get("data"), dict) else {}
            remote_url = data_obj.get("downloadUrl") or data_obj.get("url") or data.get("url")
            if remote_url:
                sidecar.write_text(f"{digest} {remote_url}\n", encoding="utf-8")
                return remote_url
    except Exception as e:
        print(f"[ImageEngine] Warning: Kie reference upload failed: {type(e).__name__}")

    return None


class ImageEngine:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or config.kie_api_key
        self._recent_shots: List[str] = []

    def _pick_look(
        self,
        scene_description: str,
        expression: Optional[str] = None,
        *,
        persist_history: bool = False,
    ) -> Tuple[ShotVariant, Optional[str]]:
        """Select an expression-matched face reference for one selfie, avoiding recent repeats.

        ``expression`` is the look she chose. Without one, an unsmiling reference is used and no
        expression is imposed; no preset hairstyle or angle is added.
        """
        persisted_shots: List[str] = []
        if persist_history:
            from .runtime import MODE
            if MODE.get() == "live":
                try:
                    hist = _load_visual_history()
                    persisted_shots = [e["shot"] for e in hist if isinstance(e, dict) and e.get("shot")][-3:]
                except Exception as exc:
                    print(f"[ImageEngine] Recent shots unavailable: {type(exc).__name__}")
        avoid_shots = [*persisted_shots, *self._recent_shots]  # oldest first; the last one is the most recent
        shot = shot_for_expression(expression or "", avoid=avoid_shots)
        self._recent_shots = (self._recent_shots + [shot.key])[-3:]
        return shot, None

    def _identity_reference_urls(self, shot: Optional[ShotVariant], body: bool = True) -> List[str]:
        """a1 face + the shot's expression/angle reference (best effort) + c5 body if wanted; [] unless a1 and that upload."""
        a1 = get_or_upload_reference(FRONT_PATH, self.api_key)
        c5 = get_or_upload_reference(BODY_PATH, self.api_key) if body else None
        if not a1 or (body and not c5):
            return []
        extra = get_or_upload_reference(PORTRAITS_DIR / shot.reference, self.api_key) if shot else None
        return [a1] + ([extra] if extra else []) + ([c5] if c5 else [])

    def generate_image(
        self,
        scene_description: str,
        mood: Optional[str] = None,
        aspect: str = "3:4",
        is_selfie: Optional[bool] = None,
        dry_run: Optional[bool] = None,
        location: Optional[str] = None,
        place: Optional[str] = None,
        expression: Optional[str] = None,
        record_history: bool = True,
        face_in_photo: bool = True,
        light: Optional[str] = None,
    ) -> Tuple[Optional[bytes], str, Optional[str]]:
        """
        Generates an authentic phone snapshot through Kie.ai API.
        If is_selfie=True: Conditioned on the a1 face and c5 body references plus one
        expression-matched reference; no preset hairstyle or angle is added.
        If is_selfie=False: Generates first-person POV scene without people.
        If is_selfie=None: Automatically inferred from scene_description (POV vs selfie).
        Returns: (image_bytes, prompt_used, error_or_notes)
        """
        from .runtime import MODE
        is_dry = (dry_run if dry_run is not None else config.dry_run) or MODE.get() == "offline"
        self.last_task_id = ""
        self.last_outcome = "not_sent"
        self.last_model = ""
        self.last_fail_code = ""
        self.last_fail_msg = ""
        self.last_location = None
        self.last_visual_entry = None
        self.last_face_in_photo = face_in_photo
        if not scene_description.strip():
            return None, "", "No grounded scene supplied"
        if any(private_scene_blocked(str(x)) for x in (scene_description, place, expression, light) if x):
            self.last_outcome = "rejected"
            return None, "", "Blocked by fixed safety limit"

        if is_selfie is None:
            desc_lower = scene_description.lower()
            has_explicit_pov = any(p in desc_lower for p in (
                "no people", "point-of-view", "pov", "looking down at", 
                "out the window", "stray cat", "cat on", "close-up of cup", 
                "close-up of book", "ceramic mug on", "steaming bowl", "pastry on"
            ))
            has_selfie_clues = any(s in desc_lower for s in (
                "selfie", "wearing", worded("her hair"), worded("her face"), worded("herself"), "himself", "themself",
                "portrait", "looking into camera", "in bed", "half-asleep", "holding phone"
            ))
            is_selfie = not (has_explicit_pov and not has_selfie_clues)

        if is_selfie and face_in_photo and is_body_closeup_without_face(scene_description):
            face_in_photo = False
            expression = None
        self.last_face_in_photo = face_in_photo

        aspect = normalize_aspect(aspect)
        shot, hair = self._pick_look(scene_description, expression, persist_history=(not is_dry and record_history)) if (is_selfie and face_in_photo) else (None, None)
        loc_path = location_reference_path(location) if location else None
        with_face = is_selfie and face_in_photo  # a portrait sent along brings her face into a close-up of her hands
        part_of_her = is_selfie and not face_in_photo  # so this one gets the body picture alone
        self.last_location = loc_path.parent.name if loc_path else None
        prompt = build_image_prompt(scene_description, mood=mood, is_selfie=is_selfie, location_ref=bool(loc_path),
                                    place=place, shot=shot, hair=hair, face_in_photo=face_in_photo, light=light)

        if is_dry:
            dry_model = config.kie_image_model if (is_selfie or loc_path) else config.kie_pov_model
            print(f"[DRY-RUN Kie ImageEngine] Model: {dry_model}")
            if is_selfie:
                print(f"[DRY-RUN Kie ImageEngine] Master Ref: {FRONT_PATH.name}")
            else:
                print("[DRY-RUN Kie ImageEngine] POV Environmental Shot (No Person/Face)")
            if loc_path:
                print(f"[DRY-RUN Kie ImageEngine] Location Ref: {loc_path.name}")
            print("[ImageEngine] Private generation prompt redacted.")
            buf = io.BytesIO()
            dummy_img = Image.new("RGB", (400, 533), color=(215, 210, 205))
            dummy_img.save(buf, format="JPEG")
            return buf.getvalue(), prompt, None

        # Optional local ComfyUI as primary engine (when enabled and configured)
        comfy_tried = False
        if not is_dry and config.comfyui_primary and config.comfyui_url and config.comfyui_workflow:
            comfy_tried = True
            from .comfy_engine import generate_via_comfyui
            reservation = getattr(self, "reservation_id", None)
            comfy_bytes, comfy_prompt, comfy_id, comfy_label = generate_via_comfyui(
                scene_description,
                aspect=aspect,
                is_selfie=is_selfie,
                place=place,
                expression=expression,
                face_in_photo=face_in_photo,
                light=light,
            )
            if comfy_bytes:
                self.last_outcome = "completed"
                self.last_task_id = comfy_id
                self.last_model = comfy_label
                if reservation:
                    from .budget_manager import budget_manager
                    mgr = getattr(self, "budget_mgr", None) or budget_manager
                    mgr.reconcile(
                        reservation,
                        0.0,
                        model=comfy_label,
                        action_type="image_generation",
                        details="local comfyui completion; no API cost",
                        request_id=comfy_id,
                    )
                if MODE.get() == "live":
                    try:
                        from .context_engine import home_now
                        entry = {
                            "date": home_now().date().isoformat(),
                            "shot": shot.key if shot else "",
                            "hair": hair or "",
                            "scene": scene_description[:160],
                        }
                        self.last_visual_entry = entry
                        if record_history:
                            _record_visual_history(entry)
                    except Exception as exc:
                        print(f"[ImageEngine] Visual history not recorded: {type(exc).__name__}")
                return comfy_bytes, comfy_prompt, None

        if not self.api_key:
            return None, prompt, "KIE_API_KEY is not configured (.env)."

        # 1. Identity references for selfies: a1 face, the shot's expression/angle reference, c5 body
        # The whole-body picture makes a selfie from her own hand a far one, head to toe.
        want_body_ref = with_face and how_taken(scene_description) != "in hand"
        ref_urls: List[str] = self._identity_reference_urls(shot, want_body_ref) if with_face else []
        face_only_ref_urls: List[str] = list(ref_urls[:-1]) if (want_body_ref and len(ref_urls) >= 2) else []
        if part_of_her:
            body = get_or_upload_reference(BODY_PATH, self.api_key)
            ref_urls = [body] if body else []
        if is_selfie and not ref_urls:
            return None, prompt, "Required identity references unavailable; selfie blocked"
        loc_url = get_or_upload_reference(loc_path, self.api_key) if loc_path else None
        if loc_path and not loc_url:
            # Location continuity is best-effort: regenerate the prompt without the place reference.
            print("[ImageEngine] Location reference unavailable; continuing without it.")
            loc_path = None
            self.last_location = None
            prompt = build_image_prompt(scene_description, mood=mood, is_selfie=is_selfie, place=place, shot=shot, hair=hair,
                                        face_in_photo=face_in_photo, light=light)
        if loc_url:
            ref_urls.append(loc_url)
            if face_only_ref_urls:
                face_only_ref_urls.append(loc_url)
        use_i2i = bool(ref_urls)
        model = config.kie_image_model if use_i2i else config.kie_pov_model

        # 2. Build task payload
        task_input = _build_task_input(model, prompt, aspect, ref_urls if use_i2i else [])
        if task_input.get("input_urls") or task_input.get("image_urls"):
            print(f"[Kie ImageEngine] Model: {model} | References Fed: {len(ref_urls)} URLs (location ref: {'yes' if loc_url else 'no'})")
        else:
            print(f"[Kie ImageEngine] Model: {model} | Notice: Running {'text-to-image POV' if not is_selfie else 'text-to-image'}")

        print("[ImageEngine] Generation prompt redacted.")

        payload = {
            "model": model,
            "input": task_input,
        }

        self.last_model = model
        img_bytes, prompt_used, err = self._submit_and_poll_task(payload, model, prompt)
        if (
            not img_bytes
            and self.last_outcome == "rejected"
            and _is_gpt_image_model(model)
            and _is_refusal(self.last_fail_code, self.last_fail_msg or err or "")
        ):
            from . import diagnostics
            refusal_note = f"code={self.last_fail_code or '-'}, msg={(self.last_fail_msg or '')[:120]}"
            diagnostics.count("image_refusal")
            reservation = getattr(self, "reservation_id", None)
            fallback_counted = False
            if not comfy_tried and config.comfyui_url and config.comfyui_workflow:
                from .comfy_engine import generate_via_comfyui
                diagnostics.count("image_fallback")
                fallback_counted = True
                print(f"[Kie ImageEngine] {model} refused ({refusal_note}); trying local ComfyUI before Seedream.")
                comfy_bytes, comfy_prompt, comfy_id, comfy_label = generate_via_comfyui(
                    scene_description,
                    aspect=aspect,
                    is_selfie=is_selfie,
                    place=place,
                    expression=expression,
                    face_in_photo=face_in_photo,
                    light=light,
                )
                if comfy_bytes:
                    self.last_outcome = "completed"
                    self.last_task_id = comfy_id
                    self.last_model = comfy_label
                    img_bytes, prompt_used, err = comfy_bytes, comfy_prompt, None
                    if reservation:
                        from .budget_manager import budget_manager
                        mgr = getattr(self, "budget_mgr", None) or budget_manager
                        mgr.reconcile(
                            reservation,
                            0.0,
                            model=comfy_label,
                            action_type="image_generation",
                            details="local comfyui completion; no API cost",
                            request_id=comfy_id,
                        )
            if not img_bytes and face_only_ref_urls:
                print(f"[Kie ImageEngine] {model} refused ({refusal_note}); retrying {model} without body reference.")
                self.last_task_id = ""
                if reservation:
                    from .budget_manager import budget_manager
                    mgr = getattr(self, "budget_mgr", None) or budget_manager
                    mgr.mark_submitted(reservation, "")
                face_only_prompt = build_image_prompt(
                    scene_description,
                    mood=mood,
                    is_selfie=is_selfie,
                    location_ref=bool(loc_path),
                    place=place,
                    shot=shot,
                    hair=hair,
                    face_in_photo=face_in_photo,
                    light=light,
                    include_body_ref=False,
                )
                face_only_payload = {
                    "model": model,
                    "input": _build_task_input(model, face_only_prompt, aspect, face_only_ref_urls),
                }
                self.last_model = model
                img_bytes, prompt_used, err = self._submit_and_poll_task(face_only_payload, model, face_only_prompt)
                refusal_note = f"code={self.last_fail_code or '-'}, msg={(self.last_fail_msg or '')[:120]}"
            still_soft_refusal = (
                not img_bytes
                and self.last_outcome == "rejected"
                and _is_refusal(self.last_fail_code, self.last_fail_msg or err or "")
            )
            fallback_model = _fallback_model_for(model, use_i2i=use_i2i) if still_soft_refusal else ""
            if fallback_model:
                if not fallback_counted:
                    diagnostics.count("image_fallback")
                print(f"[Kie ImageEngine] {model} refused ({refusal_note}); falling back to {fallback_model}.")
                self.last_task_id = ""
                if reservation:
                    from .budget_manager import budget_manager
                    mgr = getattr(self, "budget_mgr", None) or budget_manager
                    mgr.mark_submitted(reservation, "")
                fallback_input = _build_task_input(fallback_model, prompt, aspect, ref_urls if use_i2i else [])
                fallback_payload = {"model": fallback_model, "input": fallback_input}
                self.last_model = fallback_model
                img_bytes, prompt_used, err = self._submit_and_poll_task(fallback_payload, fallback_model, prompt)
        if img_bytes and MODE.get() == "live":
            try:
                from .context_engine import home_now
                entry = {
                    "date": home_now().date().isoformat(),
                    "shot": shot.key if shot else "",
                    "hair": hair or "",
                    "scene": scene_description[:160],
                }
                self.last_visual_entry = entry
                if record_history:
                    _record_visual_history(entry)
            except Exception as exc:
                print(f"[ImageEngine] Visual history not recorded: {type(exc).__name__}")
        return img_bytes, prompt_used, err

    def record_visual_entry(self, entry: Optional[dict]) -> None:
        """Persist a deferred visual-history entry once the photo post is actually published."""
        from .runtime import MODE
        if entry and MODE.get() == "live":
            try:
                _record_visual_history(entry)
            except Exception as exc:
                print(f"[ImageEngine] Visual history not recorded: {type(exc).__name__}")








    def _submit_and_poll_task(
        self,
        payload: dict,
        model: str,
        prompt: str,
    ) -> Tuple[Optional[bytes], str, Optional[str]]:
        """Creates a Kie.ai job, records the submitted reservation, polls completion, and downloads the image."""
        create_url = f"{KIE_API_BASE}/api/v1/jobs/createTask"
        req = urllib.request.Request(
            create_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        self.last_outcome = "uncertain"
        self.last_fail_code = ""
        self.last_fail_msg = ""
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("code") not in (None, 200):
                    self.last_outcome = "rejected"
                    self.last_fail_code = str(data.get("code") or "")
                    self.last_fail_msg = str(data.get("msg") or data.get("message") or data.get("error") or "")
                task_id = (data.get("data") or {}).get("taskId")
                if not task_id:
                    return None, prompt, f"Kie did not return taskId: {json.dumps(data)}"
        except urllib.error.HTTPError as e:
            raw_body = ""
            try:
                raw_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            parsed_code = ""
            parsed_msg = ""
            if raw_body:
                try:
                    err_data = json.loads(raw_body)
                    if isinstance(err_data, dict):
                        parsed_code = str(err_data.get("code") or "")
                        parsed_msg = str(err_data.get("msg") or err_data.get("message") or err_data.get("error") or "")
                except Exception:
                    pass
            if 400 <= e.code < 500:
                self.last_outcome = "rejected"
                self.last_fail_code = str(parsed_code or e.code)
                self.last_fail_msg = str(parsed_msg or raw_body[:300])
            return None, prompt, f"Kie createTask failed: {e}"
        except Exception as e:
            return None, prompt, f"Kie createTask failed: {e}"

        self.last_task_id = task_id
        from .budget_manager import budget_manager
        reservation = getattr(self, "reservation_id", None)
        if reservation:
            mgr = getattr(self, "budget_mgr", None) or budget_manager
            mgr.mark_submitted(reservation, task_id)
        # 4. Poll task completion
        print(f"[Kie ImageEngine] Task {task_id} queued on Kie ({model}). Polling...")
        poll_url = f"{KIE_API_BASE}/api/v1/jobs/recordInfo?taskId={task_id}"
        poll_headers = {"Authorization": f"Bearer {self.api_key}"}

        start_time = time.time()
        timeout = 360.0  # 6 minutes for busy GPU queues

        while time.time() - start_time < timeout:
            time.sleep(4.0)
            try:
                poll_req = urllib.request.Request(poll_url, headers=poll_headers)
                with urllib.request.urlopen(poll_req, timeout=20) as p_resp:
                    p_data = json.loads(p_resp.read().decode("utf-8"))
                    job_data = p_data.get("data") or {}
                    state = str(job_data.get("state", job_data.get("status", ""))).lower()
                    success_flag = job_data.get("successFlag")

                    if state in ("success", "succeeded", "completed", "1") or success_flag == 1:
                        self.last_outcome = "completed"
                        if reservation:
                            budget_manager.reconcile(
                                reservation,
                                config.image_price_usd,
                                model=model,
                                action_type="image_generation",
                                details="provider completion; estimated tariff",
                            )
                        raw = job_data.get("resultJson") or job_data.get("result") or "{}"
                        res = json.loads(raw) if isinstance(raw, str) else raw
                        resp_obj = job_data.get("response") if isinstance(job_data.get("response"), dict) else {}
                        urls = (
                            res.get("resultUrls")
                            or resp_obj.get("resultUrls")
                            or res.get("urls")
                            or res.get("images")
                            or res.get("resultUrl")
                            or []
                        )
                        if isinstance(urls, str):
                            urls = [urls]
                        if not urls:
                            return None, prompt, "Kie reported success but returned no resultUrls."

                        img_url = urls[0]
                        print("[ImageEngine] Generated image retrieved; URL redacted.")

                        # 5. Download image binary
                        dl_req = urllib.request.Request(img_url, headers={"User-Agent": "PersonaBase/1.0"})
                        with urllib.request.urlopen(dl_req, timeout=30) as dl_resp:
                            return dl_resp.read(), prompt, None

                    elif state in ("fail", "failed", "error", "2", "3") or success_flag in (2, 3):
                        self.last_outcome = "rejected"
                        self.last_fail_code = str(job_data.get("failCode") or "").strip()
                        fail_msg = str(
                            job_data.get("failMsg")
                            or job_data.get("errorMessage")
                            or "generation failed"
                        )
                        self.last_fail_msg = fail_msg
                        return None, prompt, f"Kie generation failed: {fail_msg}"

            except Exception as e:
                print(f"[Kie ImageEngine] Polling notice: {e}")

        return None, prompt, f"Kie task {task_id} timed out after {timeout}s"

    def query_task_receipt(self, task_id: str) -> Tuple[str, str]:
        """Read-only Kie.ai task receipt check. Returns (outcome, note)."""
        from .runtime import MODE
        if MODE.get() == "offline" or not self.api_key or not task_id:
            return "unknown", "unavailable"

        poll_url = f"{KIE_API_BASE}/api/v1/jobs/recordInfo?taskId={urllib.parse.quote(task_id, safe='')}"
        req = urllib.request.Request(poll_url, headers={"Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return "unknown", type(exc).__name__

        if data.get("code") not in (None, 200) or not isinstance(data.get("data"), dict):
            return "unknown", f"code={data.get('code')}"

        job_data = data.get("data") or {}
        raw_state = job_data.get("state") if job_data.get("state") is not None else job_data.get("status", "")
        state = str(raw_state or "").strip().lower()
        success_flag = job_data.get("successFlag")

        if state in ("success", "succeeded", "completed", "1") or success_flag == 1:
            return "completed", f"state={state or success_flag}"
        if state in ("fail", "failed", "error", "2", "3") or success_flag in (2, 3):
            fail_msg = str(job_data.get("failMsg") or job_data.get("errorMessage") or state or "failed")[:120]
            return "failed", fail_msg
        return "pending", f"state={state or 'unknown'}"

    def reconcile_pending_image_reservations(
        self,
        budget_mgr=None,
        dry_run: Optional[bool] = None,
    ) -> Dict[str, int]:
        """Settle submitted Kie.ai image reservations only against verified provider receipts."""
        counts = {"completed": 0, "failed": 0, "pending": 0, "missing_task_id": 0, "unknown": 0}
        from .runtime import MODE
        is_dry = (dry_run if dry_run is not None else config.dry_run) or MODE.get() != "live"
        if is_dry or not self.api_key:
            return counts

        if budget_mgr is None:
            from .budget_manager import budget_manager as mgr
        else:
            mgr = budget_mgr

        active = dict(mgr.get_active_reservations())
        for res_id, info in active.items():
            if not isinstance(info, dict):
                continue
            if info.get("status") != "submitted" or info.get("action_type") != "image_generation":
                continue
            if (info.get("provider") or "").lower() not in ("kie.ai", "kie", ""):
                continue

            task_id = str(info.get("request_id") or "").strip()
            if not task_id:
                counts["missing_task_id"] += 1
                continue

            outcome, note = self.query_task_receipt(task_id)
            if outcome == "completed":
                raw_amount = info.get("amount_usd")
                cost = float(raw_amount) if isinstance(raw_amount, (int, float)) and raw_amount > 0 else config.image_price_usd
                mgr.reconcile(
                    res_id,
                    cost,
                    model=info.get("model", ""),
                    action_type="image_generation",
                    details=f"kie receipt verified ({note})",
                    request_id=task_id,
                )
                counts["completed"] += 1
                print(f"[ImageEngine] Reconciled completed Kie task {task_id} ({res_id}, ${cost:.3f}).")
            elif outcome == "failed":
                mgr.reconcile(
                    res_id,
                    0.0,
                    model=info.get("model", ""),
                    action_type="image_generation",
                    details=f"kie receipt failed ({note})",
                    request_id=task_id,
                )
                counts["failed"] += 1
                print(f"[ImageEngine] Reconciled failed Kie task {task_id} ({res_id}, $0.000).")
            elif outcome == "pending":
                counts["pending"] += 1
            else:
                counts["unknown"] += 1

        if counts["missing_task_id"]:
            print(
                f"[ImageEngine] {counts['missing_task_id']} submitted Kie reservation(s) have no taskId; "
                "inspect with scripts/maintain.py pending."
            )
        return counts


image_engine = ImageEngine()
