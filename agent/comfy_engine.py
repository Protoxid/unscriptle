"""Optional local ComfyUI fallback engine for image generation.

Tried after Kie.ai GPT Image refuses and before Kie.ai Seedream 5.5 when
``COMFYUI_URL`` and ``COMFYUI_WORKFLOW`` are configured in ``.env``.
No persona names, LoRA files, or triggers are hardcoded here.
"""

from __future__ import annotations

import copy
import json
import math
import pathlib
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from . import places
from .config import PROJECT_ROOT, config
from .net_utils import is_connection_refused as _is_conn_refused
from .persona import worded
from .visual_identity import (
    _COMFY_SELFIE_SKIN,
    LOOKS,
    _not_a_selfie,
    _strip_closeup_prefix,
    _without_phone,
    comfy_phone_optics,
    format_looks_natural,
    how_taken,
    strip_ai_buzzwords,
    wants_intentional_blur,
)

ASPECT_DIMS: dict[str, tuple[int, int]] = {
    "3:4": (896, 1152),
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "2:3": (832, 1248),
    "3:2": (1248, 832),
    "9:16": (768, 1344),
    "16:9": (1344, 768),
}

_WIDGET_KEYS: dict[str, tuple[str, ...]] = {
    "CheckpointLoaderSimple": ("ckpt_name",),
    "UNETLoader": ("unet_name", "weight_dtype"),
    "LoraLoaderModelOnly": ("lora_name", "strength_model"),
    "LoraLoader": ("lora_name", "strength_model", "strength_clip"),
    "CLIPLoader": ("clip_name", "type", "device"),
    "DualCLIPLoader": ("clip_name1", "clip_name2", "type", "device"),
    "CLIPTextEncode": ("text",),
    "ConditioningZeroOut": (),
    "FluxGuidance": ("guidance",),
    "ModelSamplingAuraFlow": ("shift",),
    "ModelSamplingFlux": ("max_shift", "base_shift", "width", "height"),
    "ModelSamplingSD3": ("shift",),
    "EmptySD3LatentImage": ("width", "height", "batch_size"),
    "EmptyLatentImage": ("width", "height", "batch_size"),
    "VAELoader": ("vae_name",),
    "VAEDecode": (),
    "SaveImage": ("filename_prefix",),
    "PreviewImage": (),
    "RandomNoise": ("noise_seed",),
    "BasicGuider": (),
    "CFGGuider": ("cfg",),
    "BasicScheduler": ("scheduler", "steps", "denoise"),
    "KSamplerSelect": ("sampler_name",),
    "SamplerCustomAdvanced": (),
    "KSamplerAdvanced": ("add_noise", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "start_at_step", "end_at_step", "return_with_leftover_noise"),
}

_CONTROL_VALUES = {"fixed", "randomize", "increment", "decrement"}
_UI_ONLY_TYPES = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}
_FIRST_TRIGGER_RE = re.compile(r"^([A-Za-z0-9_-]{2,32}),\s*(.*)$", re.S)
_SHORT_DESC_RE = re.compile(r"^([A-Za-z][A-Za-z0-9' -]{0,36}),\s*")
_PROSE_OPENERS = frozenset({
    "candid", "casual", "photo", "portrait", "selfie", "mirror", "front", "quiet",
    "morning", "evening", "night", "sunny", "rainy", "close", "tight", "wearing",
    "sitting", "standing", "lying", "holding", "walking", "looking", "smiling",
})
_UTILITY_LORA_RE = re.compile(r"(?i)(?:turbo|lightning|hyper|lcm|dmd|distill|(?<![a-z])fast(?<![a-z])|\d+step|realism|detail)")
_EXTREMITY_ONLY_CLOSEUP = re.compile(
    r"(?i)\b(?:hands?|fingers?|fingernails?|nails?|wrists?|palms?|feet|foot|toes?|ankles?|socks?|shoes?)\b"
)
_BODY_IDENTITY_CUE = re.compile(
    r"(?i)\b(?:tattoo|bust|breasts?|boobs?|tits?|chest|cleavage|nipples?|underboob|torso|belly|stomach|"
    r"midriff|waist|navel|abs|ribcage|ribs|back|shoulders?|collarbone|clavicle|hips?|butt\w*|glutes?|ass|"
    r"bum|booty|thighs?|legs?|calves?|calf|knees?|crotch|pelvis|groin|pubic|nude|naked|topless|"
    r"lingerie|underwear|bra|bralette|bikini|panties|thong|bodysuit|swim\w*)\b"
)
_LORA_TYPES = {"LoraLoaderModelOnly", "LoraLoader"}
_POWER_LORA_TYPE = "Power Lora Loader (rgthree)"
_RESOLUTION_SELECTOR_ASPECTS: dict[str, str] = {
    "3:4": "3:4 (Portrait Standard)",
    "9:16": "9:16 (Portrait Widescreen)",
    "1:1": "1:1 (Square)",
    "4:3": "4:3 (Standard)",
    "16:9": "16:9 (Widescreen)",
    "2:3": "2:3 (Portrait Photo)",
    "3:2": "3:2 (Photo)",
    "21:9": "21:9 (Ultrawide)",
}
_RGTHREE_SEED_MAX = 2**50
_COMFY_NEG_BASE = (
    "plastic skin, overly smooth skin, waxy skin, oily skin, greasy skin, glossy skin, shiny skin, "
    "oversharpening, excessive skin retouching, "
    "watermark, text, logo, signature, username, handle, caption"
)
_COMFY_NEG_SOLO = "duplicate person, multiple people"
_COMFY_NEG_NO_PHONE = "phone in hand, holding phone, visible smartphone, smartphone in hand, phone screen, camera in hand, smartphone in foreground, phone propped on bed, phone on furniture"
_COMFY_NEG_MIRROR_ONE_PHONE = "two phones, multiple phones, second phone, extra phone, holding two phones"
_COMFY_NEG_ASYMMETRY = (
    "symmetrical composition, centered frontal pose, standing square to camera, level horizon, "
    "studio catalog pose, tripod photo, external photographer, mirrored symmetry, dead-center framing"
)


def build_comfy_negative_extra(*, is_selfie: bool, face_in_photo: bool = True, taken_mode: str = "in hand") -> str:
    """Build negative-prompt hygiene terms for local ComfyUI workflows."""
    parts = [_COMFY_NEG_BASE]
    if is_selfie:
        parts.append(_COMFY_NEG_SOLO)
        if taken_mode == "mirror":
            parts.append(_COMFY_NEG_MIRROR_ONE_PHONE)
        else:
            parts.append(_COMFY_NEG_NO_PHONE)
        if not face_in_photo:
            parts.append(_COMFY_NEG_ASYMMETRY)
    return ", ".join(parts)


_BLUR_NEGATIVE_TERM_RE = re.compile(
    r"(?i)^(?:very\s+|slightly\s+|too\s+|mild\s+|heavy\s+)?(?:"
    r"blurry|blur|blurred|blurriness|motion\s+blur|hand[- ]?shake(?:\s+blur)?|"
    r"camera\s+shake|out[- ]of[- ]focus|defocus(?:ed)?|soft\s+focus|unfocused"
    r")$"
)


def _is_blur_negative_term(term: str) -> bool:
    return bool(_BLUR_NEGATIVE_TERM_RE.match((term or "").strip()))


def _merge_negative_prompt(existing: str, extra: str, *, allow_blur: bool = False) -> str:
    """Append deduplicated comma-separated negative terms while preserving existing order.

    When ``allow_blur`` is True, omit blur / out-of-focus terms so intentional motion blur,
    hand-shake blur, or soft focus requested by the scene is not suppressed.
    """
    if not (extra or "").strip() and not allow_blur:
        return existing
    items: list[str] = []
    seen = set()
    for raw in f"{existing or ''}, {extra or ''}".split(","):
        term = raw.strip()
        if not term:
            continue
        if allow_blur and _is_blur_negative_term(term):
            continue
        key = term.lower()
        if key not in seen:
            seen.add(key)
            items.append(term)
    return ", ".join(items)


def _is_power_lora_slot(key: str, val: object) -> bool:
    return key.startswith("lora_") and isinstance(val, dict) and "lora" in val and "on" in val


def _needs_character_lora(text: str, face_in_photo: bool) -> bool:
    """Load the character LoRA for face shots and body close-ups; skip only pure hands/feet close-ups."""
    if face_in_photo:
        return True
    head = (text or "").partition(LOOKS)[0]
    if _BODY_IDENTITY_CUE.search(head):
        return True
    return not bool(_EXTREMITY_ONLY_CLOSEUP.search(head))
_LATENT_TYPES = {"EmptySD3LatentImage", "EmptyLatentImage"}
_SAMPLER_TYPES = ("KSampler", "KSamplerAdvanced", "CFGGuider", "BasicGuider", "SamplerCustomAdvanced", "SamplerCustom")
_SEED_NODE_KEYS = {
    "KSampler": "seed",
    "KSamplerAdvanced": "noise_seed",
    "RandomNoise": "noise_seed",
    "SamplerCustom": "noise_seed",
    "Seed (rgthree)": "seed",
}


def _clean_trigger(raw: str) -> str:
    parts = [p.strip() for p in re.split(r"\s*,\s*", (raw or "").strip()) if p.strip()]
    return ", ".join(parts)


def _looks_like_api_graph(workflow: dict) -> bool:
    if not isinstance(workflow, dict) or isinstance(workflow.get("nodes"), list):
        return False
    return bool(workflow) and all(
        isinstance(v, dict) and isinstance(v.get("class_type"), str)
        for v in workflow.values()
    )


def _first_upstream_for_type(node: dict, expected_type: str, links_map: dict[int, list]) -> list | None:
    inputs = [inp for inp in (node.get("inputs") or []) if isinstance(inp, dict) and inp.get("link") is not None]
    for inp in inputs:
        if expected_type and str(inp.get("type") or "") == expected_type and int(inp["link"]) in links_map:
            return list(links_map[int(inp["link"])])
    for inp in inputs:
        if int(inp["link"]) in links_map:
            return list(links_map[int(inp["link"])])
    return None


def _resolve_link(link_ref: list, by_id: dict[str, dict], links_map: dict[int, list], depth: int = 0) -> list | None:
    if not isinstance(link_ref, list) or len(link_ref) != 2 or depth > 16:
        return None
    src_id, src_slot = str(link_ref[0]), int(link_ref[1])
    src_node = by_id.get(src_id)
    if not src_node:
        return [src_id, src_slot]
    src_type = str(src_node.get("type") or "")
    mode = src_node.get("mode", 0)
    if src_type == "Reroute":
        upstream = _first_upstream_for_type(src_node, "", links_map)
        return _resolve_link(upstream, by_id, links_map, depth + 1) if upstream else None
    if mode == 4:  # bypassed node: pass through matching slot type
        outputs = src_node.get("outputs") or []
        out_type = str(outputs[src_slot].get("type") or "") if 0 <= src_slot < len(outputs) and isinstance(outputs[src_slot], dict) else ""
        upstream = _first_upstream_for_type(src_node, out_type, links_map)
        return _resolve_link(upstream, by_id, links_map, depth + 1) if upstream else None
    return [src_id, src_slot]


def ui_to_api_prompt(workflow: dict) -> dict:
    """Convert a ComfyUI UI-format workflow dict into API prompt format.

    If ``workflow`` is already in API format, returns a deep copy unchanged.
    """
    if _looks_like_api_graph(workflow):
        return copy.deepcopy(workflow)

    links_map: dict[int, list] = {}
    for entry in workflow.get("links") or []:
        if isinstance(entry, list) and len(entry) >= 4:
            link_id, origin_id, origin_slot = entry[0], entry[1], entry[2]
            links_map[int(link_id)] = [str(origin_id), int(origin_slot)]

    raw_nodes = [n for n in (workflow.get("nodes") or []) if isinstance(n, dict)]
    by_id = {str(n.get("id")): n for n in raw_nodes}

    api: dict[str, dict] = {}
    for node in raw_nodes:
        if node.get("mode") in (2, 4):  # muted / bypassed
            continue
        node_id = str(node.get("id"))
        class_type = str(node.get("type") or "")
        if not class_type or class_type in _UI_ONLY_TYPES:
            continue

        inputs: dict[str, object] = {}
        for inp in node.get("inputs") or []:
            if not isinstance(inp, dict):
                continue
            name = inp.get("name")
            link_id = inp.get("link")
            if name and link_id is not None and int(link_id) in links_map:
                resolved = _resolve_link(links_map[int(link_id)], by_id, links_map)
                if resolved is not None:
                    inputs[str(name)] = resolved

        raw_widgets = node.get("widgets_values")
        if isinstance(raw_widgets, dict):
            for key, val in raw_widgets.items():
                inputs.setdefault(str(key), val)
        else:
            widgets = list(raw_widgets or [])
            if class_type == "KSampler":
                if len(widgets) == 7 and isinstance(widgets[1], str) and widgets[1].lower() in _CONTROL_VALUES:
                    widgets = [widgets[0], *widgets[2:]]
                for key, val in zip(("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"), widgets, strict=False):
                    inputs.setdefault(key, val)
            elif class_type == "KSamplerAdvanced":
                if len(widgets) >= 10 and isinstance(widgets[2], str) and widgets[2].lower() in _CONTROL_VALUES:
                    widgets = [widgets[0], widgets[1], *widgets[3:]]
                for key, val in zip(_WIDGET_KEYS[class_type], widgets, strict=False):
                    inputs.setdefault(key, val)
            elif class_type == "RandomNoise":
                if widgets:
                    inputs.setdefault("noise_seed", widgets[0])
            else:
                keys = _WIDGET_KEYS.get(class_type, ())
                for key, val in zip(keys, widgets, strict=False):
                    inputs.setdefault(key, val)

        api[node_id] = {"class_type": class_type, "inputs": inputs}
    return api


def _looks_like_trigger_token(token: str) -> bool:
    if not token or token.lower() in _PROSE_OPENERS:
        return False
    return bool(re.search(r"[\d_-]", token)) or (token.isupper() and len(token) <= 16)


def _extract_template_trigger(text: str) -> str:
    raw = (text or "").strip()
    match = _FIRST_TRIGGER_RE.match(raw)
    if not match:
        return ""
    first, rest = match.group(1), match.group(2)
    if not _looks_like_trigger_token(first):
        return ""
    second = _SHORT_DESC_RE.match(rest)
    if second:
        phrase = second.group(1).strip()
        words = phrase.split()
        if 1 <= len(words) <= 3 and phrase.lower().split()[0] not in _PROSE_OPENERS:
            return f"{first}, {phrase}"
    return first


def _trace_positive_encode(graph: dict, node_id: str, visited: set | None = None) -> str | None:
    visited = set() if visited is None else visited
    if node_id in visited or node_id not in graph:
        return None
    visited.add(node_id)
    node = graph[node_id]
    ctype = str(node.get("class_type") or "")
    inputs = node.get("inputs") or {}
    if ctype == "CLIPTextEncode":
        return node_id
    for key in ("positive", "conditioning", "guider", "conditioning_1", "conditioning_to"):
        ref = inputs.get(key)
        if isinstance(ref, list) and ref:
            found = _trace_positive_encode(graph, str(ref[0]), visited)
            if found:
                return found
    return None


def _positive_encode_id(graph: dict) -> str | None:
    """The box for the prompt, or None when it cannot be told: a guess could be the negative one, and the old prompt would be drawn."""
    known = False
    for ctype in _SAMPLER_TYPES:
        for node_id, node in graph.items():
            if node.get("class_type") == ctype:
                known = True
                found = _trace_positive_encode(graph, str(node_id))
                if found:
                    return found
    if known:
        return None
    # A sampler of another make: what it calls positive, or the only box there is.
    for node_id, node in graph.items():
        if isinstance((node.get("inputs") or {}).get("positive"), list):
            return _trace_positive_encode(graph, str(node_id))
    boxes = [node_id for node_id, node in graph.items() if node.get("class_type") == "CLIPTextEncode"]
    return boxes[0] if len(boxes) == 1 else None


def _trace_negative_encode(graph: dict, node_id: str, visited: set | None = None) -> str | None:
    visited = set() if visited is None else visited
    if node_id in visited or node_id not in graph:
        return None
    visited.add(node_id)
    node = graph[node_id]
    ctype = str(node.get("class_type") or "")
    inputs = node.get("inputs") or {}
    if ctype == "CLIPTextEncode":
        return node_id
    if ctype == "ConditioningZeroOut":
        return None
    for key in ("negative", "guider", "conditioning"):
        ref = inputs.get(key)
        if isinstance(ref, list) and ref:
            found = _trace_negative_encode(graph, str(ref[0]), visited)
            if found:
                return found
    return None


def _negative_encode_id(graph: dict) -> str | None:
    """Return a distinct negative CLIPTextEncode node ID, or None if absent or shared with positive."""
    pos_id = _positive_encode_id(graph)
    for ctype in _SAMPLER_TYPES:
        for node_id, node in graph.items():
            if node.get("class_type") == ctype:
                found = _trace_negative_encode(graph, str(node_id))
                if found and found != pos_id:
                    return found
    for node_id, node in graph.items():
        if isinstance((node.get("inputs") or {}).get("negative"), list):
            found = _trace_negative_encode(graph, str(node_id))
            if found and found != pos_id:
                return found
    return None


def _rewrite_link(graph: dict, old_id: str, old_slot: int, new_ref: list) -> None:
    for node in graph.values():
        inputs = node.get("inputs") or {}
        for key, val in list(inputs.items()):
            if isinstance(val, list) and len(val) == 2 and str(val[0]) == old_id and int(val[1]) == old_slot:
                inputs[key] = list(new_ref)


def _strip_leading_trigger(text: str, trigger: str) -> str:
    clean_text = (text or "").strip()
    clean_trig = _clean_trigger(trigger)
    if not clean_trig:
        return clean_text
    low_text = clean_text.lower()
    low_trig = clean_trig.lower()
    if low_text == low_trig:
        return ""
    if low_text.startswith(low_trig + ","):
        return clean_text[len(clean_trig) + 1:].strip(" ,")
    if low_text.startswith(low_trig + " "):
        return clean_text[len(clean_trig):].strip(" ,")
    return clean_text


def _is_utility_lora(lora_name: str) -> bool:
    return bool(_UTILITY_LORA_RE.search(lora_name or ""))


def _character_lora_ids(graph: dict, lora_override: str = "") -> set:
    lora_ids = [
        node_id for node_id, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") in _LORA_TYPES
    ]
    if len(lora_ids) <= 1:
        return set(lora_ids)
    if lora_override:
        matched = {
            nid for nid in lora_ids
            if str((graph[nid].get("inputs") or {}).get("lora_name") or "").lower() == lora_override.lower()
        }
        if matched:
            return matched
    non_utility = {
        nid for nid in lora_ids
        if not _is_utility_lora(str((graph[nid].get("inputs") or {}).get("lora_name") or ""))
    }
    return non_utility or set(lora_ids)


def _parse_lora_strength(raw: str) -> float | None:
    if not raw or not str(raw).strip():
        return None
    try:
        val = float(str(raw).strip())
    except ValueError:
        print("[ComfyUI] Ignoring invalid COMFYUI_LORA_STRENGTH value.")
        return None
    if not math.isfinite(val) or not (0.0 <= val <= 3.0):
        print("[ComfyUI] Ignoring out-of-range COMFYUI_LORA_STRENGTH value.")
        return None
    return val


def _subject_cue_from_trigger(trigger: str) -> str:
    """Keep non-token descriptive subject cues (e.g. from COMFYUI_TRIGGER) without leaking LoRA tokens into headless close-ups."""
    kept = [
        seg.strip()
        for seg in _clean_trigger(trigger).split(",")
        if seg.strip() and not _looks_like_trigger_token(seg.strip())
    ]
    return ", ".join(kept) if kept else worded("woman")


_PHONE_SCREEN_LIGHT_RE = re.compile(
    r"(?i)\b(?:(?:the|a|her|his|their)\s+)?(?:smart|cell\s?|mobile\s|i)?phone(?:'s)?\s+screen\b"
)
_PHONE_FLASH_LIGHT_RE = re.compile(
    r"(?i)\b(?:smart|cell\s?|mobile\s|i)?phone(?:'s)?\s+flash\b"
)


def _clean_comfy_light(light: str, *, allow_phone: bool) -> str:
    """Sanitize lighting descriptions so non-mirror selfies do not mention 'phone screen' and trigger a phone in hand."""
    lit = strip_ai_buzzwords(light or "")
    if not lit or allow_phone:
        return lit
    lit = _PHONE_SCREEN_LIGHT_RE.sub("soft ambient glow", lit)
    lit = _PHONE_FLASH_LIGHT_RE.sub("direct flash", lit)
    return _without_phone(lit)


_SELF_TIMER_PROP_RE = re.compile(
    r"(?i)[\s,]*\bself[- ]timer(?:\s+(?:photo|shot))?\s+(?:propp?ed\s+(?:up\s+)?on|resting\s+on|from|on)\s+[^,;.]*"
)
_TOP_DOWN_POV_RE = re.compile(
    r"(?i)\b(?:top[- ]down|first[- ]person|from\s+chest\s+height|tilted\s+down\s+along|looking\s+down(?:ward)?\s+(?:from|along))\b"
)


_ANGLE_LEAD_RE = re.compile(r"(?i)^(?:handheld|top[- ]down|first[- ]person|pov|looking\s+down|cropped|downward)\b")
_BURIED_UNDER_COVERS_RE = re.compile(
    r"(?i)\b(?:buried|wrapped|tucked|curled\s+up)\s+(?:up\s+)?(?:under|in)\s+(?:a\s+|the\s+)?(?:[a-z-]+\s+){0,3}(?:duvet|blanket|comforter|quilt|covers|sheets)\b"
)


def _should_apply_body_anchor(scene_text: str) -> bool:
    """Apply body proportions on clothed and revealing selfies; skip only when buried under bedding."""
    return not bool(_BURIED_UNDER_COVERS_RE.search(scene_text or ""))


def build_comfy_prompt_text(
    scene_description: str,
    *,
    is_selfie: bool,
    expression: str | None = None,
    place: str | None = None,
    face_in_photo: bool = True,
    light: str | None = None,
    trigger: str = "",
    body_anchor: str = "",
) -> str:
    """Build a lean candid phone-snapshot prompt suited for local text-to-image + LoRA."""
    scene_head, _, looks_tail = (scene_description or "").strip().rstrip(".").partition(LOOKS)
    clean_trig = _clean_trigger(trigger)
    clean = strip_ai_buzzwords(scene_head)
    clean = _strip_leading_trigger(clean, clean_trig)
    looks_natural = format_looks_natural(looks_tail, clean)

    parts: list[str] = []
    use_lora = is_selfie and _needs_character_lora(scene_head, face_in_photo)
    taken_mode = how_taken(clean) if is_selfie else ""
    if use_lora and clean_trig:
        parts.append(clean_trig)
    if is_selfie:
        solo_cue = worded("solo single woman alone")
        if not face_in_photo:
            raw_body = _not_a_selfie(clean)
            body_desc = _strip_closeup_prefix(raw_body if taken_mode == "mirror" else _without_phone(raw_body))
            if use_lora:
                low_body = body_desc.lower()
                if taken_mode == "mirror":
                    if "neck down" in low_body or "out of frame" in low_body:
                        lead = (
                            f"crooked off-center mirror phone photo, asymmetrical angle, solo, {body_desc}"
                            if body_desc
                            else "crooked off-center mirror phone photo, asymmetrical angle, solo"
                        )
                    elif body_desc:
                        lead = f"crooked off-center mirror phone photo cropped from the neck down, asymmetrical angle, solo, {body_desc}"
                    else:
                        lead = "crooked off-center mirror phone photo cropped from the neck down, asymmetrical angle, solo"
                elif _TOP_DOWN_POV_RE.search(body_desc):
                    lead = f"first-person top-down POV camera shot looking downward from her own chest, crooked off-center asymmetrical angle, solo, {body_desc}"
                elif "neck down" in low_body or "out of frame" in low_body:
                    body_is_angle = bool(_ANGLE_LEAD_RE.search(body_desc))
                    lead = (
                        f"tight close-up phone photo, crooked off-center asymmetrical angle, solo, {body_desc}"
                        if (body_desc and body_is_angle)
                        else (
                            f"tight close-up phone photo, crooked off-center asymmetrical angle, solo, zoomed in on {body_desc}"
                            if body_desc
                            else "tight close-up phone photo, crooked off-center asymmetrical angle, solo"
                        )
                    )
                elif body_desc:
                    body_is_angle = bool(_ANGLE_LEAD_RE.search(body_desc))
                    lead = (
                        f"tight close-up phone photo cropped from the neck down, crooked off-center asymmetrical angle, solo, {body_desc}"
                        if body_is_angle
                        else f"tight close-up phone photo cropped from the neck down, crooked off-center asymmetrical angle, solo, zoomed in on {body_desc}"
                    )
                else:
                    lead = "tight close-up phone photo cropped from the neck down, crooked off-center asymmetrical angle, solo"
            else:
                cue = _subject_cue_from_trigger(clean_trig)
                if cue and cue.lower() not in body_desc.lower():
                    body_desc = re.sub(r"(?i)^(?:her|his|their)\s+", "", body_desc).strip()
                    prefix = f"{cue}'s" if cue.lower().startswith(("a ", "an ")) else f"a {cue}'s"
                    subject = f"{prefix} {body_desc}" if body_desc else cue
                else:
                    subject = body_desc
                if "out of frame" in subject.lower():
                    lead = f"tightly cropped close-up phone photo of {subject}"
                else:
                    lead = f"tightly cropped close-up phone photo of {subject}, head and face completely out of frame"
        else:
            if taken_mode == "mirror":
                lead = f"mirror selfie holding a phone in front of an ordinary mirror, {solo_cue}, angled off-center pose, {clean}"
            elif taken_mode == "set down":
                clean_timer = _without_phone(_SELF_TIMER_PROP_RE.sub("", clean))
                clean_timer = re.sub(r"\s*,\s*,+", ", ", clean_timer)
                clean_timer = re.sub(r"\s{2,}", " ", clean_timer).strip(" ,")
                lead = f"candid self-timer photo at natural room height, {solo_cue}, {clean_timer}"
            else:
                lead = f"front-camera phone selfie at arm's length, {solo_cue}, {_without_phone(clean)}"
        parts.append(lead)
        clean_anchor = strip_ai_buzzwords(body_anchor or "")
        if use_lora and clean_anchor and clean_anchor.lower() not in clean.lower() and _should_apply_body_anchor(clean):
            parts.append(clean_anchor)
        expr_clean = strip_ai_buzzwords(expression or "") if (is_selfie and face_in_photo) else ""
        if expr_clean:
            parts.append(expr_clean)
    else:
        suffix = "" if "no people" in clean.lower() else ", no people"
        parts.append(f"casual phone photo of {clean}{suffix}")
    if looks_natural:
        parts.append(looks_natural)
    from .memory_store import memory_store
    place_clean = strip_ai_buzzwords(place or "") or strip_ai_buzzwords(memory_store.home_place() or "")
    if place_clean:
        parts.append(f"in {place_clean}")
    lit_clean = _clean_comfy_light(light or "", allow_phone=(not is_selfie or taken_mode == "mirror"))
    if lit_clean:
        parts.append(f"lit by {lit_clean}")
    parts.append(comfy_phone_optics(allow_blur=wants_intentional_blur(scene_head)))
    if is_selfie:
        parts.append(_COMFY_SELFIE_SKIN)
    return ", ".join(p for p in parts if p)


def prepare_comfy_prompt(
    api_graph: dict,
    prompt_text: str,
    *,
    aspect: str = "3:4",
    is_selfie: bool = True,
    face_in_photo: bool = True,
    use_lora: bool | None = None,
    lora_override: str = "",
    lora_strength_override: str = "",
    trigger_override: str = "",
    seed: int | None = None,
    negative_extra: str = "",
    allow_blur: bool | None = None,
) -> tuple[dict, str]:
    """Return a ready-to-enqueue API graph and the final prompt string used."""
    graph = copy.deepcopy(api_graph)
    pos_id = _positive_encode_id(graph)
    load_lora = (
        (is_selfie and _needs_character_lora(prompt_text, face_in_photo))
        if use_lora is None
        else bool(use_lora)
    )

    detected_trigger = ""
    if pos_id is not None:
        detected_trigger = _extract_template_trigger(str((graph[pos_id].get("inputs") or {}).get("text") or ""))
    trigger = _clean_trigger(trigger_override or detected_trigger)

    final_prompt = (prompt_text or "").strip()
    if is_selfie and not face_in_photo:
        final_prompt = _not_a_selfie(final_prompt)
    if load_lora and trigger:
        remainder = _strip_leading_trigger(final_prompt, trigger)
        final_prompt = f"{trigger}, {remainder}" if remainder else trigger
    if pos_id is not None:
        graph[pos_id].setdefault("inputs", {})["text"] = final_prompt

    blur_ok = wants_intentional_blur(prompt_text) if allow_blur is None else bool(allow_blur)
    if negative_extra or blur_ok:
        neg_id = _negative_encode_id(graph)
        if neg_id is not None and neg_id != pos_id:
            neg_inputs = graph[neg_id].setdefault("inputs", {})
            existing_neg = str(neg_inputs.get("text") or "")
            neg_inputs["text"] = _merge_negative_prompt(existing_neg, negative_extra, allow_blur=blur_ok)

    parsed_strength = _parse_lora_strength(lora_strength_override)
    target_loras = _character_lora_ids(graph, lora_override)

    for node_id in list(graph.keys()):
        node = graph.get(node_id)
        if not isinstance(node, dict):
            continue
        ctype = node.get("class_type")
        inputs = node.setdefault("inputs", {})
        if ctype == _POWER_LORA_TYPE:
            slots = [(k, v) for k, v in inputs.items() if _is_power_lora_slot(k, v)]
            if lora_override:
                char_slots = [(k, v) for k, v in slots if str(v.get("lora") or "").lower() == lora_override.lower()]
                if not char_slots:
                    char_slots = [(k, v) for k, v in slots if v.get("on") and not _is_utility_lora(str(v.get("lora") or ""))]
            else:
                char_slots = [(k, v) for k, v in slots if v.get("on") and not _is_utility_lora(str(v.get("lora") or ""))]
            for _, slot in char_slots:
                if load_lora:
                    slot["on"] = True
                    if lora_override:
                        slot["lora"] = lora_override
                    if parsed_strength is not None:
                        slot["strength"] = parsed_strength
                else:
                    slot["on"] = False
            continue
        if node_id not in target_loras:
            continue
        if load_lora:
            if lora_override:
                inputs["lora_name"] = lora_override
            if parsed_strength is not None:
                inputs["strength_model"] = parsed_strength
                if ctype == "LoraLoader":
                    cur_clip = inputs.get("strength_clip")
                    if cur_clip not in (0, 0.0):
                        inputs["strength_clip"] = parsed_strength
        else:
            model_src = inputs.get("model")
            clip_src = inputs.get("clip") if ctype == "LoraLoader" else None
            can_bypass_model = isinstance(model_src, list) and len(model_src) == 2
            can_bypass_clip = ctype != "LoraLoader" or (isinstance(clip_src, list) and len(clip_src) == 2)
            if can_bypass_model and can_bypass_clip:
                _rewrite_link(graph, node_id, 0, model_src)
                if ctype == "LoraLoader":
                    _rewrite_link(graph, node_id, 1, clip_src)
                del graph[node_id]
            else:
                inputs["strength_model"] = 0.0
                if ctype == "LoraLoader":
                    inputs["strength_clip"] = 0.0

    width, height = ASPECT_DIMS.get(aspect, ASPECT_DIMS["3:4"])
    chosen_seed = int(seed) if seed is not None else random.randint(1, _RGTHREE_SEED_MAX - 1)
    has_seed_provider = any(
        isinstance(n, dict) and n.get("class_type") in ("Seed (rgthree)", "RandomNoise")
        for n in graph.values()
    )
    for node in graph.values():
        ctype = node.get("class_type")
        inputs = node.setdefault("inputs", {})
        if ctype == "ResolutionSelector" and aspect in _RESOLUTION_SELECTOR_ASPECTS:
            inputs["aspect_ratio"] = _RESOLUTION_SELECTOR_ASPECTS[aspect]
        elif ctype in _LATENT_TYPES:
            if not isinstance(inputs.get("width"), list):
                inputs["width"] = width
            if not isinstance(inputs.get("height"), list):
                inputs["height"] = height
        elif ctype in _SEED_NODE_KEYS:
            key = _SEED_NODE_KEYS[ctype]
            if ctype in ("Seed (rgthree)", "RandomNoise") or not (isinstance(inputs.get(key), list) and has_seed_provider):
                node_seed = chosen_seed
                if ctype == "Seed (rgthree)" and (node_seed > _RGTHREE_SEED_MAX or node_seed < 0):
                    node_seed = ((node_seed - 1) % (_RGTHREE_SEED_MAX - 1)) + 1
                inputs[key] = node_seed
        elif ctype == "PreviewBridge":
            if isinstance(inputs.get("image"), str) and inputs.get("image"):
                inputs["image"] = ""
        elif ctype == "SaveImage":
            inputs["filename_prefix"] = "unscriptle"

    return graph, final_prompt


def load_workflow(comfyui_url: str, workflow_ref: str, home: pathlib.Path | None = None) -> tuple[dict | None, str]:
    """Load a workflow JSON from a local file path or from ComfyUI's userdata workflow library. ``home``: a character's folder, else the one that runs."""
    ref = (workflow_ref or "").strip().strip('"')  # Windows copies a path with quotes around it
    if not ref:
        return None, ""

    for candidate in ((home or places.home()) / ref, pathlib.Path(ref), PROJECT_ROOT / ref):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                return (data, candidate.stem) if isinstance(data, dict) else (None, "")
            except Exception as exc:
                print(f"[ComfyUI] Could not read workflow file: {type(exc).__name__}")
                return None, ""

    if not comfyui_url:
        return None, ""

    filename = ref if ref.lower().endswith(".json") else f"{ref}.json"
    encoded = urllib.parse.quote(f"workflows/{filename}", safe="")
    url = f"{comfyui_url.rstrip('/')}/api/userdata/{encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": "PersonaBase/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return (data, pathlib.Path(filename).stem) if isinstance(data, dict) else (None, "")
    except Exception as exc:
        print(f"[ComfyUI] Could not fetch workflow: {type(exc).__name__}")
        return None, ""


def _get(url: str, timeout: float = 5):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "PersonaBase/1.0"}), timeout=timeout) as answer:
        return json.loads(answer.read(20_000_000).decode("utf-8"))


def _choices(spec) -> list | None:
    """The values a node offers for one of its fields, in ComfyUI's older or newer way to write them; None when it is no list."""
    if not isinstance(spec, list) or not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    options = spec[1].get("options") if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict) else None
    return options if isinstance(options, list) else None


_LORA_NAME_CACHE: dict[tuple[str, str], tuple[float, str]] = {}
_LORA_CACHE_TTL = 300.0


def _lora_name(url: str, lora: str) -> str:
    """The LoRA as ComfyUI knows it. It lists files below its LoRA folder, so a whole path is refused there."""
    plain = lambda value: str(value).replace("\\", "/").lower()
    lora = (lora or "").strip().strip('"')
    if not re.match(r"[A-Za-z]:|[\\/~]", lora):
        return lora
    cache_key = (url.rstrip("/"), lora)
    cached = _LORA_NAME_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < _LORA_CACHE_TTL:
        return cached[1]
    known = []
    for loader in sorted(_LORA_TYPES):
        try:
            fields = ((_get(f"{url}/object_info/{loader}").get(loader) or {}).get("input") or {}).get("required") or {}
            known += _choices(fields.get("lora_name")) or []
        except Exception:
            continue
    fits = [name for name in known if plain(lora).endswith("/" + plain(name))]
    resolved = max(fits, key=len) if fits else re.split(r"[\\/]", lora)[-1]
    if known:
        _LORA_NAME_CACHE[cache_key] = (time.monotonic(), resolved)
    return resolved


def _misfits(graph: dict, nodes: dict) -> list[str]:
    """What ComfyUI would refuse in this graph, or what would leave the app without a picture."""
    unknown = sorted({n["class_type"] for n in graph.values() if not nodes.get(n["class_type"])})
    if unknown:
        return ["ComfyUI does not know these nodes: " + ", ".join(unknown[:5]) + ". Install what is missing. If they work in ComfyUI itself, save the workflow with Export (API) and enter that file."]
    if _positive_encode_id(graph) is None:
        return ["The app cannot tell where the prompt goes, so this workflow is not used. The sampler's positive input has to come from a CLIP Text Encode node."]
    if not any(nodes[n["class_type"]].get("output_node") for n in graph.values()):
        return ["The workflow saves no picture. Add a Save Image node."]
    lost, missing = set(), set()
    plain = lambda value: str(value).replace("\\", "/").lower()
    for node in graph.values():
        fields, given = nodes[node["class_type"]].get("input") or {}, node.get("inputs") or {}
        for kind in ("required", "optional"):
            for name, spec in (fields.get(kind) or {}).items():
                if kind == "required" and not any(key == name or key.startswith(name + ".") for key in given):
                    lost.add(node["class_type"])
                choices = _choices(spec)
                if choices and isinstance(given.get(name), str) and plain(given[name]) not in map(plain, choices):
                    missing.add(given[name])
    said = []
    if lost:
        said.append("Settings of these nodes could not be read: " + ", ".join(sorted(lost)[:5]) + ". In ComfyUI, save the workflow with Export (API) and enter that file.")
    if missing:
        said.append("ComfyUI does not have: " + ", ".join(sorted(missing)[:5]) + ".")
    return said


def _about_lora(graph: dict, lora: str) -> dict:
    loras = [str((graph[i].get("inputs") or {}).get("lora_name") or "") for i in _character_lora_ids(graph, lora)]
    for node in graph.values():
        if isinstance(node, dict) and node.get("class_type") == _POWER_LORA_TYPE:
            for k, v in (node.get("inputs") or {}).items():
                if _is_power_lora_slot(k, v) and v.get("on"):
                    name = str(v.get("lora") or "")
                    if name and (not lora or name.lower() == lora.lower()):
                        loras.append(name)
    if lora and not loras:
        return {"ok": None, "says": f"The workflow has no LoRA node, so {lora} is not used and every photo can show a different face."}
    own = [name for name in loras if name and (lora or not _is_utility_lora(name))]
    if not own:
        return {"ok": None, "says": "No LoRA of the character: every photo can show a different face. ComfyUI does not get the pictures under Appearance."}
    return {"ok": True, "says": f"The LoRA {own[0]} is used for the character."}


def check(url: str, workflow: str, lora: str = "", home: pathlib.Path | None = None) -> list[dict]:
    """Whether photos could be made this way: [{ok, says}], with ok None for a warning. It only asks; nothing is drawn."""
    url = (url or "").strip().rstrip("/")
    if not url:
        return [{"ok": False, "says": "Enter the address first, usually http://127.0.0.1:8188."}]
    if not url.startswith(("http://", "https://")):
        return [{"ok": False, "says": "The address must start with http:// or https://."}]
    try:
        _get(f"{url}/system_stats")
    except Exception:
        return [{"ok": False, "says": f"ComfyUI does not answer at {url}. Start it, then test again."}]
    rows = [{"ok": True, "says": "ComfyUI answers."}]
    if not (workflow or "").strip():
        return rows + [{"ok": False, "says": "Enter a workflow: the name of one saved in ComfyUI, or the path to a JSON file."}]
    found, _ = load_workflow(url, workflow, home)
    graph = ui_to_api_prompt(found) if found else {}
    if not graph:
        return rows + [{"ok": False, "says": f"There is no workflow called {workflow} in ComfyUI, and no such file."}]
    lora = _lora_name(url, lora)
    graph, _ = prepare_comfy_prompt(graph, "test", use_lora=True, lora_override=lora)
    try:
        nodes = {name: _get(f"{url}/object_info/{urllib.parse.quote(name, safe='')}").get(name) for name in {n["class_type"] for n in graph.values()}}
    except Exception:
        return rows + [{"ok": False, "says": "ComfyUI stopped answering. Test again."}]
    wrong = _misfits(graph, nodes)
    rows.append({"ok": False, "says": " ".join(wrong)} if wrong else {"ok": True, "says": "The workflow fits, and its files are there."})
    about = _about_lora(graph, lora)
    return rows if wrong and about["ok"] else rows + [about]


def _pick_output_image(outputs: dict) -> dict | None:
    temp_pick: dict | None = None
    for node_out in (outputs or {}).values():
        if not isinstance(node_out, dict):
            continue
        for info in node_out.get("images") or []:
            if not isinstance(info, dict) or not info.get("filename"):
                continue
            img_type = str(info.get("type") or "output").lower()
            if img_type == "output":
                return info
            if temp_pick is None:
                temp_pick = info
    return temp_pick


def is_comfyui_available(
    *,
    base_url: str | None = None,
    wf_ref: str | None = None,
    timeout: float = 2.0,
) -> bool:
    """Return True when ComfyUI URL/workflow are configured and /system_stats responds HTTP 200."""
    url = (config.comfyui_url if base_url is None else base_url or "").strip().rstrip("/")
    wf = (config.comfyui_workflow if wf_ref is None else wf_ref or "").strip()
    if not url or not wf:
        return False
    req = urllib.request.Request(f"{url}/system_stats", headers={"User-Agent": "PersonaBase/1.0"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 0) or 0) == 200
    except Exception:
        return False


def generate_via_comfyui(
    scene_description: str,
    *,
    aspect: str = "3:4",
    is_selfie: bool = True,
    place: str | None = None,
    expression: str | None = None,
    face_in_photo: bool = True,
    light: str | None = None,
) -> tuple[bytes | None, str, str, str]:
    """Generate an image via local ComfyUI.

    Returns ``(image_bytes_or_None, prompt_used, prompt_id, model_label)``.
    Returns empty values cleanly when unconfigured, unreachable, or on error so
    the caller can fall through to the next backend.
    """
    base_url = (config.comfyui_url or "").strip().rstrip("/")
    wf_ref = (config.comfyui_workflow or "").strip()
    if not base_url or not wf_ref:
        return None, "", "", ""

    raw_wf, wf_label = load_workflow(base_url, wf_ref)
    if not raw_wf:
        return None, "", "", ""

    api_graph = ui_to_api_prompt(raw_wf)
    if _positive_encode_id(api_graph) is None:
        print("[ComfyUI] Not used: cannot tell where the prompt goes in this workflow. Studio's ComfyUI test says more.")
        return None, "", "", ""
    prompt_text = build_comfy_prompt_text(
        scene_description,
        is_selfie=is_selfie,
        expression=expression,
        place=place,
        face_in_photo=face_in_photo,
        light=light,
        trigger=config.comfyui_trigger,
        body_anchor=config.comfyui_body_anchor,
    )
    use_lora = is_selfie and _needs_character_lora(scene_description, face_in_photo)
    ready_graph, final_prompt = prepare_comfy_prompt(
        api_graph,
        prompt_text,
        aspect=aspect,
        is_selfie=is_selfie,
        face_in_photo=face_in_photo,
        use_lora=use_lora,
        lora_override=_lora_name(base_url, config.comfyui_lora),
        lora_strength_override=config.comfyui_lora_strength,
        trigger_override=config.comfyui_trigger,
        negative_extra=build_comfy_negative_extra(
            is_selfie=is_selfie,
            face_in_photo=face_in_photo,
            taken_mode=how_taken(scene_description),
        ),
        allow_blur=wants_intentional_blur(scene_description),
    )

    payload = {"prompt": ready_graph, "client_id": uuid.uuid4().hex}
    req = urllib.request.Request(
        f"{base_url}/prompt",
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "PersonaBase/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            queued = json.loads(resp.read().decode("utf-8"))
        prompt_id = str(queued.get("prompt_id") or "").strip()
        if not prompt_id:
            print("[ComfyUI] /prompt returned no prompt_id.")
            return None, "", "", ""
    except urllib.error.HTTPError as exc:
        print(f"[ComfyUI] Submit failed: HTTP {exc.code}. Test ComfyUI in Studio says what does not fit.")
        return None, "", "", ""
    except Exception as exc:
        print(f"[ComfyUI] Submit failed: {type(exc).__name__}. Test ComfyUI in Studio says what does not fit.")
        return None, "", "", ""

    model_label = f"comfyui:{wf_label or 'workflow'}"
    timeout = max(5.0, float(config.comfyui_timeout or 180.0))
    deadline = time.monotonic() + timeout
    refused_streak = 0
    while time.monotonic() < deadline:
        time.sleep(1.5)
        try:
            hist_req = urllib.request.Request(
                f"{base_url}/history/{urllib.parse.quote(prompt_id, safe='')}",
                headers={"User-Agent": "PersonaBase/1.0"},
            )
            with urllib.request.urlopen(hist_req, timeout=10) as h_resp:
                hist = json.loads(h_resp.read().decode("utf-8"))
            refused_streak = 0
            entry = hist.get(prompt_id)
            if not isinstance(entry, dict):
                continue
            status = entry.get("status") or {}
            if str(status.get("status_str") or "").lower() == "error":
                print(f"[ComfyUI] Execution failed for {prompt_id}.")
                return None, "", "", ""
            info = _pick_output_image(entry.get("outputs") or {})
            if info:
                params = urllib.parse.urlencode({
                    "filename": info["filename"],
                    "subfolder": info.get("subfolder", ""),
                    "type": info.get("type", "output"),
                })
                dl_req = urllib.request.Request(f"{base_url}/view?{params}", headers={"User-Agent": "PersonaBase/1.0"})
                with urllib.request.urlopen(dl_req, timeout=30) as dl_resp:
                    img_bytes = dl_resp.read()
                if img_bytes:
                    print(f"[ComfyUI] Generated image via {model_label} ({prompt_id}).")
                    return img_bytes, final_prompt, prompt_id, model_label
            if status.get("completed"):
                print(f"[ComfyUI] Completed {prompt_id} with no image output.")
                return None, "", "", ""
        except Exception as exc:
            if _is_conn_refused(exc):
                refused_streak += 1
                if refused_streak >= 3:
                    print("[ComfyUI] Connection refused during poll; aborting.")
                    return None, "", "", ""
            else:
                print(f"[ComfyUI] Poll notice: {type(exc).__name__}")

    print(f"[ComfyUI] Timed out waiting for {prompt_id}.")
    return None, "", "", ""
