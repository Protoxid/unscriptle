"""Optional local ComfyUI fallback engine for image generation.

Tried after Kie.ai GPT Image refuses and before Kie.ai Seedream 5.5 when
``COMFYUI_URL`` and ``COMFYUI_WORKFLOW`` are configured in ``.env``.
No persona names, LoRA files, or triggers are hardcoded here.
"""

from __future__ import annotations

import copy
import json
import pathlib
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Dict, List, Optional, Tuple

from .config import config
from .visual_identity import (
    _COMFY_PHONE_OPTICS,
    _COMFY_SELFIE_SKIN,
    LOOKS,
    _not_a_selfie,
    _without_phone,
    how_taken,
    strip_ai_buzzwords,
)

ASPECT_DIMS: Dict[str, Tuple[int, int]] = {
    "3:4": (896, 1152),
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "2:3": (832, 1248),
    "3:2": (1248, 832),
    "9:16": (768, 1344),
    "16:9": (1344, 768),
}

_WIDGET_KEYS: Dict[str, Tuple[str, ...]] = {
    "CheckpointLoaderSimple": ("ckpt_name",),
    "LoraLoaderModelOnly": ("lora_name", "strength_model"),
    "LoraLoader": ("lora_name", "strength_model", "strength_clip"),
    "CLIPLoader": ("clip_name", "type", "device"),
    "CLIPTextEncode": ("text",),
    "ConditioningZeroOut": (),
    "EmptySD3LatentImage": ("width", "height", "batch_size"),
    "EmptyLatentImage": ("width", "height", "batch_size"),
    "VAELoader": ("vae_name",),
    "VAEDecode": (),
    "SaveImage": ("filename_prefix",),
}

_CONTROL_VALUES = {"fixed", "randomize", "increment", "decrement"}
_TRIGGER_RE = re.compile(r"^([A-Za-z0-9_-]{2,32}),\s")
_LORA_TYPES = {"LoraLoaderModelOnly", "LoraLoader"}
_LATENT_TYPES = {"EmptySD3LatentImage", "EmptyLatentImage"}


def _looks_like_api_graph(workflow: dict) -> bool:
    if not isinstance(workflow, dict) or isinstance(workflow.get("nodes"), list):
        return False
    return bool(workflow) and all(
        isinstance(v, dict) and isinstance(v.get("class_type"), str)
        for v in workflow.values()
    )


def ui_to_api_prompt(workflow: dict) -> dict:
    """Convert a ComfyUI UI-format workflow dict into API prompt format.

    If ``workflow`` is already in API format, returns a deep copy unchanged.
    """
    if _looks_like_api_graph(workflow):
        return copy.deepcopy(workflow)

    links_map: Dict[int, list] = {}
    for entry in workflow.get("links") or []:
        if isinstance(entry, list) and len(entry) >= 4:
            link_id, origin_id, origin_slot = entry[0], entry[1], entry[2]
            links_map[int(link_id)] = [str(origin_id), int(origin_slot)]

    api: Dict[str, dict] = {}
    for node in workflow.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        if node.get("mode") in (2, 4):  # muted / bypassed
            continue
        node_id = str(node.get("id"))
        class_type = str(node.get("type") or "")
        if not class_type:
            continue

        inputs: Dict[str, object] = {}
        for inp in node.get("inputs") or []:
            if not isinstance(inp, dict):
                continue
            name = inp.get("name")
            link_id = inp.get("link")
            if name and link_id is not None and int(link_id) in links_map:
                inputs[str(name)] = links_map[int(link_id)]

        widgets = list(node.get("widgets_values") or [])
        if class_type == "KSampler":
            if len(widgets) == 7 and isinstance(widgets[1], str) and widgets[1].lower() in _CONTROL_VALUES:
                widgets = [widgets[0], *widgets[2:]]
            for key, val in zip(("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"), widgets):
                inputs.setdefault(key, val)
        else:
            keys = _WIDGET_KEYS.get(class_type, ())
            for key, val in zip(keys, widgets):
                inputs.setdefault(key, val)

        api[node_id] = {"class_type": class_type, "inputs": inputs}
    return api


def _extract_template_trigger(text: str) -> str:
    match = _TRIGGER_RE.match((text or "").strip())
    return match.group(1) if match else ""


def _positive_encode_id(graph: dict) -> Optional[str]:
    for node in graph.values():
        if node.get("class_type") == "KSampler":
            pos = (node.get("inputs") or {}).get("positive")
            if isinstance(pos, list) and pos and str(pos[0]) in graph:
                target_id = str(pos[0])
                if graph[target_id].get("class_type") == "CLIPTextEncode":
                    return target_id
    for node_id, node in graph.items():
        if node.get("class_type") == "CLIPTextEncode":
            return node_id
    return None


def _rewrite_link(graph: dict, old_id: str, old_slot: int, new_ref: list) -> None:
    for node in graph.values():
        inputs = node.get("inputs") or {}
        for key, val in list(inputs.items()):
            if isinstance(val, list) and len(val) == 2 and str(val[0]) == old_id and int(val[1]) == old_slot:
                inputs[key] = list(new_ref)


def build_comfy_prompt_text(
    scene_description: str,
    *,
    is_selfie: bool,
    expression: Optional[str] = None,
    place: Optional[str] = None,
    face_in_photo: bool = True,
    light: Optional[str] = None,
    trigger: str = "",
) -> str:
    """Build a candid camera-roll phone-snapshot prompt suited for local text-to-image + LoRA."""
    scene_head, marker, looks = scene_description.strip().rstrip(".").partition(LOOKS)
    clean = strip_ai_buzzwords(scene_head)
    parts: List[str] = []
    use_identity = is_selfie and face_in_photo
    if use_identity and trigger and not clean.lower().startswith(trigger.lower()):
        parts.append(trigger)
    if is_selfie:
        if not face_in_photo:
            lead = (
                f"tightly cropped headless close-up phone photo of {_without_phone(_not_a_selfie(clean))}, "
                "zoomed in on only that body part, cropped below the neck, no face, no head in frame"
            )
        else:
            taken_mode = how_taken(clean)
            if taken_mode == "mirror":
                lead = f"mirror selfie holding a phone in front of an ordinary mirror, {clean}"
            elif taken_mode == "set down":
                lead = f"self-timer phone photo with the phone resting nearby at natural room height, {clean}"
            else:
                lead = (
                    "front-camera phone selfie at arm's length, "
                    f"{_without_phone(clean)}"
                )
        parts.append(lead)
        if use_identity and expression and expression.strip():
            parts.append(expression.strip().rstrip("."))
    else:
        parts.append(f"casual phone photo of {clean}, no people")
    if place and place.strip():
        parts.append(f"in {place.strip().rstrip('.')}")
    lit_clean = strip_ai_buzzwords(light or "")
    if lit_clean:
        parts.append(f"lit by {lit_clean}")
    parts.append(_COMFY_PHONE_OPTICS)
    if is_selfie:
        parts.append(_COMFY_SELFIE_SKIN)
    return ", ".join(p for p in parts if p) + marker + looks


def prepare_comfy_prompt(
    api_graph: dict,
    prompt_text: str,
    *,
    aspect: str = "3:4",
    is_selfie: bool = True,
    face_in_photo: bool = True,
    lora_override: str = "",
    lora_strength_override: str = "",
    trigger_override: str = "",
    seed: Optional[int] = None,
) -> Tuple[dict, str]:
    """Return a ready-to-enqueue API graph and the final prompt string used."""
    graph = copy.deepcopy(api_graph)
    pos_id = _positive_encode_id(graph)
    use_identity = is_selfie and face_in_photo

    detected_trigger = ""
    if pos_id is not None:
        detected_trigger = _extract_template_trigger(str((graph[pos_id].get("inputs") or {}).get("text") or ""))
    trigger = (trigger_override or detected_trigger).strip()

    final_prompt = (prompt_text or "").strip()
    if is_selfie and not face_in_photo:
        final_prompt = _not_a_selfie(final_prompt)
    if use_identity and trigger and not final_prompt.lower().startswith(f"{trigger.lower()},") and final_prompt.lower() != trigger.lower():
        final_prompt = f"{trigger}, {final_prompt}" if final_prompt else trigger
    if pos_id is not None:
        graph[pos_id].setdefault("inputs", {})["text"] = final_prompt

    for node_id in list(graph.keys()):
        node = graph.get(node_id)
        if not isinstance(node, dict):
            continue
        ctype = node.get("class_type")
        inputs = node.setdefault("inputs", {})
        if ctype in _LORA_TYPES:
            if use_identity:
                if lora_override:
                    inputs["lora_name"] = lora_override
                if lora_strength_override:
                    try:
                        inputs["strength_model"] = float(lora_strength_override)
                    except ValueError:
                        pass
            else:
                model_src = inputs.get("model")
                if isinstance(model_src, list) and len(model_src) == 2:
                    _rewrite_link(graph, node_id, 0, model_src)
                if ctype == "LoraLoader":
                    clip_src = inputs.get("clip")
                    if isinstance(clip_src, list) and len(clip_src) == 2:
                        _rewrite_link(graph, node_id, 1, clip_src)
                del graph[node_id]

    width, height = ASPECT_DIMS.get(aspect, ASPECT_DIMS["3:4"])
    chosen_seed = int(seed) if seed is not None else random.randint(1, 2**53 - 1)
    for node in graph.values():
        ctype = node.get("class_type")
        inputs = node.setdefault("inputs", {})
        if ctype in _LATENT_TYPES:
            inputs["width"] = width
            inputs["height"] = height
        elif ctype == "KSampler":
            inputs["seed"] = chosen_seed
        elif ctype == "SaveImage":
            inputs["filename_prefix"] = "unscriptle"

    return graph, final_prompt


def load_workflow(comfyui_url: str, workflow_ref: str) -> Tuple[Optional[dict], str]:
    """Load a workflow JSON from a local file path or from ComfyUI's userdata workflow library."""
    ref = (workflow_ref or "").strip()
    if not ref:
        return None, ""

    candidate = pathlib.Path(ref)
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
        print(f"[ComfyUI] Could not fetch workflow '{filename}': {type(exc).__name__}")
        return None, ""


def generate_via_comfyui(
    scene_description: str,
    *,
    aspect: str = "3:4",
    is_selfie: bool = True,
    place: Optional[str] = None,
    expression: Optional[str] = None,
    face_in_photo: bool = True,
    light: Optional[str] = None,
) -> Tuple[Optional[bytes], str, str, str]:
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
    prompt_text = build_comfy_prompt_text(
        scene_description,
        is_selfie=is_selfie,
        expression=expression,
        place=place,
        face_in_photo=face_in_photo,
        light=light,
        trigger=config.comfyui_trigger,
    )
    ready_graph, final_prompt = prepare_comfy_prompt(
        api_graph,
        prompt_text,
        aspect=aspect,
        is_selfie=is_selfie,
        face_in_photo=face_in_photo,
        lora_override=config.comfyui_lora,
        lora_strength_override=config.comfyui_lora_strength,
        trigger_override=config.comfyui_trigger,
    )

    payload = {"prompt": ready_graph, "client_id": uuid.uuid4().hex}
    req = urllib.request.Request(
        f"{base_url}/prompt",
        data=json.dumps(payload).encode("utf-8"),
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
    except Exception as exc:
        print(f"[ComfyUI] Submit failed: {type(exc).__name__}")
        return None, "", "", ""

    model_label = f"comfyui:{wf_label or 'workflow'}"
    timeout = max(5.0, float(config.comfyui_timeout or 180.0))
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(1.5)
        try:
            hist_req = urllib.request.Request(
                f"{base_url}/history/{urllib.parse.quote(prompt_id, safe='')}",
                headers={"User-Agent": "PersonaBase/1.0"},
            )
            with urllib.request.urlopen(hist_req, timeout=10) as h_resp:
                hist = json.loads(h_resp.read().decode("utf-8"))
            entry = hist.get(prompt_id)
            if not isinstance(entry, dict):
                continue
            status = entry.get("status") or {}
            if str(status.get("status_str") or "").lower() == "error":
                print(f"[ComfyUI] Execution failed for {prompt_id}.")
                return None, "", "", ""
            outputs = entry.get("outputs") or {}
            for node_out in outputs.values():
                if not isinstance(node_out, dict):
                    continue
                images = node_out.get("images") or []
                if images and isinstance(images[0], dict) and images[0].get("filename"):
                    info = images[0]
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
            print(f"[ComfyUI] Poll notice: {type(exc).__name__}")

    print(f"[ComfyUI] Timed out waiting for {prompt_id}.")
    return None, "", "", ""
