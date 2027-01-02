"""The scenes of her photos, the review of the finished pixels, and their alt texts.

Only a scene planned with ``private_only=True`` may use the private persona or the Telegram conversation.
"""
from __future__ import annotations

import json
import re
from datetime import UTC, datetime

from . import sealed
from .config import config
from .diagnostics import hidden
from .llm_transport import _encode_review_image_data_url, parse_json_object
from .memory_store import memory_store
from .persona import worded
from .private_writing import _directive_history
from .prompts.photo import build_review_system_prompt, build_scene_system_prompt
from .public_writing import _current_age
from .visual_identity import (
    CLOTHES_LOOK_PREFIX,
    LOOKS,
    _without_phone,
    has_face_cue,
    how_taken,
    is_body_closeup_without_face,
    strip_ai_buzzwords,
)


def _home_matches_reference_rooms(home: str) -> bool:
    """Whether the on-disk room reference photos still match her current home.

    Returns False on a blank slate (no home chosen yet) and fails closed on read errors.
    If HOME_PLACE is configured, they apply only while her home matches it.
    If HOME_PLACE is unset, they apply only to her first chosen home until she moves.
    """
    if not home:
        return False
    if config.home_place:
        return home == config.home_place
    try:
        from .life import journal
        home_changes = [c for c in journal().changes() if c.get("what") == "home"]
    except Exception as error:
        hidden("life", error)
        return False
    return len(home_changes) <= 1


_LOOK = re.compile(r"how (.+) looks\Z", re.I)
_EXPLICIT_NO_CLOTHES = frozenset({"none", "nothing", "no clothes"})
_UNUSABLE_CLOTHES = frozenset({"", "null"})
_ROOM_NAMES = (
    "bedroom", "living room", "kitchen", "bathroom", "hallway", "balcony",
    "study", "office", "dining room", "entryway", "closet", "laundry",
)
_BARE_SCENE_RE = re.compile(r"(?i)\b(?:nude|naked|topless|bare\s+from\s+the\s+waist\s+up|fully\s+bare)\b")
_GARMENT_WORD_RE = re.compile(
    r"(?i)\b(?:sweater|cardigan|shirt|turtleneck|hoodie|jacket|coat|shorts|pants|leggings|dress|skirt|bra|bralette|lingerie|knit|top|tee|jeans|trousers)\b"
)
_LOOK_REF_STOP = frozenset({
    "with", "from", "that", "this", "into", "over", "under", "near", "soft",
    "warm", "cool", "dark", "light", "plain", "small", "large", "item", "thing",
    "room", "white", "black", "grey", "gray", "cream", "beige", "brown", "blue",
    "green", "pink", "oversized", "thick", "thin", "long", "short",
})
LOOKS_IN_A_PHOTO = 6
LOOK_LENGTH = 200
PHOTOS_SHE_REMEMBERS = 5  # of each side; how they were taken comes first in each

_FRAMING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mirror", re.compile(r"(?i)\b(?:mirror|reflection)\b")),
    ("self-timer", re.compile(r"(?i)\b(?:self[- ]?timer|propp?ed|tripod|set\s+down)\b")),
    ("close-up", re.compile(r"(?i)\b(?:close[- ]?up|closeup|macro|tight(?:ly)?\s+crop)")),
    ("pov", re.compile(r"(?i)\bno\s+people\b")),
    ("handheld selfie", re.compile(r"(?i)\b(?:selfie|front[- ]camera|arm'?s[- ]?length)\b")),
)
_NEAT_TONE_RE = re.compile(
    r"(?i)\b(?:soft\s+smile|warm\s+smile|gentle\s+smile|bright\s+smile|flattering|"
    r"neat|tidy|well[- ]?lit|clean|composed|posed|graceful|pretty|calm)\b"
)
_RAW_SNAP_RE = re.compile(
    r"(?i)\b(?:blur\w*|grain\w*|shak[ey]\w*|hand[- ]?shake|soft\s+focus|lopsided|"
    r"accidental|half[- ]face|unflattering|silly|goofy|mid[- ]blink|crooked|0\.5x|dim|dark)\b"
)


def _scene_framing_kind(scene_head: str) -> str:
    for label, pattern in _FRAMING_PATTERNS:
        if pattern.search(scene_head):
            return label
    return ""


def photo_habits(scenes, *, min_photos: int = 3) -> list[str]:
    """Plain observations about repeated framing or neat/flattering tone in recent photos (no quotas, no bans)."""
    heads = [str(s or "").split(LOOKS)[0].strip() for s in scenes]
    recent = [h for h in heads if h]
    if len(recent) < min_photos:
        return []
    found: list[str] = []
    framings = [_scene_framing_kind(h) for h in recent]
    if all(framings) and len(set(framings)) == 1:
        found.append(f"all recent photos used {framings[0]} framing")
    if all(_NEAT_TONE_RE.search(h) for h in recent) and not any(_RAW_SNAP_RE.search(h) for h in recent):
        found.append("all recent photos kept a neat or flattering tone")
    return found

def _inferred_no_face(description: str, taken: str, request_text: str = "") -> bool:
    """Fallback when the scene planner omits or mis-sets face_in_photo on a body-part close-up."""
    scene_text = f"{taken} {description}"
    if is_body_closeup_without_face(scene_text):
        return True
    return bool(request_text and is_body_closeup_without_face(request_text) and not has_face_cue(scene_text))


def _saved_looks(private_only: bool) -> dict:
    """{her thing: how it looks}, the latest look of each. The private side counts only for private photos."""
    try:
        from .life import journal
        rows = [*(journal().private_details().values() if private_only else ()), *journal().public_details().values()]
    except Exception as error:
        hidden("life", error)
        return {}
    found = {}
    for row in sorted(rows, key=lambda r: str(r.get("since") or "")):
        named = _LOOK.match(str(row.get("label") or ""))
        if named:
            found[named.group(1).replace("_", " ")] = str(row["value"])
    return found


def _short(text: str, most: int, at: str = " ") -> str:
    """The beginning of ``text``, never cut inside a word."""
    text = text.strip()
    if len(text) > most:
        cut = text[:most + 1]
        text = cut.rsplit(at, 1)[0] if at in cut else cut.rsplit(" ", 1)[0] if " " in cut else text[:most]
    return text.rstrip(" .,;")


_ROOM_FURNITURE_CUES: dict[str, tuple[str, ...]] = {
    "bedroom": ("bed", "mattress", "pillow", "headboard", "duvet", "wardrobe", "nightstand"),
    "living room": ("sofa", "couch", "coffee table", "tv stand", "armchair"),
    "kitchen": ("stove", "sink", "counter", "fridge", "oven", "microwave"),
    "bathroom": ("vanity", "shower", "bathtub", "toilet", "sink mirror"),
}


def _rooms_in(text: str) -> set[str]:
    low = (text or "").lower()
    return {r for r in _ROOM_NAMES if re.search(rf"\b{re.escape(r)}\b", low)}


def _look_is_referenced(name: str, scene_and_wearing: str) -> bool:
    low_name = _thing(name)
    low_ctx = (scene_and_wearing or "").lower()
    if not low_name or not low_ctx:
        return False
    if low_name in _ROOM_NAMES:
        if re.search(rf"\b{re.escape(low_name)}\b", low_ctx):
            return True
        cues = _ROOM_FURNITURE_CUES.get(low_name, ())
        return any(re.search(rf"\b{re.escape(c)}\b", low_ctx) for c in cues)
    if len(low_name) <= 5:
        return bool(re.search(rf"\b{re.escape(low_name)}\b", low_ctx))
    tokens = [w for w in low_name.split() if len(w) >= 4 and w not in _LOOK_REF_STOP]
    if not tokens:
        tokens = [w for w in low_name.split() if len(w) >= 3 and w not in _LOOK_REF_STOP]
    if not tokens:
        return False
    return any(re.search(rf"\b{re.escape(tok)}s?\b", low_ctx) for tok in tokens)


def _looks_text(looks, saved: dict, wearing=None, *, scene_text: str = "") -> str:
    """How the things she named for this photo look, in words for whoever draws it."""
    known = {_thing(name): look for name, look in saved.items()}
    lines = [f"{CLOTHES_LOOK_PREFIX}{wearing}"] if wearing else []
    scene_rooms = _rooms_in(scene_text) if scene_text else set()
    bare_scene = bool(_BARE_SCENE_RE.search(scene_text or ""))
    wearing_low = (wearing or "").lower()
    ctx = f"{scene_text or ''} {wearing or ''}".strip()
    for name, look in looks.items() if isinstance(looks, dict) else ():
        if not isinstance(name, str) or not name.strip():
            continue
        clean_name = name.strip()[:40].replace("_", " ")
        explicit = isinstance(look, str) and bool(look.strip())
        resolved = look.strip() if explicit else known.get(_thing(name))
        if not resolved:
            continue
        if not explicit:
            key_rooms = _rooms_in(clean_name)
            if scene_rooms and key_rooms and not (key_rooms & scene_rooms):
                continue
            is_garment = bool(_GARMENT_WORD_RE.search(clean_name) or _GARMENT_WORD_RE.search(resolved))
            if is_garment:
                if wearing is None or bare_scene:
                    if not wearing_low or not _look_is_referenced(clean_name, wearing_low):
                        continue
                elif not _look_is_referenced(clean_name, wearing_low):
                    continue
            elif scene_text and not _look_is_referenced(clean_name, ctx):
                continue
        lines.append(f"{clean_name}: {_short(resolved, LOOK_LENGTH, ',')}")
    return LOOKS + "; ".join(lines[:LOOKS_IN_A_PHOTO + bool(wearing)]) if lines else ""


def _thing(name) -> str:
    return re.sub(r"[\W_]+", " ", str(name)).strip().lower()


def _remember_looks(looks, date: str, private: bool) -> None:
    """Keep the look she gave something of hers, so it is drawn the same in her next photos (private side stays private)."""
    if not isinstance(looks, dict):
        return
    from .life import journal
    new = [(name, look) for name, look in looks.items() if isinstance(name, str) and name.strip() and isinstance(look, str) and look.strip()]
    for name, look in new[:LOOKS_IN_A_PHOTO]:
        try:
            journal().change_life(date, f"how {_short(name, 40)} looks", _short(look, LOOK_LENGTH, ","), private=private)
        except Exception as exc:
            print(worded(f"[Photo] The look of her thing was not remembered: ⟦{type(exc).__name__}⟧"))


class PhotoWriting:
    """Scenes, pixel reviews and alt texts of her photos."""

    def _scene_life_context(self, context, *, private_only: bool, fanvue_shoot: bool):
        from .image_engine import available_locations
        home = memory_store.home_place()
        # The reference photos show her first home; they stop applying once she has moved.
        locations = available_locations() if _home_matches_reference_rooms(home) else []
        try:
            from .life import journal
            today = journal().snapshot(context.date_display, phase=getattr(context, "circadian_phase", "")).get("today")
        except Exception as error:
            hidden("life", error)
            today = None
        try:
            from .life import journal
            her_life = journal().format_details(include_private=private_only)
        except Exception as error:
            hidden("life", error)
            her_life = []
        saved_looks = {} if fanvue_shoot else _saved_looks(private_only)
        from .mind_state import have_on, mind_store
        life = mind_store().load()
        worn = None if fanvue_shoot else have_on(life, private=private_only)
        return home, locations, today, her_life, saved_looks, life["right_now"], worn

    def _recent_scene_payload(self, context, *, image_kind: str, private_only: bool) -> dict:
        extra: dict = {}
        recent = []
        today_selfies = []
        try:
            from .image_engine import _load_visual_history
            from .runtime import MODE
            if MODE.get() == "live":
                shown = [e for e in _load_visual_history() if isinstance(e, dict) and e.get("scene")]
                recent = [e["scene"] for e in shown]
                today_selfies = [e for e in shown if e.get("shot") and e.get("date") == getattr(context, "date_display", "")]
                if today_selfies and not private_only and image_kind != "pov":
                    extra["earlier_today_public_selfie"] = today_selfies[-1]["scene"]
        except Exception as exc:
            print(f"[Photo] Earlier photos unavailable: {type(exc).__name__}")
        if private_only:
            from .context_engine import home_timezone, parse_utc
            from .operator_channel import OperatorChannel
            op_channel = OperatorChannel()
            op_history = op_channel.history()
            extra["recent_private_conversation"] = _directive_history(op_history)
            sent = [r["result"]["photo_shows"] for r in op_history if isinstance(r.get("result"), dict) and r["result"].get("photo_shows")]
            if image_kind != "pov":
                today_key = str(getattr(context, "date_display", "") or "")[:10]
                tz = home_timezone()
                loaded = op_channel.load()
                raw_turns = (loaded.get("turns") or {}).values() if isinstance(loaded, dict) else ()
                priv_today = []
                for r in raw_turns:
                    if not isinstance(r, dict) or not r.get("ack_sent") or r.get("forgotten"):
                        continue
                    res = r.get("result")
                    if not (isinstance(res, dict) and res.get("photo_shows")):
                        continue
                    at = parse_utc(r.get("created_at"))
                    if at is not None and today_key and at.astimezone(tz).date().isoformat() == today_key:
                        priv_today.append(str(res["photo_shows"]))
                if not priv_today and not raw_turns:
                    for r in op_history:
                        if not isinstance(r, dict) or r.get("forgotten"):
                            continue
                        if "ack_sent" in r and not r.get("ack_sent"):
                            continue
                        res = r.get("result")
                        if not (isinstance(res, dict) and res.get("photo_shows")):
                            continue
                        at = parse_utc(r.get("created_at"))
                        if at is not None and today_key and at.astimezone(tz).date().isoformat() == today_key:
                            priv_today.append(str(res["photo_shows"]))
                if priv_today:
                    extra["earlier_today_selfie"] = priv_today[-1][:240]
                elif today_selfies:
                    extra["earlier_today_selfie"] = str(today_selfies[-1]["scene"])[:240]
            recent = recent[-PHOTOS_SHE_REMEMBERS:] + sent[-PHOTOS_SHE_REMEMBERS:]
        if recent:
            window = [str(scene)[:240] for scene in recent[-2 * PHOTOS_SHE_REMEMBERS:]]
            extra["your_recent_photos"] = window
            habits = photo_habits(recent[-2 * PHOTOS_SHE_REMEMBERS:])
            if habits:
                extra["recent_photo_habits"] = habits
        return extra

    def _build_scene_system_prompt(self, *, image_kind: str, private_only: bool, allow_adult: bool, age: int) -> str:
        return build_scene_system_prompt(
            image_kind=image_kind,
            private_only=private_only,
            allow_adult=allow_adult,
            age=age,
        )

    def _parse_scene_response(
        self,
        raw: str,
        *,
        post_text: str,
        hint,
        image_kind: str,
        locations: list,
        worn,
        saved_looks: dict,
        private_only: bool,
        fanvue_shoot: bool,
        date_display: str,
    ) -> str:
        from .image_engine import normalize_aspect, normalize_location
        operator_kind = image_kind in {"selfie", "pov"}
        try:
            scene = parse_json_object(raw)
            if not scene:
                self.last_scene_error = "empty_json"
                print("[Photo] Scene unavailable (empty_json).")
                return ""
            if not (isinstance(scene.get("description"), str) and isinstance(scene.get("is_selfie"), bool)):
                self.last_scene_error = "missing_fields"
                print("[Photo] Scene unavailable (missing_fields).")
                return ""
            inferred_no_face = _inferred_no_face(
                str(scene.get("description") or ""),
                str(scene.get("taken") or ""),
                f"{post_text or ''} {hint or ''}",
            )
            if operator_kind and scene["is_selfie"] != (image_kind == "selfie"):
                # Headless body-part close-ups still belong to image_kind="selfie"; coerce instead of aborting.
                if (
                    image_kind == "selfie"
                    and (scene.get("face_in_photo") is False or inferred_no_face)
                    and "no people" not in scene["description"].lower()
                ):
                    scene["is_selfie"] = True
                    scene["face_in_photo"] = False
                else:
                    self.last_scene_error = "is_selfie_mismatch"
                    print("[Photo] Scene unavailable (is_selfie_mismatch).")
                    return ""
            scene["location"] = normalize_location(scene.get("location")) if locations else None
            place = scene.get("place")
            scene["place"] = place.strip()[:120] if isinstance(place, str) and place.strip() else None
            if not scene["is_selfie"]:
                scene["face_in_photo"] = True
            elif scene.get("face_in_photo") is False or inferred_no_face:
                scene["face_in_photo"] = False
            else:
                scene["face_in_photo"] = True
            expression = scene.get("expression")
            scene["expression"] = (
                expression.strip()[:120]
                if scene["is_selfie"] and scene["face_in_photo"] and isinstance(expression, str) and expression.strip()
                else None
            )
            raw_wearing = scene.get("wearing")
            if isinstance(raw_wearing, str) and raw_wearing.strip().lower() in _EXPLICIT_NO_CLOTHES:
                wearing = None
            elif isinstance(raw_wearing, str) and raw_wearing.strip().lower() not in _UNUSABLE_CLOTHES:
                wearing = raw_wearing.strip()
            else:
                wearing = worn and worn["what"]
            scene["wearing"] = _short(wearing, 240, ",") if scene["is_selfie"] and wearing else None
            raw_in_frame = scene.pop("wearing_in_frame", None)
            explicit_none_in_frame = isinstance(raw_in_frame, str) and raw_in_frame.strip().lower() in _EXPLICIT_NO_CLOTHES
            in_frame = (
                _short(raw_in_frame, 240, ",")
                if isinstance(raw_in_frame, str) and raw_in_frame.strip().lower() not in (_UNUSABLE_CLOTHES | _EXPLICIT_NO_CLOTHES)
                else None
            )
            looks = scene.pop("looks", None)
            if fanvue_shoot:
                looks = {k: v for k, v in looks.items() if isinstance(v, str) and v.strip()} if isinstance(looks, dict) else {}
            else:
                _remember_looks(looks, date_display, private_only)
            raw_light = scene.get("light")
            cleaned_light = strip_ai_buzzwords(raw_light) if isinstance(raw_light, str) else ""
            scene["light"] = _short(cleaned_light, 120, ",") if cleaned_light else None
            scene["aspect"] = normalize_aspect(scene.get("aspect"))
            self.last_scene = scene
            description = _short(scene["description"], 600, ",") if fanvue_shoot else _short(scene["description"], 400)
            taken = scene.get("taken")
            if isinstance(taken, str) and taken.strip():
                description = f"{_short(taken, 240)}, {description}"
            if not scene["is_selfie"] or explicit_none_in_frame:
                drawn_wearing = None
            elif scene["face_in_photo"]:
                drawn_wearing = in_frame or scene["wearing"]
            else:
                drawn_wearing = in_frame
            drawn = _looks_text(looks, saved_looks, drawn_wearing, scene_text=description)
            return description.rstrip(". ") + drawn if drawn else description
        except (ValueError, AttributeError):
            self.last_scene_error = "parse_error"
            print("[Photo] Scene unavailable (parse_error).")
        return ""

    def determine_image_scene(self, post_text, context, hint=None, image_kind="unspecified", private_only: bool = False, allow_adult: bool = False):
        self.last_scene = {}
        self.last_scene_error = ""
        if not post_text:
            return ""
        from .context_engine import prompt_context_without_mood
        from .continuity import ContinuityStore
        fanvue_shoot = bool(allow_adult and not private_only)
        home, locations, today, her_life, saved_looks, now, worn = self._scene_life_context(
            context, private_only=private_only, fanvue_shoot=fanvue_shoot,
        )
        payload = {
            "caption": post_text,
            "hint": hint,
            "environment": prompt_context_without_mood(context),
            "today_in_her_life": today,
            "continuity": ContinuityStore().context(post_text, subject="self"),
            "available_locations": locations,
            "home_place": home,
            "her_life": her_life,
            "saved_looks": saved_looks,
        }
        if now.get("location") and (private_only or not now.get("private")):
            payload["where_she_is_now"] = {"location": now["location"], "activity": now.get("activity", "")}
        if worn:
            from .mind import _hours_ago
            payload["wearing"] = {"what": worn["what"], "since_hours": _hours_ago(worn["since"], datetime.now(UTC))}
        if image_kind in {"selfie", "pov"}:
            payload["requested_image_kind"] = image_kind
        if image_kind != "pov":
            from .state_manager import state_manager
            payload["how_she_feels"] = state_manager.feelings_text("private" if private_only else "public") or None
        payload.update(self._recent_scene_payload(context, image_kind=image_kind, private_only=private_only))

        system_prompt = self._build_scene_system_prompt(
            image_kind=image_kind,
            private_only=private_only,
            allow_adult=allow_adult,
            age=_current_age(),
        )
        call = self._call_operator_llm if private_only else self._call_llm
        raw, _ = call(
            system_prompt,
            json.dumps(payload, ensure_ascii=False),
            max_tokens=700,
            reasoning_effort="none",
            **({"model_override": config.post_text_model} if fanvue_shoot and config.post_text_model else {}),
        )
        return self._parse_scene_response(
            raw,
            post_text=post_text,
            hint=hint,
            image_kind=image_kind,
            locations=locations,
            worn=worn,
            saved_looks=saved_looks,
            private_only=private_only,
            fanvue_shoot=fanvue_shoot,
            date_display=getattr(context, "date_display", ""),
        )

    def review_image(self, image_bytes, caption, scene, *, allow_adult: bool = False):
        """Inspect delivered pixels; unavailable review blocks publication."""
        from .model_catalog import catalog
        self.last_review_reason = ""
        known = catalog.get(config.vision_model)
        if known and known.get("sees") is False:
            self.last_review_reason = "vision_model_unavailable"
            return False, ""
        scene_made = getattr(self, "last_scene", {})
        review_scene = (scene or "").partition(LOOKS)[0].strip()
        if scene_made.get("is_selfie") and how_taken(review_scene) == "in hand":
            review_scene = _without_phone(review_scene)
        images = [{"type":"text","text":json.dumps({"caption":caption,"intended_scene":review_scene})},
                  {"type":"image_url","image_url":{"url":_encode_review_image_data_url(image_bytes)}}]
        if scene_made.get("is_selfie") and scene_made.get("face_in_photo") is not False:
            from .image_engine import BODY_PATH, FRONT_PATH
            for path in (FRONT_PATH, BODY_PATH):
                if not path.exists():
                    self.last_review_reason = "missing_reference"
                    return False, ""
                try:
                    ref_bytes = sealed.read(path)
                except (sealed.SealError, OSError):
                    self.last_review_reason = "unreadable_reference"
                    return False, ""
                images.append({"type":"image_url","image_url":{"url":_encode_review_image_data_url(ref_bytes)}})
        headless_closeup = bool(scene_made.get("is_selfie") and scene_made.get("face_in_photo") is False)
        raw, _ = self._call_llm(
            build_review_system_prompt(allow_adult=allow_adult, headless_closeup=headless_closeup),
            images, max_tokens=350, model_override=config.vision_model, temperature=0.2, reasoning_effort="none")
        try:
            result = parse_json_object(raw)
            alt = result.get("alt_text", "")
            reason = str(result.get("reason") or "").strip()[:240]
            approved = result.get("approved") is True and isinstance(alt, str) and bool(alt.strip())
            if not approved:
                self.last_review_reason = reason or ("empty_alt_text" if result.get("approved") is True else "rejected")
            return approved, alt[:1000]
        except (ValueError, TypeError, AttributeError):
            self.last_review_reason = "parse_error"
            return False, ""
