"""The words a picture is made from: a plain phone snapshot, with the face and body left to the reference portraits."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .persona import NAME, worded


@dataclass(frozen=True)
class ShotVariant:
    """One expression and head angle for a selfie, with the master reference that shows it."""
    key: str
    expression: str
    angle: str
    reference: str  # path under the persona's pictures/operator folder
    cues: tuple = ()  # scene words that call for this variant


SHOT_VARIANTS = (
    ShotVariant("soft_smile", "a soft closed-mouth smile", "face turned slightly toward the lens", "smile.png", ("smil",)),
    ShotVariant("bright_smile", "a bright open smile", "head straight on, phone a little above eye level", "open_smile.png", ("grin", "happy", "excited")),
    ShotVariant("tilted_smile", worded("a warm smile with her head tilted"), "head tilted to one side", "tilted_smile.png", ("laugh", "playful", "tease")),
    ShotVariant("half_smile", "a quiet half smile", "three-quarter view, slight turn", "half_smile.png", ("half smile", "smirk")),
    ShotVariant("glance_away", "a calm unposed look, eyes away from the lens", "three-quarter view, looking off to the side", "away.png", ("away", "window", "thought", "pensive", "tired")),
    ShotVariant("three_quarter_left", "a relaxed natural expression, lips slightly parted", worded("three-quarter view, face turned to her left"), "left.png", ("side", "angle")),
    ShotVariant("three_quarter_right", "a relaxed natural expression", worded("three-quarter view, face turned to her right"), "right.png", ("right", "profile")),
)


_SMILING = ("smil", "grin", "laugh", "beam")
_NEUTRAL_KEYS = ("glance_away", "three_quarter_left", "three_quarter_right")


def shot_for_expression(expression: str, avoid=(), rng=None) -> ShotVariant:
    """A variant whose reference suits her actual expression, carrying that expression in its text.

    The smiling references are only used when she is actually smiling; otherwise an unsmiling one is used.
    """
    import random
    import re
    from dataclasses import replace
    # "no smile", "not smiling", "without a smile" describe an unsmiling face.
    text = re.sub(r"\b(no|not|without|never|un)\s*(a\s+)?(smil\w*|grin\w*|laugh\w*)", "", (expression or "").lower())
    smiling = any(w in text for w in _SMILING)
    pool = [v for v in SHOT_VARIANTS if any(c in text for c in v.cues)]
    if not smiling:
        pool = [v for v in pool if not any(w in v.expression for w in _SMILING)]
    pool = pool or [v for v in SHOT_VARIANTS if (v.key not in _NEUTRAL_KEYS) == smiling]
    avoid = list(avoid or ())
    pool = ([v for v in pool if v.key not in avoid]
            or [v for v in pool if not avoid or v.key != avoid[-1]]
            or pool)
    chosen = (rng or random).choice(pool)
    # Her own words, or nothing: the reference's preset expression and angle are never imposed.
    return replace(chosen, expression=(expression or "").strip(), angle="")


def place_setting(place: str | None = None) -> str:
    """Keep place anchoring concise so the image model infers natural local details."""
    from .memory_store import memory_store
    where = (place or "").strip() or memory_store.home_place()
    if not where:
        return "Natural local details, no readable text, no brand logos or watermarks."
    return f"Setting: {where}. Natural local details, no readable text, no brand logos, place-name signs or watermarks."


_AI_BUZZWORDS = re.compile(
    r"(?i)\b(?:"
    r"photorealistic|hyperrealistic|ultra-?realistic|photo-?realistic|"
    r"cinematic|8k|4k|uhd|hdr|raw\s+photo|creamy\s+bokeh|bokeh|dslr|"
    r"editorial|studio\s+lighting|studio\s+light|studio\s+portrait|"
    r"golden\s+hour|magic\s+hour|masterpiece|ultra-?detailed|hyper-?detailed|"
    r"intricate\s+details|shallow\s+depth\s+of\s+field|portrait\s+mode|"
    r"blurred\s+background|dramatic\s+lighting|rim\s+lighting|volumetric\s+lighting|"
    r"colou?r\s+graded|film\s+look|magazine\s+cover|fashion\s+shoot|"
    r"airbrushed|flawless\s+skin|porcelain\s+skin|smooth\s+skin|beauty\s+filter|"
    r"glamour|perfect\s+lighting|professional\s+photo(?:graphy)?|award-?winning|"
    r"35mm|50mm|85mm"
    r")\b"
)


def strip_ai_buzzwords(text: str) -> str:
    """Remove AI photo buzzwords that trigger waxy skin or synthetic studio rendering."""
    cleaned = _AI_BUZZWORDS.sub("", text or "")
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"^[\s,]+|[\s,]+$", "", cleaned)
    return cleaned.strip().rstrip(".")


_LOOKS_STOP_WORDS = frozenset({
    "with", "from", "that", "this", "into", "over", "under", "near", "against",
    "beside", "around", "plain", "small", "large", "soft", "warm", "cool",
    "light", "dark", "side", "edge", "frame",
})


def _content_words(text: str, *, min_len: int = 4) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(w) >= min_len and w not in _LOOKS_STOP_WORDS
    }


def format_looks_natural(looks_tail: str, scene_head: str = "") -> str:
    """Turn internal ``LOOKS`` metadata into short natural caption tokens without AI buzzwords."""
    if not looks_tail or not looks_tail.strip():
        return ""
    seen_words = _content_words(scene_head, min_len=4)
    clauses: list[str] = []
    for raw in looks_tail.split(";"):
        item = raw.strip().rstrip(".")
        if not item:
            continue
        if ":" in item:
            label, val = item.split(":", 1)
            label_clean = label.strip().lower()
            val_clean = strip_ai_buzzwords(val.strip())
            if not val_clean:
                continue
            val_words = _content_words(val_clean, min_len=4)
            if val_words and (len(val_words & seen_words) / len(val_words)) >= 0.5:
                continue
            if label_clean.startswith("clothes"):
                clauses.append(f"wearing {val_clean}")
                seen_words.update(val_words)
            else:
                name_clean = strip_ai_buzzwords(label.strip())
                label_words = _content_words(name_clean, min_len=3)
                val_low = val_clean.lower()
                if name_clean and not (label_words and all(w in val_low for w in label_words)):
                    clauses.append(f"{name_clean}, {val_clean}")
                else:
                    clauses.append(val_clean)
                seen_words.update(val_words)
                seen_words.update(label_words)
        else:
            cleaned = strip_ai_buzzwords(item)
            if cleaned:
                val_words = _content_words(cleaned, min_len=4)
                if val_words and (len(val_words & seen_words) / len(val_words)) >= 0.5:
                    continue
                clauses.append(cleaned)
                seen_words.update(val_words)
    return ", ".join(clauses)


@dataclass(frozen=True)
class ImagePromptRequest:
    """Parameters for building an image generation prompt."""
    scene_description: str
    mood: str | None = None
    is_selfie: bool = True
    location_ref: bool = False
    place: str | None = None
    shot: ShotVariant | None = None
    hair: str | None = None
    face_in_photo: bool = True
    light: str | None = None
    include_body_ref: bool | None = None


def build_image_prompt(
    scene_description: str | ImagePromptRequest = "",
    mood: str | None = None,
    is_selfie: bool = True,
    location_ref: bool = False,
    place: str | None = None,
    shot: ShotVariant | None = None,
    hair: str | None = None,
    face_in_photo: bool = True,
    light: str | None = None,
    include_body_ref: bool | None = None,
) -> str:
    """
    Synthesizes a short, natural phone-snapshot prompt for the Kie.ai image models.
    Accepts either an ``ImagePromptRequest`` or backwards-compatible keyword arguments.
    When is_selfie=True: identity comes from the face/body reference images, while ``shot``
    passes through her chosen expression without imposing preset hairstyles or angles.
    When is_selfie=False: Direct first-person phone snapshot with no people.
    """
    req = (
        scene_description
        if isinstance(scene_description, ImagePromptRequest)
        else ImagePromptRequest(
            scene_description=scene_description,
            mood=mood,
            is_selfie=is_selfie,
            location_ref=location_ref,
            place=place,
            shot=shot,
            hair=hair,
            face_in_photo=face_in_photo,
            light=light,
            include_body_ref=include_body_ref,
        )
    )
    scene_head, _, looks_tail = (req.scene_description or "").partition(LOOKS)
    clean_head = strip_ai_buzzwords(scene_head)
    taken_mode = how_taken(clean_head) if req.is_selfie and req.face_in_photo else "in hand"
    shown_head = _without_phone(clean_head) if (req.is_selfie and req.face_in_photo and taken_mode == "in hand") else clean_head
    looks_natural = format_looks_natural(looks_tail, clean_head)
    clean_scene = f"{shown_head}, {looks_natural}" if (shown_head and looks_natural) else (shown_head or looks_natural)
    mood_str = f", {req.mood}" if req.mood else ""
    if req.is_selfie and not req.face_in_photo:
        return _close_up_prompt(clean_scene, mood_str, req.location_ref, light=req.light) + " " + place_setting(req.place)
    return _snapshot_prompt(
        clean_scene,
        mood_str,
        req.is_selfie,
        req.location_ref,
        req.shot,
        req.hair,
        light=req.light,
        taken_mode=taken_mode,
        include_body_ref=req.include_body_ref,
    ).rstrip() + " " + place_setting(req.place)


def _selfie_look(shot: ShotVariant | None, hair: str | None, location_ref: bool, *, body: bool = True) -> str:
    look = ""
    if shot and shot.expression:
        look += f"Expression: {shot.expression}. "
    if shot and shot.angle:
        look += f"Angle: {shot.angle}. "
    if hair:
        look += f"Hair: {hair}. "
    keep = (
        "Match her exact face, body proportions and hair colour from the portraits only, not their clothes, light, pose or backdrop; new candid smartphone photo. "
        if body else
        "Match her exact face and hair colour from the portraits only, not their clothes, light, pose or backdrop; new candid smartphone photo. "
    )
    return look + (
        worded(keep)
        + ("Keep the room from the last reference image. " if location_ref else "")
    )


# Lean positive realism invariants — write less so the image model follows the scene naturally.
_PHONE_PICTURE = (
    "Candid smartphone photo, imperfect off-center tilt, deep focus with sharp background, "
    "natural ambient light and true-to-life color, subtle phone grain, unedited. "
)

# Positive, caption-style smartphone optics cues matching camera-roll photos.
_COMFY_PHONE_OPTICS = (
    "candid handheld phone snapshot, slightly tilted imperfect off-center framing, sharp background, "
    "natural ambient exposure, subtle smartphone grain"
)
_COMFY_PHONE_OPTICS_BLUR = (
    "candid handheld phone snapshot, slightly tilted imperfect off-center framing, "
    "natural ambient exposure, subtle smartphone grain"
)
_COMFY_SELFIE_SKIN = "natural unretouched skin texture with visible pores, matte skin"

_NEGATED_BLUR_RE = re.compile(
    r"(?i)\b(?:no|not|without|never|avoid|free\s+of)\s+(?:any\s+)?"
    r"(?:motion|hand[- ]?shake|camera[- ]?shake|lens|background)?\s*"
    r"(?:blur\w*|out[- ]of[- ]focus|soft\s+focus|defocus\w*|smear\w*)\b"
)
_INTENTIONAL_BLUR_RE = re.compile(
    r"(?i)\b(?:"
    r"motion\s+blur\w*|hand[- ]?shake\s+blur\w*|camera[- ]?shake\s+blur\w*|"
    r"hand[- ]?shake|camera\s+shake|soft\s+focus|slightly\s+blur\w*|"
    r"intentional(?:ly)?\s+blur\w*|out[- ]of[- ]focus|"
    r"blurry\s+(?:snap|photo|shot|frame|background|motion|selfie|dark[- ]room)|"
    r"shaky\s+(?:snap|photo|shot|hand|frame)|smeared\s+motion"
    r")\b"
)


def wants_intentional_blur(scene_text: str) -> bool:
    """True when the planned scene explicitly asks for motion blur, hand-shake blur, or soft focus."""
    head = (scene_text or "").partition(LOOKS)[0]
    cleaned = _NEGATED_BLUR_RE.sub("", head)
    return bool(_INTENTIONAL_BLUR_RE.search(cleaned))


def comfy_phone_optics(*, allow_blur: bool = False) -> str:
    """Return smartphone optics cues, omitting 'sharp background' when intentional blur is requested."""
    return _COMFY_PHONE_OPTICS_BLUR if allow_blur else _COMFY_PHONE_OPTICS


def _phone_picture(light: str | None = None) -> str:
    lit = strip_ai_buzzwords(light or "")
    if not lit:
        return _PHONE_PICTURE
    return f"Lit by {lit}. " + _PHONE_PICTURE


_PHONE_CAMERA = re.compile(r"(?i)\b(?:smart|cell|i)?phone(?:'s)?\s+(?=camera\b)")
_PHONE_NOUN = r"(?:(?:her|his|their|a|the)\s+)?(?:smart|cell\s?|mobile\s|i)?phone\b(?!\s+(?:case|charger|stand))"
_PHONE_WHERE = (
    r"(?:\s+(?:(?:held|raised)\s+)?(?:up|out|raised|in\s+(?:(?:one|her|his|their|the\s+other|(?:her|his|their)\s+other)\s+)?hand|"
    r"at\s+arm'?s\s+length))"
)
_PHONE_ACTION = (
    r"(?:(?:holding|holds|raising|lifting|using|checking|scrolling(?:\s+(?:through|on))?|looking(?:\s+down)?\s+at|with|on)"
    r"\s+(?:up\s+|out\s+)?)"
)
_PHONE_PHRASE = re.compile(
    rf"(?i)[\s,]*(?:\b(?:and|while)\s+)?(?:\b{_PHONE_ACTION}{_PHONE_NOUN}{_PHONE_WHERE}*|\b{_PHONE_NOUN}{_PHONE_WHERE}+)"
)


_HANDHELD_CLAUSE = re.compile(
    r"(?i)[\s,]*(?:\b(?:arm'?s[\s-]+length\s+)?selfie\s+held(?:\s+(?:out|up))?(?:\s+in\s+one\s+hand|\s+at\s+arm'?s\s+length)+"
    r"|\bheld(?:\s+(?:out|up))?\s+at\s+arm'?s\s+length(?:\s+in\s+(?:one|her|his|their)\s+hand)?"
    r"|\bheld(?:\s+(?:out|up))?\s+in\s+one\s+hand(?:\s+at\s+arm'?s\s+length)?)"
)


_BARE_PHONE = re.compile(
    r"(?i)(?:\b(?:her|his|their|a|the)\s+)?\b(?:smart|cell\s?|mobile\s|i)?phone\b(?!\s+(?:case|charger|stand|cord|cable|booth))"
)


def _without_phone(scene: str) -> str:
    """Drop the phone taking the picture from a scene: an image model draws whatever it reads."""
    scene = _PHONE_PHRASE.sub("", _PHONE_CAMERA.sub("", scene))
    scene = _HANDHELD_CLAUSE.sub("", scene)
    scene = _BARE_PHONE.sub("", scene)
    scene = re.sub(r"\s*,\s*,+", ", ", scene)
    scene = re.sub(r"\s{2,}", " ", scene)
    return scene.strip(" ,")


_SELFIE_SKIN_LINE = "Natural skin with real pores and subtle tone variation. One person only."
_REAL_SKIN = "Natural skin with real pores and subtle tone variation."

# Seen from where, and it comes first: after the description it was ignored, and somebody else's photo of her taking one was drawn.
_SEEN_FROM = {
    "in hand": "Front-camera phone selfie ⟦{name}⟧ took at arm's length, natural close perspective. ",
    "set down": "Self-timer phone photo ⟦{name}⟧ took with her phone resting nearby, natural room perspective. ",
    "mirror": "Mirror selfie ⟦{name}⟧ took holding her phone in front of her in an ordinary mirror. ",
}
_PHONE_SET_DOWN = re.compile(r"(?i)\b(propp?ed|timer|tripod|set down)\b|\bphone (stand|stood|lean|rest|on (the|a|her|his|their)\b)")
_BODY_PROPPED = re.compile(
    r"(?i)\bpropp?ed(?:\s+up)?(?:\s+lightly)?\s+(?:on|against)\s+"
    r"(?:(?:her|his|their|one|an|a|the|crumpled|white|soft|fluffy|bed)\s+)*"
    r"(?:elbow|elbows|arm|arms|hand|hands|pillow|pillows|cushion|cushions|bed|bolster|headboard)\b"
)
_EXPLICIT_HANDHELD = re.compile(
    r"(?i)\b(?:front[- ]camera\s+selfie|handheld\s+(?:selfie|front[- ]camera)|arm'?s[- ]length\s+(?:selfie|front[- ]camera)|arm[- ]length\s+(?:selfie|front[- ]camera))\b"
)


def how_taken(scene: str) -> str:
    """'mirror', 'set down' or 'in hand', from the scene alone: a mirror among the things of her room is no mirror photo."""
    scene = scene.split(LOOKS)[0]
    if re.search(r"(?i)\b(mirror|reflect)", scene):
        return "mirror"
    if _EXPLICIT_HANDHELD.search(scene):
        return "in hand"
    return "set down" if _PHONE_SET_DOWN.search(_BODY_PROPPED.sub("", scene)) else "in hand"


def _snapshot_prompt(clean_scene: str, mood_str: str, is_selfie: bool, location_ref: bool,
                     shot: ShotVariant | None = None, hair: str | None = None,
                     light: str | None = None, taken_mode: str | None = None,
                     include_body_ref: bool | None = None) -> str:
    if is_selfie:
        mode = taken_mode or how_taken(clean_scene)
        shown_scene = _without_phone(clean_scene) if (taken_mode is None and mode == "in hand") else clean_scene
        body = (mode != "in hand") if include_body_ref is None else bool(include_body_ref)
        return (
            worded(_SEEN_FROM[mode].format(name=NAME)) + f"{shown_scene}{mood_str}. "
            + _selfie_look(shot, hair, location_ref, body=body)
            + _phone_picture(light) + _SELFIE_SKIN_LINE
        )
    return (
        f"Phone photo of {clean_scene}{mood_str}. "
        + ("Keep the room from the last reference image. " if location_ref else "")
        + _phone_picture(light) + ("" if "no people" in clean_scene.lower() else "Show no people.")
    )


_LEADING_CLOSEUP = re.compile(
    r"(?i)^(?:tight(?:ly)?\s+(?:cropped\s+)?)?(?:headless\s+)?(?:close[- ]?up|closeup)\s+(?:(?:phone\s+)?(?:photo|shot)\s+)?of\s+"
)


def _strip_closeup_prefix(text: str) -> str:
    return _LEADING_CLOSEUP.sub("", (text or "").strip()).strip()


def _close_up_prompt(clean_scene: str, mood_str: str, location_ref: bool,
                     light: str | None = None) -> str:
    """A photo of part of her without her face: her chosen expression and the word selfie would bring the face in."""
    taken_mode = how_taken(clean_scene)
    cleaned = _not_a_selfie(clean_scene)
    body_desc = _strip_closeup_prefix(cleaned if taken_mode == "mirror" else _without_phone(cleaned))
    if taken_mode == "mirror":
        opening = worded(
            f"Crooked off-center mirror phone photo of ⟦{body_desc}⟧⟦{mood_str}⟧, "
            "asymmetrical angled pose, cropped tightly with no face and no head in frame. "
        )
    else:
        opening = worded(
            f"Tight close-up phone photo of ⟦{body_desc}⟧⟦{mood_str}⟧, "
            "crooked off-center asymmetrical framing, cropped tightly with no face and no head in frame. "
        )
    return (
        opening
        + worded("Keep her exact body proportions and skin tone from the reference picture, not its clothes, light, pose or backdrop; new candid smartphone photo. ")
        + ("Keep the room from the last reference image. " if location_ref else "")
        + _phone_picture(light) + _REAL_SKIN
    )


_NEGATED_FACE = re.compile(
    r"(?i)\b(?:headless|no\s+(?:face|head)|without\s+(?:her\s+|his\s+|their\s+|my\s+|your\s+)?(?:face|head)|"
    r"(?:head\s+and\s+)?(?:face|head)\s+(?:is\s+|are\s+|completely\s+)?(?:out\s+of|outside|not\s+in|cropped\s+out\s+of)\s+(?:the\s+)?frame|"
    r"cropped\s+(?:below\s+the\s+(?:neck|chin)|from\s+the\s+(?:neck|shoulders?|chest|waist)\s+down)|"
    r"neck[- ]?down|from\s+the\s+(?:neck|shoulders?|chest|waist)\s+down)\b"
)
_CLOSEUP_CUE = re.compile(
    r"(?i)\b(?:close[- ]?up|closeup|tight(?:ly)?\s+(?:shot|crop(?:ped)?|frame(?:d)?)|"
    r"cropped\s+(?:tightly|on|to|below)|looking\s+down\s+at|zoomed\s+in\s+on|detail\s+shot|macro)\b"
)
_BODY_PART = re.compile(
    r"(?i)\b(?:belly|stomach|midriff|waist|navel|abs|ribcage|ribs|tattoo|chest|"
    r"breasts?|boobs?|tits?|cleavage|nipples?|underboob|bust|torso|"
    r"butt|buttocks?|ass|glutes?|bum|booty|crotch|pussy|vulva|vagina|pubic|groin|pelvis|"
    r"collarbone|clavicle|shoulders?|neck|hips?|back|hands?|fingers?|palms?|forearms?|arms?|elbows?|"
    r"feet|foot|toes?|heels?|soles?|legs?|thighs?|calves?|calf|knees?|lap|nails|wrists?|ankles?|"
    r"panties|underwear|lingerie|bra|thong|bikini\s+(?:bottom|top))\b"
)
_FACE_CUE = re.compile(
    r"(?i)\b(?:face|eyes|smil\w*|grin\w*|lips|mouth|forehead|cheeks?|chin|looking\s+(?:at|into)\s+(?:the\s+)?(?:lens|camera))\b"
)


def has_face_cue(text: str) -> bool:
    """True when ``text`` mentions a face feature or looking at the camera (ignoring negated phrases)."""
    return bool(_FACE_CUE.search(_NEGATED_FACE.sub("", text or "")))


def is_body_closeup_without_face(text: str) -> bool:
    """Deterministic detector for body-part close-ups that must exclude her face and head."""
    raw = text or ""
    if _NEGATED_FACE.search(raw):
        return True
    cleaned = _NEGATED_FACE.sub("", raw)
    return bool(_CLOSEUP_CUE.search(cleaned) and _BODY_PART.search(cleaned) and not _FACE_CUE.search(cleaned))


def _not_a_selfie(scene: str) -> str:
    cleaned = re.sub(r"(?i)\bselfies?\b", "photo", scene or "")
    cleaned = re.sub(r"(?i),?\s*\blooking\s+(?:at|into)\s+(?:the\s+)?(?:camera|lens)\b", "", cleaned)
    return cleaned.strip()


# Between the scene and how her things in it look. What a photo is (mirror, close-up, phone) is read from the scene alone.
LOOKS = ". What things in the picture look like: "
CLOTHES_LOOK_PREFIX = "clothes, as far as the frame shows them: "
_SCENE_SCAFFOLDING_RE = re.compile(
    rf"(?i)(?:\.\s*)?{re.escape(LOOKS.lstrip('. ').strip())}\s*|{re.escape(CLOTHES_LOOK_PREFIX.strip())}\s*"
)


def split_scene_scaffolding(text: str) -> list[str]:
    """Split scene text at internal code-generated look labels without dropping any real content words."""
    if not isinstance(text, str) or not text.strip():
        return []
    return [part.strip() for part in _SCENE_SCAFFOLDING_RE.split(text) if part and part.strip()]


def scene_text_for_privacy(scene_desc: str, scene: dict | None = None) -> str:
    """Assemble scene fields for privacy screening with internal code scaffolding stripped."""
    meta = scene or {}
    return "\n".join(
        [*split_scene_scaffolding(scene_desc), *(str(x) for x in (meta.get("place"), meta.get("expression"), meta.get("light")) if x)]
    )

