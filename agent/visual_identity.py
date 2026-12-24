"""The words a picture is made from: a plain phone snapshot, with the face and body left to the reference portraits."""

from __future__ import annotations
from .persona import NAME, worded

import re
from dataclasses import dataclass
from typing import Optional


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
    from dataclasses import replace
    import re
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


def place_setting(place: Optional[str] = None) -> str:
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


def build_image_prompt(
    scene_description: str,
    mood: Optional[str] = None,
    is_selfie: bool = True,
    location_ref: bool = False,
    place: Optional[str] = None,
    shot: Optional[ShotVariant] = None,
    hair: Optional[str] = None,
    face_in_photo: bool = True,
    light: Optional[str] = None,
) -> str:
    """
    Synthesizes a short, natural phone-snapshot prompt for the Kie.ai image models.
    When is_selfie=True: identity comes from the face/body reference images, while ``shot``
    passes through her chosen expression without imposing preset hairstyles or angles.
    When is_selfie=False: Direct first-person phone snapshot with no people.
    """
    clean_scene = strip_ai_buzzwords(scene_description)
    mood_str = f", {mood}" if mood else ""
    if is_selfie and not face_in_photo:
        return _close_up_prompt(clean_scene, mood_str, location_ref, light=light) + " " + place_setting(place)
    return _snapshot_prompt(clean_scene, mood_str, is_selfie, location_ref, shot, hair, light=light).rstrip() + " " + place_setting(place)


def _selfie_look(shot: Optional[ShotVariant], hair: Optional[str], location_ref: bool, *, body: bool = True) -> str:
    look = ""
    if shot and shot.expression:
        look += f"Expression: {shot.expression}. "
    if shot and shot.angle:
        look += f"Angle: {shot.angle}. "
    if hair:
        look += f"Hair: {hair}. "
    keep = (
        "Keep her exact face, body proportions and hair colour from the portraits, not their clothes, studio backdrop, pose, light, framing or expression. "
        "Generate a new native smartphone photo; do not paste or composite the reference, generate newly-worn clothing with visible fabric folds and seams. "
        if body else
        "Keep her exact face and hair colour from the portraits, not their clothes, studio backdrop, pose, light, framing or expression. "
        "Generate a new native smartphone photo; do not paste or composite the reference, generate newly-worn clothing with visible fabric folds and seams. "
    )
    return look + (
        worded(keep)
        + ("Keep the room from the last reference image. " if location_ref else "")
    )


# Anti-CGI realism invariants; framing, neatness, and lighting come from the scene itself.
_PHONE_PICTURE = (
    "Shot on iPhone 15 Pro Max 24mm equivalent wide lens, f/1.78 aperture, realistic smartphone photography: "
    "natural 24-28mm wide-angle perspective, deep focus with both subject and background sharp and legible "
    "(no portrait-mode blur or DSLR bokeh), candid off-center framing, minimal processing, true-to-life muted color "
    "and auto white balance from the scene's real light source, realistic contact shadows, honest highlights, "
    "and mild sensor noise; no studio glamour, no artificial rim light, no cinematic color grading, no CGI. "
)

# Positive, caption-style smartphone optics cues matching camera-roll photos.
_COMFY_PHONE_OPTICS = (
    "candid handheld camera-roll snapshot, casual off-center framing, "
    "deep focus with background sharp and in focus, authentic ambient exposure"
)
_COMFY_SELFIE_SKIN = "natural unretouched skin texture"


def _phone_picture(light: Optional[str] = None) -> str:
    lit = strip_ai_buzzwords(light or "")
    if not lit:
        return _PHONE_PICTURE
    return (
        f"lit by {lit}. " + _PHONE_PICTURE
    )


_PHONE_CAMERA = re.compile(r"(?i)\b(?:smart|cell|i)?phone(?:'s)?\s+(?=camera\b)")
_PHONE_NOUN = r"(?:(?:her|a|the)\s+)?(?:smart|cell\s?|mobile\s|i)?phone\b(?!\s+(?:case|charger|stand))"
_PHONE_WHERE = (
    r"(?:\s+(?:(?:held|raised)\s+)?(?:up|out|raised|in\s+(?:(?:one|her|the\s+other|her\s+other)\s+)?hand|"
    r"at\s+arm'?s\s+length))"
)
_PHONE_ACTION = (
    r"(?:(?:holding|holds|raising|lifting|using|checking|scrolling(?:\s+(?:through|on))?|looking(?:\s+down)?\s+at|with|on)"
    r"\s+(?:up\s+|out\s+)?)"
)
_PHONE_PHRASE = re.compile(
    rf"(?i)[\s,]*(?:\b(?:and|while)\s+)?(?:\b{_PHONE_ACTION}{_PHONE_NOUN}{_PHONE_WHERE}*|\b{_PHONE_NOUN}{_PHONE_WHERE}+)"
)


def _without_phone(scene: str) -> str:
    """Drop the phone taking the picture from a scene: an image model draws whatever it reads."""
    scene = _PHONE_PHRASE.sub("", _PHONE_CAMERA.sub("", scene))
    return scene.strip(" ,")


_SELFIE_SKIN_LINE = worded(
    "Natural skin with real pores and subtle tone variation. The portraits only show who "
    "she is: do not copy their studio light, retouched skin, styled hair or finish. No beauty filter, no model pose. One person only."
)
_REAL_SKIN = "Natural skin with real pores and subtle tone variation."

# Seen from where, and it comes first: after the description it was ignored, and somebody else's photo of her taking one was drawn.
_SEEN_FROM = {
    "in hand": "Front-camera phone selfie ⟦{name}⟧ took at arm's length, natural close perspective. ",
    "set down": "Self-timer phone photo ⟦{name}⟧ took with her phone resting nearby, natural room perspective. ",
    "mirror": "Mirror selfie ⟦{name}⟧ took holding her phone in front of her in an ordinary mirror. ",
}
_PHONE_SET_DOWN = re.compile(r"(?i)\b(propp?ed|timer|tripod|set down)\b|\bphone (stand|stood|lean|rest|on (the|a|her)\b)")


def how_taken(scene: str) -> str:
    """'mirror', 'set down' or 'in hand', from the scene alone: a mirror among the things of her room is no mirror photo."""
    scene = scene.split(LOOKS)[0]
    if re.search(r"(?i)\b(mirror|reflect)", scene):
        return "mirror"
    return "set down" if _PHONE_SET_DOWN.search(scene) else "in hand"


def _snapshot_prompt(clean_scene: str, mood_str: str, is_selfie: bool, location_ref: bool,
                     shot: Optional[ShotVariant] = None, hair: Optional[str] = None,
                     light: Optional[str] = None) -> str:
    if is_selfie:
        taken_mode = how_taken(clean_scene)
        shown_scene = _without_phone(clean_scene) if taken_mode == "in hand" else clean_scene
        return (
            worded(_SEEN_FROM[taken_mode].format(name=NAME)) + f"{shown_scene}{mood_str}. "
            + _selfie_look(shot, hair, location_ref, body=(taken_mode != "in hand"))
            + _phone_picture(light) + _SELFIE_SKIN_LINE
        )
    return (
        f"Phone photo of {clean_scene}{mood_str}. "
        + ("Keep the room from the last reference image. " if location_ref else "")
        + _phone_picture(light) + ("" if "no people" in clean_scene.lower() else "Show no people.")
    )


def _close_up_prompt(clean_scene: str, mood_str: str, location_ref: bool,
                     light: Optional[str] = None) -> str:
    """A photo of part of her without her face: her chosen expression and the word selfie would bring the face in."""
    return (
        worded(f"Tightly cropped headless close-up phone photo of ⟦{_without_phone(_not_a_selfie(clean_scene))}⟧⟦{mood_str}⟧, "
        "zoomed in tightly on only the described body part, cropped below the neck with her head and face completely out of frame, "
        "no face and no head visible anywhere. ")
        + worded("Keep her exact body proportions and skin tone from the reference picture, not its framing, clothes, pose, light or backdrop. "
                 "Generate a new native smartphone photo; do not paste or composite the reference. ")
        + ("Keep the room from the last reference image. " if location_ref else "")
        + _phone_picture(light) + _REAL_SKIN
    )


_NEGATED_FACE = re.compile(
    r"(?i)\b(?:headless|no\s+(?:face|head)|without\s+(?:her\s+|my\s+|your\s+)?(?:face|head)|"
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

