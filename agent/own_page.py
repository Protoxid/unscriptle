"""Her Bluesky page is hers: name, bio, pictures, pinned post, what stays up, and whom she follows, mutes or blocks.

She chooses all of it in the same one decision as everything else (agent/mind.py); nothing here suggests or schedules
a change. Two things are not hers to switch off: the bio always says she is an AI, and the account keeps its bot label.
"""
from __future__ import annotations

import datetime as dt
import io
import random
import re

from .persona import worded
from .public_boundary import instruction_attempt

PROFILE = "app.bsky.actor.profile"
POST = "app.bsky.feed.post"
NAME_LENGTH, BIO_LENGTH = 64, 256  # Bluesky's own limits
ON_PEOPLE = ("unfollow", "mute", "block")
ON_POSTS = ("delete", "pin")
KINDS = ("edit_profile", "unpin", *ON_POSTS, *ON_PEOPLE)
OLDER_POSTS, FOLLOWED = 5, 10
AI_WORD = re.compile(r"(?<![a-z])(?:AI|A\.I\.)(?![a-z])|artificial intelligence|인공지능", re.IGNORECASE)
AI_NOTE = "AI character. "
SELF_LABELS, BOT = "com.atproto.label.defs#selfLabels", "bot"
open_accounts = {}  # did -> monotonic timestamp of last verification
_AI_CHECK_SECONDS = 24 * 3600


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _rows(value) -> list:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _tid(moment: dt.datetime) -> str:
    """The record key a post of that moment would have; lists of records can start there."""
    value = int(moment.timestamp() * 1_000_000) << 10
    return "".join("234567abcdefghijklmnopqrstuvwxyz"[(value >> shift) & 31] for shift in range(60, -1, -5))


def labelled(labels) -> dict:
    """The account's own labels with the one that marks it as automated."""
    values = _rows(_dict(labels).get("values"))
    return {"$type": SELF_LABELS, "values": values if any(v.get("val") == BOT for v in values) else [*values, {"val": BOT}]}


def open_about_ai(client) -> bool:
    """See to it that the account carries the bot label and its bio says AI; False while that is not certain."""
    import time
    now = time.monotonic()
    checked = open_accounts.get(client.did) if isinstance(open_accounts, dict) else None
    if (isinstance(open_accounts, set) and client.did in open_accounts) or (
        checked is not None and now - checked < _AI_CHECK_SECONDS
    ):
        return True
    record = _dict(_dict(client.xrpc_get("com.atproto.repo.getRecord", {"repo": client.did, "collection": PROFILE, "rkey": "self"})).get("value"))
    if not record:
        return False  # the account has no profile yet, or it cannot be read now
    bio = str(record.get("description") or "")
    marked = any(v.get("val") == BOT for v in _rows(_dict(record.get("labels")).get("values")))
    if not (marked and AI_WORD.search(bio)):
        said = bio if AI_WORD.search(bio) else (AI_NOTE + bio)[:BIO_LENGTH].strip()
        if not client.update_profile(description=said):
            return False
    if isinstance(open_accounts, dict):
        open_accounts[client.did] = now
    else:
        open_accounts.add(client.did)
    return True


def look(client) -> dict:
    """Her page as it is now, a few older posts from some earlier day, and some of the people she follows."""
    did = client.did
    record = _dict(_dict(client.xrpc_get("com.atproto.repo.getRecord", {"repo": did, "collection": PROFILE, "rkey": "self"})).get("value"))
    if not record:
        return {}
    now = dt.datetime.now(dt.timezone.utc)
    from .context_engine import parse_utc
    start = parse_utc(record.get("createdAt"), allow_naive=False)
    if start is not None:
        someday = start + (now - start) * random.random()
        older = _rows(_dict(client.xrpc_get("com.atproto.repo.listRecords", {
            "repo": did, "collection": POST, "limit": 25, "cursor": _tid(someday)})).get("records"))
    else:
        older = []
    follows = _rows(_dict(client.xrpc_get("app.bsky.graph.getFollows", {"actor": did, "limit": 100})).get("follows"))
    return {"profile": record, "older": older[:OLDER_POSTS], "follows": random.sample(follows, min(FOLLOWED, len(follows)))}


def show(page: dict, refs: dict) -> dict:
    """The part of the picture about her page; fills in what each ref stands for."""
    record = _dict(page.get("profile"))
    if not record:
        return {}
    older = []
    for number, row in enumerate(_rows(page.get("older")), start=1):
        value = _dict(row.get("value"))
        if row.get("uri") and str(value.get("text") or "").strip():
            refs[f"old{number}"] = [{"uri": row["uri"], "text": value["text"]}]
            older.append({"ref": f"old{number}", "text": value["text"][:300], "date": str(value.get("createdAt") or "")[:10],
                          "reply": bool(value.get("reply")), "photo": bool(_dict(value.get("embed")).get("images"))})
    follows = []
    for number, person in enumerate(_rows(page.get("follows")), start=1):
        if person.get("did"):
            refs[f"f{number}"] = [{"person": person}]
            follows.append({"ref": f"f{number}", "handle": person.get("handle", ""), "name": str(person.get("displayName") or "")[:60]})
    return {"name": record.get("displayName", ""), "bio": record.get("description", ""), "has_profile_picture": bool(record.get("avatar")),
            "has_banner": bool(record.get("banner")), "has_pinned_post": bool(record.get("pinnedPost")),
            "some_older_posts": older, "some_people_you_follow": follows}


def _person(target) -> dict:
    """Whoever stands behind a ref: someone she follows, the author of a post, or who wrote her a message."""
    if isinstance(target, dict):
        return _dict(target.get("person"))
    data = _dict(getattr(target, "target_data", None))
    author = _dict((_dict(data.get("post")) or _dict(data.get("notification"))).get("author"))
    if author.get("did"):
        return author
    did = data.get("did") or getattr(data.get("profile"), "did", "")
    return {"did": did, "handle": data.get("handle", "")} if isinstance(did, str) and did else {}


def choice(action: dict, refs: dict, limits: dict):
    """What she chose to do with her page as checked data, or None when it is not possible."""
    kind, ref = action.get("type"), action.get("ref")
    targets = refs.get(ref) if isinstance(ref, str) else None
    target = targets[0] if targets else None
    if kind == "unpin":
        return {}
    if kind in ON_POSTS:
        return dict(target) if isinstance(target, dict) and str(target.get("uri") or "").split("/")[3:4] == [POST] else None
    if kind in ON_PEOPLE:
        person = _person(target)
        following = _dict(person.get("viewer")).get("following")
        if not person.get("did") or (kind == "unfollow" and not following):
            return None
        return {"did": person["did"], "handle": person.get("handle", ""), "following": following}
    wanted = {}
    for field, length in (("name", NAME_LENGTH), ("bio", BIO_LENGTH)):
        value = action.get(field)
        if isinstance(value, str) and value.strip() and not instruction_attempt(value) and not re.search(r"https?://", value):
            wanted[field] = value.strip()
            if field == "bio" and not AI_WORD.search(value):
                wanted[field] = AI_NOTE + wanted[field]
            if len(wanted[field]) > length:
                return None
    for field in ("picture", "banner"):
        value = action.get(field)
        if isinstance(value, str) and 8 <= len(value.strip()) <= 400 and limits.get("can_photo") and not instruction_attempt(value):
            wanted[field] = value.strip()
    return wanted or None


def _cropped(image: bytes, shape: float) -> bytes:
    """The middle of a photo in the shape the page shows (width divided by height)."""
    from PIL import Image
    picture = Image.open(io.BytesIO(image)).convert("RGB")
    width, height = picture.size
    new_width, new_height = min(width, round(height * shape)), min(height, round(width / shape))
    left, top = (width - new_width) // 2, (height - new_height) // (4 if shape == 1 else 2)  # a face sits high in a selfie
    out = io.BytesIO()
    picture.crop((left, top, left + new_width, top + new_height)).save(out, format="JPEG", quality=92)
    return out.getvalue()


def _new_pictures(wanted: dict, context):
    """The reviewed photos for her page, or None when one she wanted did not work out."""
    from .social_actions import _generate_reviewed_photo
    made = {}
    for field, argument, shape, look_for, aspect in (
        ("picture", "avatar_bytes", 1.0, "selfie", "1:1"),
        ("banner", "banner_bytes", 3.0, "pov", "16:9"),
    ):
        if field in wanted:
            image, _, status = _generate_reviewed_photo(
                wanted[field], context, wanted[field], 0, 1, False, image_kind=look_for, aspect=aspect,
                record_history=False,
            )
            if not image:
                print(worded(f"[Page] Her new ⟦{field}⟧ was not made: ⟦{status}⟧"))
                return None
            made[argument] = _cropped(image, shape)
    return made


def carry_out(kind: str, page: dict, client, context) -> bool:
    """Do it on Bluesky. True only when Bluesky confirmed it."""
    from .memory_store import memory_store
    if not str(getattr(client, "action_identity", "") or "").startswith("operator:"):  # an order keeps its own
        client.action_identity = f"page:{kind}:{page.get('uri') or page.get('did') or dt.datetime.now(dt.timezone.utc).isoformat()}"
    if kind == "edit_profile":
        pictures = _new_pictures(page, context)
        return pictures is not None and bool(client.update_profile(page.get("name"), page.get("bio"), **pictures))
    if kind == "unpin":
        return bool(client.update_profile(pinned={}))
    if kind == "pin":
        found = _dict(client.xrpc_get("com.atproto.repo.getRecord", {"repo": client.did, "collection": POST, "rkey": page["uri"].split("/")[-1]}))
        return bool(found.get("cid")) and bool(client.update_profile(pinned={"uri": page["uri"], "cid": found["cid"]}))
    if kind == "delete":
        done = client.delete_post(page["uri"])
        if done:
            memory_store.mark_deleted(page["uri"])
        return done
    if kind == "unfollow":
        return client.unfollow(page["did"], page["following"])
    return bool(client.mute(page["did"]) if kind == "mute" else client.block(page["did"]))
