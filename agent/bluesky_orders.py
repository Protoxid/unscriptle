"""His orders for Bluesky that have no path of their own: whatever she can do there herself, she can do because he says so.

There is no list of orders here. She looks at the same phone and page as in her own wakeups, chooses from the same
actions (``mind.ACTION_KINDS``), and the same checks, reviews and delivery steps carry them out. He then hears what
Bluesky confirmed, what did not go through, and what could not be done at all.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict

from .persona import worded
from .candidates import NAMED_BY_HIM, ActionCandidate, ActionType, eligible_candidates, gather_candidates
from .config import config
from .delivery import exclude_completed_candidates

MAX_NAMED = 3
_POST_LINK = re.compile(r"bsky\.app/profile/([^/\s]+)/post/([a-z0-9]+)", re.I)
_PERSON_LINK = re.compile(r"bsky\.app/profile/([^/\s?#]+)", re.I)
_HANDLE = re.compile(r"(?<![\w.@/-])@?((?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,})(?![\w-])", re.I)
_SHORT_HANDLE = re.compile(r"(?<![\w.@/-])@([a-z0-9](?:[a-z0-9-]*[a-z0-9])?)(?![\w.-]*\w)", re.I)


def _named(words: str, client) -> tuple:
    """(people, their recent posts and any post he linked), looked up from the handles and links in his own words."""
    links = _POST_LINK.findall(words)
    plain = re.sub(r"https?://\S+|\bbsky\.app/\S+", " ", words)
    handles = [h for h, _ in links] + _PERSON_LINK.findall(words) + _HANDLE.findall(plain) + [
        h + ".bsky.social" for h in _SHORT_HANDLE.findall(plain)]
    people, posts = {}, []
    for handle in list(dict.fromkeys(h.lower() for h in handles))[:MAX_NAMED]:
        person = client.xrpc_get("app.bsky.actor.getProfile", {"actor": handle})
        if isinstance(person, dict) and person.get("did"):
            people[handle] = person
    wanted = [f"at://{people[h.lower()]['did']}/app.bsky.feed.post/{key}" for h, key in links if h.lower() in people]
    if wanted:
        found = client.xrpc_get("app.bsky.feed.getPosts", {"uris": wanted[:25]})
        posts += [p for p in (found.get("posts") or []) if isinstance(p, dict)] if isinstance(found, dict) else []
    for person in people.values():
        if person["did"] != client.did:
            posts += [row["post"] for row in client.get_author_feed(person["did"], limit=5) if isinstance(row, dict) and row.get("post")]
    return list(people.values()), list({p["uri"]: p for p in posts if p.get("uri")}.values())


def _what_she_sees(words: str, context, client) -> tuple:
    """(picture, refs, limits): her phone and page as in a wakeup, with whoever and whatever he named in it."""
    from . import mind
    from .budget_manager import budget_manager
    from .mind_state import mind_store
    from .wakeup import _her_page, _own_post_allowed
    people, posts = _named(words, client)
    mine = [p for p in posts if (p.get("author") or {}).get("did") == client.did]
    named, _ = gather_candidates(context, [], [], [{"post": p, "source": NAMED_BY_HIM} for p in posts if p not in mine])
    around, _ = gather_candidates(context, client.list_notifications(limit=30), client.list_convos(limit=10),
                                  client.get_discovery_feed(limit=25))
    around, _ = eligible_candidates(around, context, hide_offered=False)
    named = exclude_completed_candidates(named)
    uris = {c.target_data["post"]["uri"] for c in named}
    candidates = named + [c for c in around if ((c.target_data or {}).get("post") or {}).get("uri") not in uris]
    limits = {"can_post": _own_post_allowed(), "can_photo": bool(config.allow_images and budget_manager.can_generate_image()[0])}
    if math.isfinite(config.reply_cap):
        limits["replies_left_today"] = max(0, config.reply_cap - context.replies_today)
    picture, refs = mind.build_picture(context, mind_store().load(), candidates, {}, limits, (), _her_page(False, True))
    picture.pop("him", None)
    for number, post in enumerate(mine, start=1):
        text = str((post.get("record") or {}).get("text") or "")
        refs[f"linked{number}"] = [{"uri": post["uri"], "text": text}]
        picture.setdefault("your_posts_he_linked", []).append({"ref": f"linked{number}", "text": text[:400]})
    for number, person in enumerate((p for p in people if p["did"] != client.did), start=1):
        viewer = person.get("viewer") or {}
        ref, choices = f"u{number}", ["mute", "block"]
        refs[ref] = [{"person": person}]
        if viewer.get("following"):
            choices.append("unfollow")
        elif config.allow_follows:
            choices.append("follow")
            refs[ref].append(ActionCandidate(ActionType.FOLLOW, worded("He named this account."), {
                "did": person["did"], "handle": person.get("handle", ""), "post": {"author": person}, "source": NAMED_BY_HIM}))
        from .public_boundary import public_data
        picture.setdefault("people_he_named", []).append(public_data({
            "ref": ref, "can": choices, "handle": person.get("handle", ""), "name": str(person.get("displayName") or "")[:60],
            "bio": str(person.get("description") or "")[:160]}))
    return picture, refs, limits


def _in_words(action: Dict[str, Any], notes: list) -> str:
    """One action as a plain fact, such as ``edit profile (bio: ...)``."""
    if "page" in action:
        facts = {k: action["page"].get(k) for k in ("name", "bio", "picture", "banner", "text", "handle")}
    else:
        data = action["candidate"].target_data or {}
        author = (data.get("post") or data.get("notification") or {}).get("author") or {}
        facts = {"with": data.get("handle") or author.get("handle"), "text": next((n["text"] for n in notes if n.get("text")), "")}
    told = "; ".join(f"{k}: {v}" for k, v in facts.items() if v)
    return action["type"].replace("_", " ") + (f" ({told})" if told else "")


def carry_out_order(notifier, words: str, context, dry_run) -> Dict[str, Any]:
    """Do on Bluesky what he told her to, and tell him exactly how it went. ``words`` is his own message."""
    from . import mind, shutdown
    from .bsky_client import bsky_client as client
    from .generator import generator
    from .operator_channel import OperatorChannel
    from .wakeup import _mind_do, _run_her_page
    result: Dict[str, Any] = {"action_type": "DO_ON_BLUESKY", "success": False}
    identity = str(getattr(notifier, "action_identity", "") or "")
    if not identity.startswith("operator:"):
        identity = "operator:" + identity
    picture, refs, limits = _what_she_sees(words, context, client)
    history = OperatorChannel().history()[-6:]
    answer = mind.choose_for_him(words, picture, history)
    wanted = (answer or {}).get("look_up")
    searches = [" ".join(q.split())[:300] for q in wanted if isinstance(q, str) and q.strip()][:3] if isinstance(wanted, list) else []
    if searches:  # once; without web search she is asked again with nothing found, and says so
        from . import privacy_guard
        from .discussion import ReferenceLibrary
        from .reading import look_up
        _, pages = look_up(searches)
        safe_pages = []
        for page in pages:
            if not privacy_guard.find(str(page.get("query") or "")):  # her public writing may cite it
                ReferenceLibrary().save_source(page)
                safe_pages.append(page)
        for idx, page in enumerate(safe_pages, start=1):
            wref = f"w{idx}"
            refs[wref] = [page]
            picture.setdefault("phone", {}).setdefault("reading", []).append({
                "ref": wref, "title": str(page.get("title") or "")[:120], "url": str(page.get("url") or ""),
                "text": str(page.get("text") or "")[:1000],
            })
        answer = mind.choose_for_him(words, picture, history, looked_up=pages)
    if answer is None:
        notifier.report_to_operator(context, worded("Nothing was done on Bluesky: no usable choice of what to do came back. He can ask again."),
                                  "Nothing was done on Bluesky: no usable answer came back. Ask me again.", dry_run=dry_run)
        return result
    actions = [a for a in mind.valid_actions(answer, refs, limits, {}) if a["type"] in mind.ACTION_KINDS]
    missing = answer.get("not_done").strip()[:400] if isinstance(answer.get("not_done"), str) else ""
    if not actions:
        # His next message can settle it: the order stays open like any other question she asks him.
        result["needs_answer"] = True
        reason = missing or worded("nothing she can see or do there fits the order")
        notifier.report_to_operator(context, worded(f"Nothing was done on Bluesky. The reason: ⟦{reason}⟧. Tell him, and ask him if he can settle it."),
                                  f"Nothing was done on Bluesky: {reason}", dry_run=dry_run)
        return result

    for action in actions:  # a post he ordered keeps the words chosen for it instead of being written anew
        if action.get("candidate") is not None and action["candidate"].target_data.get("post_kind") == "own":
            action["candidate"].target_data["post_kind"] = "ordered"
    public_words = mind._wants_to_say({"actions": [a for a in answer["actions"] if isinstance(a, dict)]})
    safe = not public_words or generator.is_public_safe({"wants_to_say": public_words})
    done, failed = [], []
    for number, action in enumerate(actions, start=1):
        if shutdown.requested():
            failed.append(_in_words(action, []) + ": not started, the program is restarting")
            continue
        if not safe and action["type"] in ("post", "edit_profile"):
            failed.append(_in_words(action, []) + ": held back, the privacy review found something private in it")
            continue
        if not safe and action["candidate"] is not None:
            action["candidate"].target_data.pop("idea", None)
        client.held_back, notes, order = "", [], f"{identity}:{number}"
        went_through = (_run_her_page(action, context, notes, order=order) if "page" in action
                        else _mind_do(action, context, False, True, executed_notes=notes, order=order))
        fact = _in_words(action, notes)
        if went_through:
            done.append(fact)
        else:
            failed.append(fact + (worded(": held back, it contains something from her private records") if client.held_back
                                  else ": did not go through, Bluesky did not confirm it or a review stopped it"))
    result.update(success=bool(done) and not failed, did=done)
    facts = [f"Done and confirmed on Bluesky: {'; '.join(done)}." if done else "Nothing was changed on Bluesky.",
             f"Not done: {'; '.join(failed)}." if failed else "",
             worded(f"This part of his order could not be done: ⟦{missing}⟧.") if missing else ""]
    told = " ".join(f for f in facts if f)
    notifier.report_to_operator(context, told, told, dry_run=dry_run)
    return result
