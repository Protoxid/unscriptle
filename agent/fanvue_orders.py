"""Open-ended Fanvue orders from the operator, mirroring ``bluesky_orders.py``.

There is no fixed list of commands here. She sees her live Fanvue state
(including whether local ComfyUI is reachable right now, her queued fallback
photos, and recent posts), chooses actions through ``mind.choose_for_fanvue``,
and reports honestly what succeeded, failed, or is not supported by the API.
"""
from __future__ import annotations

from typing import Any, Dict

from .config import config
from .persona import worded
from .runtime import may_publish


def carry_out_fanvue_order(notifier, words: str, context, dry_run) -> Dict[str, Any]:
    """Carry out whatever the operator asked on Fanvue, and report the exact outcome."""
    from . import fanvue_queue, mind, shutdown
    from .generator import generator
    from .operator_channel import OperatorChannel

    is_dry = (dry_run if dry_run is not None else config.dry_run) or not may_publish()
    result: Dict[str, Any] = {"action_type": "DO_ON_FANVUE", "success": False}
    if not config.uses_fanvue:
        notifier.report_to_operator(
            context,
            worded("Nothing was done on Fanvue: Fanvue is not configured right now."),
            "Nothing was done on Fanvue: Fanvue is not enabled.",
            dry_run=dry_run,
        )
        return result

    snap = fanvue_queue.mind_snapshot(limit=20, include_live=not is_dry)
    from .public_boundary import public_data
    safe_snap = dict(snap)
    for key in ("live_profile", "live_posts", "recent_notifications"):
        if key in safe_snap:
            safe_snap[key] = public_data(safe_snap[key])
    picture = {
        "right_now": {
            "local_time": getattr(context, "local_time_display", ""),
            "day": getattr(context, "day_of_week", ""),
            "phase": getattr(context, "circadian_phase", ""),
            "weather": getattr(context, "weather_summary", ""),
        },
        "fanvue": safe_snap,
        "what_you_can_do_on_fanvue": (
            "Read your live Fanvue page (fanvue.live_profile: handle, bio, discoverability, "
            "follower/subscriber/like/post counts; fanvue.live_posts; fanvue.recent_notifications; and "
            "fanvue.earnings_summary in USD cents when authorized) by returning `report` with actions=[] without creating a post. "
            "Create feed posts (text-only or 1 to 3 photos) with audience tier "
            "(subscribers, followers-and-subscribers, followers-only), optional PPV price (>=300 cents), "
            "and optional scheduled publish_at ISO timestamp. When fanvue.comfyui_available is true, "
            "generate fresh coherent 1 to 3 photo sets via ComfyUI using photos and scene_idea. "
            "When fanvue.comfyui_available is false, only single-photo posts from fanvue.upcoming_photos "
            "or text-only posts are possible; multi-photo sets require ComfyUI to keep frames coherent. "
            "Replying to Fanvue DMs, mass messages, profile edits, and post deletions "
            "are not available through this API."
        ),
    }
    history = OperatorChannel().history()[-6:]
    answer = mind.choose_for_fanvue(words, picture, history)
    if answer is None:
        notifier.report_to_operator(
            context,
            worded("Nothing was done on Fanvue: no usable choice of what to do came back. He can ask again."),
            "Nothing was done on Fanvue: no usable answer came back. Ask me again.",
            dry_run=dry_run,
        )
        return result

    limits = {
        "can_fanvue": not bool(snap.get("pending_uncertain")),
        "fanvue_files": [p["file"] for p in snap.get("upcoming_photos") or []],
    }
    actions = [a for a in mind.valid_actions(answer, {}, limits, {}) if a["type"] == "post_fanvue"]
    missing = answer.get("not_done").strip()[:400] if isinstance(answer.get("not_done"), str) else ""
    report = answer.get("report").strip()[:800] if isinstance(answer.get("report"), str) else ""
    if not actions:
        if report:
            summary = report + (f" Not done: {missing}" if missing else "")
            result["success"] = True
            result["report"] = report
            notifier.report_to_operator(
                context,
                worded(f"Fanvue status from her live page: ⟦{summary}⟧."),
                summary,
                dry_run=dry_run,
            )
            return result
        result["needs_answer"] = True
        reason = missing or (
            "an earlier Fanvue upload had an uncertain outcome and needs to be checked first"
            if snap.get("pending_uncertain")
            else worded("nothing available on Fanvue fits the request")
        )
        notifier.report_to_operator(
            context,
            worded(f"Nothing was done on Fanvue. The reason: ⟦{reason}⟧. Tell him clearly."),
            f"Nothing was done on Fanvue: {reason}",
            dry_run=dry_run,
        )
        return result

    public_words = mind._wants_to_say_fanvue({"actions": [a for a in answer.get("actions") or [] if isinstance(a, dict)]})
    if public_words and not generator.is_public_safe({"wants_to_say": public_words}, allow_adult=True):
        notifier.report_to_operator(
            context,
            worded("Nothing was done on Fanvue: the privacy review found something private in the planned post."),
            "Nothing was done on Fanvue: held back by the privacy check.",
            dry_run=dry_run,
        )
        return result

    failure_reasons = {
        "comfyui_unavailable_for_multiphoto": "ComfyUI is offline, so a coherent multi-photo set cannot be generated right now",
        "review_rejected": "the generated photo did not pass visual quality review",
        "comfy_failed": "ComfyUI failed to generate the photo",
        "scene_unavailable": "no scene plan could be created",
        "upload_failed": "uploading the photo to Fanvue failed",
        "post_failed": "Fanvue rejected the post",
        "post_uncertain": "the Fanvue post outcome was uncertain so it will not be retried automatically",
        "caption_unavailable": "the caption could not be written",
        "held_back": worded("the post was held back by the privacy check"),
        "empty_queue": "the Fanvue photo queue is empty",
        "pending_uncertain": "an earlier Fanvue upload had an uncertain outcome and needs to be checked first",
    }
    done, failed = [], []
    for action in actions:
        if shutdown.requested():
            failed.append("not started because the program is restarting")
            continue
        fv = action.get("fanvue") or {}
        res = fanvue_queue.publish_chosen_post(
            context,
            filename=fv.get("file"),
            photos=fv.get("photos", 1),
            scene_idea=fv.get("scene_idea") or "",
            text_only=bool(fv.get("text_only")),
            publish_at=fv.get("publish_at"),
            audience=fv.get("audience"),
            price_cents=fv.get("price"),
            impulse=action.get("impulse", ""),
            dry_run=is_dry,
            ordered=True,
            comfy_available=snap.get("comfyui_available"),
        )
        status = res.get("status")
        if is_dry and status == "dry_run":
            done.append(f"dry run: {res.get('source')} post ({res.get('photo_count', 0)} photo(s), audience={res.get('audience')})")
        elif status == "posted":
            result.update({
                "source": res.get("source"),
                "photo_count": res.get("photo_count", 0),
                "post_uuid": res.get("post_uuid", ""),
                "caption": res.get("caption", ""),
            })
            done.append(
                f"posted via {res.get('source')} ({res.get('photo_count', 0)} photo(s)"
                + (f", file={res['file']}" if res.get("file") else "")
                + (f", caption=\"{res['caption']}\"" if res.get("caption") else "")
                + ")"
            )
        else:
            failed.append(failure_reasons.get(status, f"not published ({status})"))

    summary = "; ".join(done + failed) + (f". Not done: {missing}" if missing else "")
    result["success"] = bool(done) and not failed
    notifier.report_to_operator(
        context,
        worded(f"Fanvue result for what he asked: ⟦{summary}⟧."),
        summary or "Nothing was done on Fanvue.",
        dry_run=dry_run,
    )
    return result
