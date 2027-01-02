"""Typed cross-module payload contracts for Unscriptle.

These contracts describe the shapes passed between scene planning, the mind
orchestrator, the Fanvue queue/client, and the operator Telegram channel.
All types are pure standard-library definitions with no runtime side effects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

FanvueAudience = Literal["subscribers", "followers-and-subscribers", "followers-only"]
FeelingAbout = Literal["him", "bluesky", "world", "life"]
PhotoKind = Literal["selfie", "pov"]


class ScenePlan(TypedDict, total=False):
    """Normalized scene dictionary stored in ``PhotoWriting.last_scene``."""

    description: str
    is_selfie: bool
    face_in_photo: bool
    taken: str | None
    location: str | None
    place: str | None
    expression: str | None
    wearing: str | None
    light: str | None
    aspect: str
    shot: str | None


MindRightNow = TypedDict(
    "MindRightNow",
    {
        "location": str,
        "activity": str,
        "inner_thought": str,
        "in_short": str,
        "with": list[str],
        "at_home": bool | None,
        "wearing": str | None,
    },
    total=False,
)


class MindFeeling(TypedDict, total=False):
    """One feeling delta returned by the mind orchestrator."""

    feeling: str
    level: float
    because: str
    about: FeelingAbout
    lasts_hours: float | None


class MindThreadNote(TypedDict, total=False):
    """One life-thread note returned by the mind orchestrator."""

    id: str | None
    about: str | None
    note: str
    over: bool


class MindPlanUpdate(TypedDict, total=False):
    """Progress or status update for an existing plan."""

    plan_id: str
    completed_step: int | None
    status: str | None


class MindActionPayload(TypedDict, total=False):
    """Raw action entry proposed by the mind orchestrator before validation."""

    type: str
    ref: str | None
    impulse: str
    photo: PhotoKind | None
    photos: int
    thread: bool
    source_ref: str | None
    like_target: bool
    name: str | None
    bio: str | None
    picture: str | None
    banner: str | None
    file: str | None
    scene_idea: str | None
    text_only: bool
    audience: FanvueAudience | None
    price: int | None
    publish_at: str | None


class MindTiming(TypedDict, total=False):
    """Wakeup pacing returned by the mind orchestrator."""

    delay_minutes: float
    next_check_minutes: int


class MindDecision(TypedDict, total=False):
    """Top-level decision payload returned by ``agent.mind.decide()``."""

    right_now: MindRightNow
    feelings: list[MindFeeling]
    thread_notes: list[MindThreadNote]
    plan_updates: list[MindPlanUpdate]
    new_plan: dict[str, object] | None
    life_changes: list[dict[str, object]]
    hopes: list[dict[str, object]]
    people: list[dict[str, object]]
    places: list[dict[str, object]]
    curious_about: list[str]
    wondering: list[dict[str, object]]
    private_note: str | None
    actions: list[MindActionPayload]
    timing: MindTiming


class FanvueUpcomingPhoto(TypedDict):
    """One unposted queue image exposed to the mind engine."""

    file: str
    cue: str
    audience: str
    price: int | None


class FanvueRecentPost(TypedDict, total=False):
    """Summary of a recently published Fanvue post."""

    file: str
    source: str
    photo_count: int
    audience: str
    price: int | None
    hours_ago: float | None
    caption: str


class FanvueSnapshot(TypedDict, total=False):
    """Public-safe Fanvue state returned by ``fanvue_queue.mind_snapshot()``."""

    can_post: bool
    comfyui_available: bool
    pending_uncertain: bool
    hours_since_last_post: float | None
    min_interval_hours: float
    default_audience: str
    queued_count: int
    upcoming_photos: list[FanvueUpcomingPhoto]
    recent_posts: list[FanvueRecentPost]
    live_profile: dict[str, object]
    live_posts: list[dict[str, object]]
    earnings_summary: dict[str, object]
    recent_notifications: list[dict[str, object]]


@dataclass(frozen=True, slots=True)
class FanvuePostRequest:
    """Validated ``post_fanvue`` action parameters passed to the queue publisher."""

    file: str | None = None
    photos: int = 1
    scene_idea: str = ""
    text_only: bool = False
    audience: str | None = None
    price: int | None = None
    publish_at: str | None = None


class OperatorTurnEdit(TypedDict, total=False):
    """Record of an edited operator Telegram message within a stored turn."""

    id: str
    first: str
    now: str
    at: str
    learned: bool


class OperatorTurn(TypedDict, total=False):
    """Encrypted operator conversation turn stored by ``OperatorChannel``."""

    inbound: str
    reply: str
    directive: dict[str, object]
    ack_sent: bool
    stage: str
    created_at: str
    result: dict[str, object]
    his_messages: dict[str, str]
    edits: list[OperatorTurnEdit]
    spontaneous: bool
    left_unanswered: bool
    put_off: bool
    reacted: str
    forgotten: bool


__all__ = [
    "FanvueAudience",
    "FanvuePostRequest",
    "FanvueRecentPost",
    "FanvueSnapshot",
    "FanvueUpcomingPhoto",
    "FeelingAbout",
    "MindActionPayload",
    "MindDecision",
    "MindFeeling",
    "MindPlanUpdate",
    "MindRightNow",
    "MindThreadNote",
    "MindTiming",
    "OperatorTurn",
    "OperatorTurnEdit",
    "PhotoKind",
    "ScenePlan",
]
