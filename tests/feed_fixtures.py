"""Shared test fixture: one fresh feed post that she has not been shown yet."""
import datetime as dt
import uuid


def fresh_feed_candidate():
    from agent.candidates import ActionCandidate, ActionType
    post = {"uri": f"at://did:plc:test/app.bsky.feed.post/{uuid.uuid4().hex[:12]}",
            "record": {"createdAt": dt.datetime.now(dt.timezone.utc).isoformat(), "text": "a fresh post"},
            "author": {"handle": "someone.test", "did": "did:plc:someone"}}
    return ActionCandidate(ActionType.BROWSE_AND_LIKE, "", {"post": post})
