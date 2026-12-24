"""AT Protocol and Bluesky client for the persona.

The parts: bsky_transport (session and XRPC calls), bsky_content (links, languages, images and what a post shows)
and bsky_social (feeds, threads, notifications, private messages and publishing).
"""
from __future__ import annotations

from .bsky_content import BskyContent
from .bsky_social import BskySocial
from .bsky_transport import BskyTransport


class BlueskyClient(BskyTransport, BskyContent, BskySocial):
    """Her Bluesky account: connection, reading and writing."""


bsky_client = BlueskyClient()
