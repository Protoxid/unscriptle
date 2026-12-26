"""What she reads and does on Bluesky: feeds, threads, notifications, private messages and publishing."""
from __future__ import annotations

import datetime as dt
import urllib.parse
from typing import Any, Dict, List, Optional, Set, Tuple

from .persona import NAME, worded
from .config import config


class BskySocial:
    """Feeds, threads, notifications, private messages and publishing."""

    # --- Feed & Content Reading ---
    def get_timeline(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Retrieves user's home timeline."""
        res = self.xrpc_get("app.bsky.feed.getTimeline", {"limit": limit})
        return res.get("feed", [])

    def search_posts(self, query: str, limit: int = 15) -> List[Dict[str, Any]]:
        """Searches posts across Bluesky."""
        from .recency import MAX_POST_AGE
        since = (dt.datetime.now(dt.timezone.utc) - MAX_POST_AGE).isoformat().replace("+00:00", "Z")
        res = self.xrpc_get("app.bsky.feed.searchPosts", {"q": query, "limit": limit, "sort":"latest", "since":since})
        return res.get("posts", [])

    def get_saved_feed_uris(self) -> List[str]:
        """Retrieves pinned/saved Bluesky custom feed URIs from actor preferences (cached per session)."""
        from .runtime import MODE
        if MODE.get() == "offline":
            return []
        if self._saved_feed_uris is not None:
            return list(self._saved_feed_uris)
        res = self.xrpc_get("app.bsky.actor.getPreferences")
        prefs = res.get("preferences", []) if isinstance(res, dict) else []
        pinned: List[str] = []
        saved: List[str] = []
        for pref in prefs:
            if not isinstance(pref, dict):
                continue
            ptype = pref.get("$type", "")
            if ptype == "app.bsky.actor.defs#savedFeedsPrefV2":
                for item in pref.get("items", []):
                    if not isinstance(item, dict) or item.get("type") != "feed":
                        continue
                    val = item.get("value", "")
                    if isinstance(val, str) and val.startswith("at://"):
                        if item.get("pinned"):
                            pinned.append(val)
                        else:
                            saved.append(val)
            elif ptype == "app.bsky.actor.defs#savedFeedsPref":
                for val in pref.get("pinned", []):
                    if isinstance(val, str) and val.startswith("at://"):
                        pinned.append(val)
                for val in pref.get("saved", []):
                    if isinstance(val, str) and val.startswith("at://"):
                        saved.append(val)
        uris = list(dict.fromkeys(pinned + saved))
        if isinstance(res, dict) and "preferences" in res:
            self._saved_feed_uris = uris
        return list(uris)

    def get_custom_feed(self, feed_uri: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieves posts from a Bluesky custom feed generator."""
        if not feed_uri:
            return []
        res = self.xrpc_get("app.bsky.feed.getFeed", {"feed": feed_uri, "limit": limit})
        return res.get("feed", []) if isinstance(res, dict) else []

    def discover_popular_feeds(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Finds popular, safe Bluesky custom feed generators matching a topic query."""
        if not query:
            return []
        res = self.xrpc_get("app.bsky.unspecced.getPopularFeedGenerators", {"query": query, "limit": limit})
        feeds = res.get("feeds", []) if isinstance(res, dict) else []
        unsafe_terms = ("18+", "nsfw", "🔞", "porn", "xxx", "erotic", "onlyfans", "fetish", "hentai", "야동", "성인")
        adult_labels = {"porn", "sexual", "nudity", "graphic-media"}
        safe_feeds: List[Dict[str, Any]] = []
        for fg in feeds:
            if not isinstance(fg, dict):
                continue
            text = f"{fg.get('displayName') or ''}\n{fg.get('description') or ''}".lower()
            if any(term in text for term in unsafe_terms):
                continue
            raw_labels = fg.get("labels") or []
            label_vals = {
                str(lb.get("val", "") if isinstance(lb, dict) else lb).lower()
                for lb in raw_labels
            }
            if label_vals & adult_labels:
                continue
            safe_feeds.append(fg)
        return safe_feeds

    def get_author_feed(self, actor: str, limit: int = 4) -> List[Dict[str, Any]]:
        """Retrieves recent original posts for an author (posts_no_replies)."""
        if not actor:
            return []
        res = self.xrpc_get("app.bsky.feed.getAuthorFeed", {"actor": actor, "limit": limit, "filter": "posts_no_replies"})
        return res.get("feed", []) if isinstance(res, dict) else []

    def get_discovery_feed(
        self,
        limit: int = 25,
        topics: Optional[List[str]] = None,
        follower_dids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves discovery feed posts:
        Combines timeline posts from followed accounts with custom feeds, new-follower posts,
        and dynamic topic searches.
        Returns normalized list of candidate items [{'post': post_dict, 'source': ...}, ...].
        """
        items: List[Dict[str, Any]] = []
        seen_uris: Set[str] = set()
        from .recency import post_recency
        from .runtime import MODE

        # 1. Timeline posts from followed accounts
        timeline = self.get_timeline(limit=15)
        for t in timeline:
            p = t.get("post", t) if isinstance(t, dict) else {}
            u = p.get("uri")
            if u and u not in seen_uris and post_recency(p) == "recent":
                seen_uris.add(u)
                items.append({"post": p, "source": "timeline"})

        # Optional curiosity derived only from public continuity, never a random topic rotation.
        from .discussion import discovery_queries
        chosen_topics = topics[:2] if topics is not None else discovery_queries()

        # 2. Custom feeds (configured or saved; fallback to popular feed discovery if none configured)
        if topics is None and MODE.get() != "offline":
            feed_entries: List[Tuple[str, str]] = []
            seen_feed_uris: Set[str] = set()
            for uri in list(config.custom_feed_uris) + self.get_saved_feed_uris():
                if isinstance(uri, str) and uri.startswith("at://") and uri not in seen_feed_uris:
                    seen_feed_uris.add(uri)
                    label = uri.rstrip("/").split("/")[-1][:24] or "custom"
                    feed_entries.append((uri, label))

            selected_feeds: List[Tuple[str, str]] = []
            if feed_entries:
                if len(feed_entries) <= 2:
                    selected_feeds = feed_entries
                else:
                    slot = int(dt.datetime.now(dt.timezone.utc).timestamp() // 3600) % len(feed_entries)
                    selected_feeds = [feed_entries[slot], feed_entries[(slot + 1) % len(feed_entries)]]
            elif config.enable_custom_feed_discovery and chosen_topics:
                for fg in self.discover_popular_feeds(chosen_topics[0], limit=2):
                    uri = fg.get("uri", "") if isinstance(fg, dict) else ""
                    if isinstance(uri, str) and uri.startswith("at://"):
                        label = str(fg.get("displayName") or uri.rstrip("/").split("/")[-1])[:24]
                        selected_feeds.append((uri, label))
                        break

            for feed_uri, label in selected_feeds:
                for fp in self.get_custom_feed(feed_uri, limit=8):
                    p = fp.get("post", fp) if isinstance(fp, dict) else {}
                    u = p.get("uri") if isinstance(p, dict) else None
                    if u and u not in seen_uris and post_recency(p) == "recent":
                        seen_uris.add(u)
                        items.append({"post": p, "source": f"feed:{label}"})

        # 3. Topic search posts
        for topic in chosen_topics:
            search_res = self.search_posts(topic, limit=8)
            for p in search_res:
                u = p.get("uri")
                if u and u not in seen_uris and post_recency(p) == "recent":
                    seen_uris.add(u)
                    items.append({"post": p, "source": f"search:{topic}"})

        # 4. Recent posts from newly arrived followers
        if follower_dids and MODE.get() != "offline":
            for did in list(dict.fromkeys(follower_dids))[:2]:
                if not did:
                    continue
                for ap in self.get_author_feed(did, limit=2):
                    p = ap.get("post", ap) if isinstance(ap, dict) else {}
                    u = p.get("uri") if isinstance(p, dict) else None
                    if u and u not in seen_uris and post_recency(p) == "recent":
                        seen_uris.add(u)
                        items.append({"post": p, "source": "new_follower"})
                        break

        # Interleave observation sources so a full timeline cannot hide all discovery results.
        from itertools import zip_longest
        groups = {}
        for item in items:
            groups.setdefault(item["source"], []).append(item)
        return [item for row in zip_longest(*groups.values()) for item in row if item is not None][:limit]

    def get_thread_context(self, uri: str, depth: int = 4) -> Dict[str, Any]:
        """
        Retrieves thread details to obtain complete conversation context
        including root post, intermediate parents, sibling replies, and embed summaries.
        """
        encoded_uri = urllib.parse.quote(uri)
        res = self.xrpc_get("app.bsky.feed.getPostThread", {"uri": uri, "depth": depth})
        thread = res.get("thread", {})

        posts_chain: List[Dict[str, Any]] = []
        curr = thread
        while curr and curr.get("$type") == "app.bsky.feed.defs#threadViewPost":
            p = curr.get("post", {})
            if p:
                posts_chain.append({
                    "uri": p.get("uri"),
                    "cid": p.get("cid"),
                    "author": p.get("author", {}).get("handle", ""),
                    "author_did": p.get("author", {}).get("did", ""),
                    "text": p.get("record", {}).get("text", ""),
                    "links": [f.get("uri") for facet in p.get("record", {}).get("facets", [])
                              for f in facet.get("features", []) if f.get("$type") == "app.bsky.richtext.facet#link"],
                    "media_present_not_inspected": bool(p.get("embed")),
                    "media_alt_texts": self.extract_image_alt_texts(p),
                    "media_urls": self.extract_image_urls(p),
                    "embed_summary": self.extract_embed_summary(p),
                })
            parent_node = curr.get("parent")
            if parent_node and parent_node.get("$type") == "app.bsky.feed.defs#threadViewPost":
                curr = parent_node
            else:
                break

        # Reverse chain so it goes Root -> Parent -> Current
        posts_chain.reverse()

        sibling_replies: List[Dict[str, str]] = []
        raw_replies = thread.get("replies") if isinstance(thread, dict) else None
        if isinstance(raw_replies, list):
            from .validator import ContentValidator
            ranked_siblings = []
            for rep in raw_replies:
                if not isinstance(rep, dict) or rep.get("$type") != "app.bsky.feed.defs#threadViewPost":
                    continue
                rp = rep.get("post", {})
                r_text = (rp.get("record") or {}).get("text", "") if isinstance(rp, dict) else ""
                if not isinstance(r_text, str) or not r_text.strip():
                    continue
                likes = rp.get("likeCount", 0) or 0
                ranked_siblings.append((
                    likes,
                    {
                        "author": str((rp.get("author") or {}).get("handle", "")),
                        "text": ContentValidator.sanitize_untrusted_input(r_text)[:240],
                    },
                ))
            ranked_siblings.sort(key=lambda item: item[0], reverse=True)
            sibling_replies = [item[1] for item in ranked_siblings[:3]]

        return {
            "thread": thread,
            "chain": posts_chain,
            "root": posts_chain[0] if posts_chain else None,
            "current": posts_chain[-1] if posts_chain else None,
            "sibling_replies": sibling_replies,
        }

    def can_reply_to_thread(
        self,
        target_uri: str,
        thread_ctx: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """
        In-situ verification against the live AT Protocol post thread:
        Enforces the invariant:
        'Never comment on the same post twice without another comment in between by another user.'

        Returns (True, "OK") if safe, or (False, reason) if replying would violate the invariant.
        """
        if not target_uri:
            return False, "Empty target URI"

        if not thread_ctx:
            thread_ctx = self.get_thread_context(target_uri)

        thread = thread_ctx.get("thread", {}) if isinstance(thread_ctx, dict) else {}
        if not thread or thread.get("$type") != "app.bsky.feed.defs#threadViewPost":
            if self.dry_run:
                return True, "Thread unverified or unavailable"
            return False, "Thread unverified or unavailable"

        target_post = thread.get("post", {})
        if (target_post.get("viewer") or {}).get("replyDisabled"):
            return False, "Replies are disabled on this post"
        target_author = target_post.get("author", {})
        target_handle = (target_author.get("handle") or "").lower()
        target_did = target_author.get("did") or ""

        my_handle = (self.handle or config.bsky_handle or "").lower()
        my_did = self.did or ""

        # 1. Target post authored by self -> cannot reply to self
        if (my_handle and target_handle == my_handle) or (my_did and target_did == my_did):
            return False, "Target post was authored by " + NAME + worded(" herself")

        # 2. Check direct replies under target_post
        replies = thread.get("replies", [])
        if isinstance(replies, list):
            for rep in replies:
                if not isinstance(rep, dict) or rep.get("$type") != "app.bsky.feed.defs#threadViewPost":
                    continue
                rep_post = rep.get("post", {})
                rep_author = rep_post.get("author", {})
                rep_handle = (rep_author.get("handle") or "").lower()
                rep_did = rep_author.get("did") or ""

                if (my_handle and rep_handle == my_handle) or (my_did and rep_did == my_did):
                    # the persona has already posted a reply to this target_post!
                    # Check if another user has replied to the persona's reply:
                    child_replies = rep.get("replies", [])
                    has_subsequent_user_reply = False
                    if isinstance(child_replies, list):
                        for cr in child_replies:
                            if isinstance(cr, dict) and cr.get("$type") == "app.bsky.feed.defs#threadViewPost":
                                cr_author = cr.get("post", {}).get("author", {})
                                cr_handle = (cr_author.get("handle") or "").lower()
                                cr_did = cr_author.get("did") or ""
                                if (my_handle and cr_handle != my_handle) and (not my_did or cr_did != my_did):
                                    has_subsequent_user_reply = True
                                    break

                    if not has_subsequent_user_reply:
                        return False, NAME + " already commented on this post without another comment in between by another user"
                    else:
                        return False, NAME + " already commented directly on this post; any reply must target the subsequent comment"

        return True, "Safe to reply"

    # --- Notifications ---
    def list_notifications(self, limit: int = 30) -> List[Dict[str, Any]]:
        res = self.xrpc_get("app.bsky.notification.listNotifications", {"limit": limit})
        return res.get("notifications", [])

    def update_seen(self) -> None:
        if self.dry_run:
            return
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        self.xrpc_post("app.bsky.notification.updateSeen", {"seenAt": now_iso})

    # --- Direct Messages ---
    def list_convos(self, limit: int = 15) -> List[Dict[str, Any]]:
        res = self.chat_xrpc("chat.bsky.convo.listConvos", params={"limit": limit})
        return res.get("convos", [])

    def get_convo_messages(self, convo_id: str, limit: int = 15) -> List[Dict[str, Any]]:
        res = self.chat_xrpc("chat.bsky.convo.getMessages", params={"convoId": convo_id, "limit": limit})
        return sorted(res.get("messages", []), key=lambda m: (m.get("sentAt", ""), m.get("id", "")))

    def send_dm(self, convo_id: str, text: str, incoming_id: str = "", counterpart: str = "") -> Dict[str, Any]:
        from .runtime import may_publish
        if self.dry_run or not may_publish():
            print("[PREVIEW] Private reply prepared; not sent.")
            return {"simulated": True, "convoId": convo_id}
        incoming_id = incoming_id or str(getattr(self, "_dm_incoming_id", "") or "")
        counterpart = counterpart or str(getattr(self, "_dm_counterpart", "") or "")
        if self._hold_back([text], direct=True, counterpart=counterpart):
            return {}
        from .delivery import Outbox, action_key
        from .context_engine import parse_utc
        endpoint = "chat.bsky.convo.sendMessage"
        key = action_key(endpoint, convo_id + ":" + (getattr(self, "action_identity", "") or text))
        def lookup(saved):
            prepared_dt = parse_utc(saved.get("_prepared_at"))
            cutoff = prepared_dt - dt.timedelta(seconds=60) if prepared_dt is not None else None
            for msg in self.get_convo_messages(convo_id, limit=50):
                if msg.get("sender", {}).get("did") != self.did or msg.get("text") != saved["message"]["text"]:
                    continue
                sent_dt = parse_utc(msg.get("sentAt"))
                if cutoff is None or (sent_dt is not None and sent_dt >= cutoff):
                    return {"id": msg["id"]}
            return None
        payload = {"convoId": convo_id, "message": {"text": text}, "_prepared_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        def transport(ep, body):
            return self.chat_xrpc(ep, payload={k:v for k,v in body.items() if not k.startswith("_")}, method="POST")
        identity = getattr(self, "action_identity", "")
        payload["_incoming_id"] = incoming_id or (identity.split(":", 1)[1] if identity.startswith("ANSWER_DM:") else "")
        receipt = Outbox().send(key, endpoint, payload, transport, lookup)
        if receipt.get("id"):
            from .memory_store import memory_store
            memory_store.record_recent_dm(receipt["id"])
            if payload["_incoming_id"]:
                memory_store.mark_dm_handled(payload["_incoming_id"])
        return receipt

    def mark_convo_read(self, convo_id: str, message_id: str) -> None:
        if self.dry_run:
            return
        self.chat_xrpc(
            "chat.bsky.convo.updateRead",
            payload={"convoId": convo_id, "messageId": message_id},
            method="POST",
        )

    # --- Publishing & Likes ---
    def publish_text_post(self, text: str, langs: Optional[List[str]] = None) -> Dict[str, Any]:
        """Publishes an original text post."""
        if not self.ensure_session():
            return {}

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        record: Dict[str, Any] = {
            "$type": "app.bsky.feed.post",
            "text": text,
            "createdAt": now_iso,
            "langs": langs or self.detect_langs(text),
        }
        facets = self.build_facets(text)
        if facets:
            record["facets"] = facets

        if self.dry_run:
            print(f"[DRY-RUN] Would publish text post: \"{text}\"")
            return {"uri": "at://did:plc:simulated/app.bsky.feed.post/simulated", "cid": "sim-cid"}

        return self.xrpc_post(
            "com.atproto.repo.createRecord",
            {"repo": self.did, "collection": "app.bsky.feed.post", "record": record},
        )

    def publish_image_post(
        self,
        text: str,
        image_bytes,
        alt_text=NAME + " candid snapshot",
        langs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Publishes an image post with text. Accepts one image (bytes) or a list of up to 4 with matching alt texts."""
        images_in = [image_bytes] if isinstance(image_bytes, (bytes, bytearray)) else list(image_bytes or [])
        images_in = images_in[:4]
        if not images_in:
            return {}
        if isinstance(alt_text, str):
            alts = [alt_text] if len(images_in) == 1 else [alt_text] + [""] * (len(images_in) - 1)
        else:
            alts = [str(a) for a in (alt_text or [])]
            alts = (alts + [""] * len(images_in))[:len(images_in)]

        embeds = []
        for data, alt in zip(images_in, alts):
            raw = bytes(data)
            blob = self.upload_image_blob(raw)
            if not blob:
                print("[BlueskyClient] Blob upload failed; aborting image post without text fallback.")
                return {}
            embed_entry: Dict[str, Any] = {"alt": alt, "image": blob}
            _, w, h = self._prepare_jpeg_for_bluesky(raw)
            if w > 0 and h > 0:
                embed_entry["aspectRatio"] = {"width": w, "height": h}
            embeds.append(embed_entry)

        if not self.ensure_session():
            return {}

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        record: Dict[str, Any] = {
            "$type": "app.bsky.feed.post",
            "text": text,
            "createdAt": now_iso,
            "langs": langs or self.detect_langs(text),
            "embed": {
                "$type": "app.bsky.embed.images",
                "images": embeds,
            },
        }
        facets = self.build_facets(text)
        if facets:
            record["facets"] = facets

        if self.dry_run:
            print(f"[DRY-RUN] Would publish image post ({len(embeds)} image(s)): \"{text}\"")
            self.last_dry_run_record = record
            return {"uri": "at://did:plc:simulated/app.bsky.feed.post/simulated", "cid": "sim-cid"}

        return self.xrpc_post(
            "com.atproto.repo.createRecord",
            {"repo": self.did, "collection": "app.bsky.feed.post", "record": record},
        )

    def delete_post(self, post_uri_or_rkey: str) -> bool:
        """Deletes a post from Bluesky repository via com.atproto.repo.deleteRecord."""
        if self.dry_run:
            print(f"[DRY-RUN] Would delete post: {post_uri_or_rkey}")
            return True
        if not self.ensure_session():
            return False
        rkey = post_uri_or_rkey.rstrip("/").split("/")[-1]
        res = self.xrpc_post(
            "com.atproto.repo.deleteRecord",
            {
                "repo": self.did,
                "collection": "app.bsky.feed.post",
                "rkey": rkey,
            },
        )
        return bool(res)

    def unfollow(self, subject_did: str, follow_uri: str) -> bool:
        """Stops following an account; she may follow it again later."""
        if self.dry_run:
            print(f"[DRY-RUN] Would unfollow: {subject_did}")
            return True
        if not self.ensure_session():
            return False
        done = bool(self.xrpc_post("com.atproto.repo.deleteRecord", {
            "repo": self.did, "collection": "app.bsky.graph.follow", "rkey": follow_uri.rstrip("/").split("/")[-1]}))
        if done:
            from .delivery import forget_follow
            forget_follow(subject_did)
        return done

    def mute(self, subject_did: str) -> Dict[str, Any]:
        """Hides an account from her; nobody else sees it."""
        if not self.ensure_session():
            return {}
        return self.xrpc_post("app.bsky.graph.muteActor", {"actor": subject_did})

    def block(self, subject_did: str) -> Dict[str, Any]:
        """Blocks an account."""
        if not self.ensure_session():
            return {}
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        return self.xrpc_post("com.atproto.repo.createRecord", {
            "repo": self.did, "collection": "app.bsky.graph.block",
            "record": {"$type": "app.bsky.graph.block", "subject": subject_did, "createdAt": now_iso}})

    def publish_reply(
        self,
        reply_text: str,
        parent_uri: str,
        parent_cid: str,
        root_uri: str,
        root_cid: str,
        langs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Publishes a reply in a thread."""
        if not self.ensure_session():
            return {}

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        record: Dict[str, Any] = {
            "$type": "app.bsky.feed.post",
            "text": reply_text,
            "createdAt": now_iso,
            "langs": langs or self.detect_langs(reply_text),
            "reply": {
                "root": {"uri": root_uri, "cid": root_cid},
                "parent": {"uri": parent_uri, "cid": parent_cid},
            },
        }
        facets = self.build_facets(reply_text)
        if facets:
            record["facets"] = facets

        if self.dry_run:
            print(f"[DRY-RUN] Would publish reply: \"{reply_text}\" to {parent_uri}")
            return {"uri": "at://did:plc:simulated/app.bsky.feed.post/simulated", "cid": "sim-cid"}

        return self.xrpc_post(
            "com.atproto.repo.createRecord",
            {"repo": self.did, "collection": "app.bsky.feed.post", "record": record},
        )

    def like_post(self, uri: str, cid: str) -> Dict[str, Any]:
        """Likes a post."""
        if not self.ensure_session():
            return {}

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        record = {
            "$type": "app.bsky.feed.like",
            "subject": {"uri": uri, "cid": cid},
            "createdAt": now_iso,
        }

        if self.dry_run:
            print(f"[DRY-RUN] Would like post: {uri}")
            return {"uri": "at://did:plc:simulated/app.bsky.feed.like/simulated"}

        return self.xrpc_post(
            "com.atproto.repo.createRecord",
            {"repo": self.did, "collection": "app.bsky.feed.like", "record": record},
        )

    def resolve_handle(self, handle: str) -> Optional[str]:
        """Resolves a handle to its DID."""
        clean_handle = handle.lstrip("@").strip()
        res = self.xrpc_get("com.atproto.identity.resolveHandle", {"handle": clean_handle})
        return res.get("did")

    def repost(self, uri: str, cid: str) -> Dict[str, Any]:
        """Reposts a post on Bluesky."""
        if not self.ensure_session():
            return {}
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        record = {
            "$type": "app.bsky.feed.repost",
            "subject": {"uri": uri, "cid": cid},
            "createdAt": now_iso,
        }
        if self.dry_run:
            print(f"[DRY-RUN] Would repost: {uri}")
            return {"uri": f"at://{self.did}/app.bsky.feed.repost/simulated"}

        return self.xrpc_post(
            "com.atproto.repo.createRecord",
            {"repo": self.did, "collection": "app.bsky.feed.repost", "record": record},
        )

    def quote_post(self, text: str, target_uri: str, target_cid: str, langs: Optional[List[str]] = None) -> Dict[str, Any]:
        """Quote-posts an existing post with commentary."""
        if not self.ensure_session():
            return {}
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        record: Dict[str, Any] = {
            "$type": "app.bsky.feed.post",
            "text": text,
            "createdAt": now_iso,
            "langs": langs or self.detect_langs(text),
            "embed": {
                "$type": "app.bsky.embed.record",
                "record": {"uri": target_uri, "cid": target_cid},
            },
        }
        facets = self.build_facets(text)
        if facets:
            record["facets"] = facets

        if self.dry_run:
            print(f"[DRY-RUN] Would quote post {target_uri}: \"{text}\"")
            return {"uri": f"at://{self.did}/app.bsky.feed.post/simulated", "cid": "sim-cid"}

        return self.xrpc_post(
            "com.atproto.repo.createRecord",
            {"repo": self.did, "collection": "app.bsky.feed.post", "record": record},
        )

    def follow(self, subject_did: str) -> Dict[str, Any]:
        """Follows an account on Bluesky."""
        if not self.ensure_session():
            return {}
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        record = {
            "$type": "app.bsky.graph.follow",
            "subject": subject_did,
            "createdAt": now_iso,
        }
        if self.dry_run:
            print(f"[DRY-RUN] Would follow: {subject_did}")
            return {"uri": f"at://{self.did}/app.bsky.graph.follow/simulated"}

        return self.xrpc_post(
            "com.atproto.repo.createRecord",
            {"repo": self.did, "collection": "app.bsky.graph.follow", "record": record},
        )

    def update_profile(
        self,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
        avatar_bytes: Optional[bytes] = None,
        banner_bytes: Optional[bytes] = None,
        pinned: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Updates the actor's profile record (displayName, description, avatar, banner, pinned post; {} unpins)."""
        if not self.ensure_session():
            return {}

        existing = self.xrpc_get("com.atproto.repo.getRecord", {
            "repo": self.did,
            "collection": "app.bsky.actor.profile",
            "rkey": "self",
        })
        val = existing.get("value", {}) if isinstance(existing, dict) else {}
        if not val and not self.dry_run:
            # Writing without the current record would wipe her pictures, her bot label and everything else on it.
            print("[BlueskyClient] The current profile could not be read; nothing was changed.")
            return {}

        # Start from the full existing record so fields this method does not manage (links, labels,
        # pinned post, ...) are preserved rather than silently dropped.
        record: Dict[str, Any] = dict(val)
        record["$type"] = "app.bsky.actor.profile"
        from .own_page import labelled
        record["labels"] = labelled(val.get("labels"))
        record["displayName"] = display_name if display_name is not None else val.get("displayName", "")
        record["description"] = description if description is not None else val.get("description", "")
        if not self.dry_run and self._hold_back([record.get("displayName"), record.get("description")]):
            return {}
        if "createdAt" in val:
            record["createdAt"] = val["createdAt"]
        else:
            record["createdAt"] = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")

        if avatar_bytes:
            blob = self.upload_image_blob(avatar_bytes)
            if not blob:
                return {}
            record["avatar"] = blob
        elif "avatar" in val:
            record["avatar"] = val["avatar"]

        if banner_bytes:
            blob = self.upload_image_blob(banner_bytes)
            if not blob:
                return {}
            record["banner"] = blob
        elif "banner" in val:
            record["banner"] = val["banner"]

        if pinned:
            record["pinnedPost"] = pinned
        elif pinned is not None:
            record.pop("pinnedPost", None)

        if self.dry_run:
            print(f"[DRY-RUN] Would update profile: {record.get('displayName')} | {record.get('description')}")
            return {"uri": f"at://{self.did}/app.bsky.actor.profile/self"}

        return self.xrpc_post(
            "com.atproto.repo.putRecord",
            {
                "repo": self.did,
                "collection": "app.bsky.actor.profile",
                "rkey": "self",
                "record": record,
            },
        )
