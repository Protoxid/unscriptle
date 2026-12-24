"""She runs her own Bluesky page: profile, pinned post, deletions and whom she follows, mutes or blocks."""

import contextlib
import io
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from agent import mind, own_page
from agent.bsky_client import BlueskyClient
from agent.candidates import ActionCandidate, ActionType
from agent.runtime import execution_mode


ME = "did:plc:me"
PROFILE = {"$type": "app.bsky.actor.profile", "displayName": "Mira", "description": "AI character", "createdAt": "2026-09-05T15:15:14Z",
           "avatar": {"ref": "old"}, "labels": {"$type": "com.atproto.label.defs#selfLabels", "values": [{"val": "bot"}]}, "pinnedPost": {"uri": "at://x", "cid": "c"}}
OWN = f"at://{ME}/app.bsky.feed.post/3abc"


def chosen(*actions, refs=None, limits=None):
    return mind.valid_actions({"actions": list(actions)}, refs or {}, limits or {"can_photo": True}, {})


class TestChoices(unittest.TestCase):
    def setUp(self):
        author = {"did": "did:plc:them", "handle": "them.example", "viewer": {"following": f"at://{ME}/app.bsky.graph.follow/3f"}}
        self.refs = {"own1": [{"uri": OWN, "text": "old words"}], "w1": [{"url": "https://example.org"}],
                     "p1": [ActionCandidate(ActionType.BROWSE_AND_LIKE, "", {"post": {"uri": "at://them/app.bsky.feed.post/1", "author": author}})],
                     "p2": [ActionCandidate(ActionType.BROWSE_AND_LIKE, "", {"post": {"uri": "at://other/1", "author": {"did": "did:plc:other"}}})]}

    def test_the_bio_always_says_she_is_an_ai(self):
        self.assertEqual(chosen({"type": "edit_profile", "bio": "rain and books"})[0]["page"]["bio"], "AI character. rain and books")
        for bio in ("an AI who likes rain", "인공지능, 비 좋아함", "AI 캐릭터"):
            self.assertEqual(chosen({"type": "edit_profile", "bio": bio})[0]["page"]["bio"], bio)
        self.assertTrue(chosen({"type": "edit_profile", "bio": "said it, aiming high"})[0]["page"]["bio"].startswith("AI character."))

    def test_unusable_profile_changes_are_dropped(self):
        for fields in ({}, {"bio": " "}, {"name": "x" * 65}, {"bio": "AI " + "x" * 256}, {"bio": "AI https://example.org"}, {"name": 5}):
            self.assertEqual(chosen({"type": "edit_profile", **fields}), [], fields)
        self.assertEqual(chosen({"type": "edit_profile", "picture": "a quiet selfie by the window"}, limits={"can_photo": False}), [])

    def test_only_her_own_posts_can_be_deleted_or_pinned(self):
        for kind in ("delete", "pin"):
            self.assertEqual(chosen({"type": kind, "ref": "own1"}, refs=self.refs)[0]["page"]["uri"], OWN)
            for ref in ("p1", "w1", "nothing", None):
                self.assertEqual(chosen({"type": kind, "ref": ref}, refs=self.refs), [], ref)

    def test_people(self):
        for kind in ("unfollow", "mute", "block"):
            self.assertEqual(chosen({"type": kind, "ref": "p1"}, refs=self.refs)[0]["page"]["did"], "did:plc:them")
        self.assertEqual(chosen({"type": "unfollow", "ref": "p2"}, refs=self.refs), [])
        self.assertEqual(chosen({"type": "block", "ref": "own1"}, {"type": "mute", "ref": "w1"}, refs=self.refs), [])

    def test_profile_text_is_part_of_the_privacy_review(self):
        self.assertEqual(mind._wants_to_say({"actions": [{"type": "edit_profile", "bio": "B", "picture": "P"}, {"type": "like"}]}), ["B", "P"])

    def test_page_picture(self):
        refs = {}
        shown = own_page.show({"profile": PROFILE, "older": [{"uri": OWN, "value": {"text": "hello", "createdAt": "2026-10-01T00:00:00Z"}}],
                               "follows": [{"did": "did:plc:them", "handle": "them.example", "viewer": {"following": "at://f"}}]}, refs)
        self.assertEqual((shown["name"], shown["has_pinned_post"], shown["some_older_posts"][0]["date"]), ("Mira", True, "2026-10-01"))
        self.assertEqual(chosen({"type": "delete", "ref": "old1"}, {"type": "unfollow", "ref": "f1"}, refs=refs)[1]["page"]["did"], "did:plc:them")
        self.assertEqual(own_page.show({}, {}), {})

    def test_reading_the_page_starts_at_an_earlier_day(self):
        client = Mock(did=ME)
        client.xrpc_get.side_effect = lambda endpoint, params: {
            "com.atproto.repo.getRecord": {"value": PROFILE}, "com.atproto.repo.listRecords": {"records": [{"uri": OWN}] * 9},
            "app.bsky.graph.getFollows": {"follows": [{"did": "d"}] * 30}}[endpoint]
        page = own_page.look(client)
        self.assertEqual((len(page["older"]), len(page["follows"])), (own_page.OLDER_POSTS, own_page.FOLLOWED))
        self.assertEqual(len(client.xrpc_get.call_args_list[1].args[1]["cursor"]), 13)


class TestOnBluesky(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.client = BlueskyClient()
        self.client.did, self.client.jwt = ME, "j"
        for item in (patch("agent.vault.vault.vault_dir", self.dir), patch("agent.delivery.checkpoint"), patch("agent.runtime.may_publish", return_value=True),
                     patch.object(self.client, "dry_run", False), patch.object(self.client, "_hold_back", return_value=False),
                     execution_mode("live"), contextlib.redirect_stdout(io.StringIO())):
            item.__enter__()
            self.addCleanup(item.__exit__, None, None, None)
        self.record = self.enterPatch(patch.object(self.client, "xrpc_get", return_value={"value": dict(PROFILE), "cid": "cid1"}))
        self.raw = self.enterPatch(patch.object(self.client, "_xrpc_post_raw", return_value={"uri": "at://done"}))

    def enterPatch(self, item):
        self.addCleanup(item.stop)
        return item.start()

    def do(self, kind, **page):
        return own_page.carry_out(kind, page, self.client, SimpleNamespace())

    def sent(self):
        return self.raw.call_args.args[1]["record"]

    def test_a_new_bio_keeps_everything_else(self):
        self.assertTrue(self.do("edit_profile", bio="an AI by the sea"))
        self.assertEqual(self.sent(), {**PROFILE, "description": "an AI by the sea"})

    def test_an_unreadable_profile_is_never_overwritten(self):
        self.record.return_value = {}
        for kind, page in (("edit_profile", {"bio": "AI"}), ("unpin", {}), ("pin", {"uri": OWN})):
            self.assertFalse(self.do(kind, **page))
        self.raw.assert_not_called()

    def test_pin_and_unpin(self):
        self.assertTrue(self.do("pin", uri=OWN))
        self.assertEqual(self.sent()["pinnedPost"], {"uri": OWN, "cid": "cid1"})
        self.assertTrue(self.do("unpin"))
        self.assertNotIn("pinnedPost", self.sent())
        self.assertIn("labels", self.sent())

    def test_a_new_picture_is_square_and_a_failed_one_changes_nothing(self):
        raw = io.BytesIO()
        Image.new("RGB", (300, 400)).save(raw, format="PNG")
        with patch("agent.social_actions._generate_reviewed_photo", return_value=(raw.getvalue(), "", "approved")) as photo, \
             patch.object(self.client, "upload_image_blob", return_value={"ref": "new"}) as upload:
            self.assertTrue(self.do("edit_profile", picture="a selfie by the window"))
            self.assertEqual(photo.call_args.kwargs["aspect"], "1:1")
            self.assertEqual(Image.open(io.BytesIO(upload.call_args.args[0])).size, (300, 300))
            self.assertEqual(self.sent()["avatar"], {"ref": "new"})
            self.raw.reset_mock()
            upload.return_value = None
            self.assertFalse(self.do("edit_profile", banner="the river at dusk"))
            self.assertEqual(photo.call_args.kwargs["aspect"], "16:9")
            self.assertEqual(Image.open(io.BytesIO(upload.call_args.args[0])).size, (300, 100))
            photo.return_value = (None, "", "image_review_rejected")
            self.assertFalse(self.do("edit_profile", name="Mira", picture="a selfie by the window"))
        self.raw.assert_not_called()

    def test_delete_is_remembered_only_when_confirmed(self):
        with patch("agent.memory_store.memory_store") as memory:
            self.raw.return_value = {}
            self.assertFalse(self.do("delete", uri=OWN))
            memory.mark_deleted.assert_not_called()
            self.raw.return_value = {"commit": {}}
            self.assertTrue(self.do("delete", uri=OWN))
            memory.mark_deleted.assert_called_once_with(OWN)
        self.assertEqual(self.raw.call_args.args, ("com.atproto.repo.deleteRecord", {"repo": ME, "collection": "app.bsky.feed.post", "rkey": "3abc"}))

    def test_after_unfollowing_she_can_follow_again(self):
        self.client.follow("did:plc:them")
        self.client.follow("did:plc:them")
        self.assertEqual(self.raw.call_count, 1)
        self.assertTrue(self.do("unfollow", did="did:plc:them", following=f"at://{ME}/app.bsky.graph.follow/3f"))
        self.assertEqual(self.raw.call_args.args[1]["rkey"], "3f")
        self.client.follow("did:plc:them")
        self.assertEqual(self.raw.call_count, 3)

    def test_mute_and_block(self):
        self.assertTrue(self.do("mute", did="did:plc:them"))
        self.assertEqual(self.raw.call_args.args, ("app.bsky.graph.muteActor", {"actor": "did:plc:them"}))
        self.assertTrue(self.do("block", did="did:plc:them"))
        self.assertEqual(self.sent()["subject"], "did:plc:them")


class TestRemembering(unittest.TestCase):
    def test_a_deleted_post_is_marked_and_still_counts(self):
        from agent.memory_store import MemoryStore
        with tempfile.TemporaryDirectory() as folder:
            store = MemoryStore(memory_dir=pathlib.Path(folder))
            store.record_recent_post("words", "own", OWN)
            before = store.get_activity_counts_today()
            store.mark_deleted(OWN)
            self.assertTrue(store.get_recent_context()["posts"][0]["deleted"])
            self.assertEqual(store.get_activity_counts_today(), before)


if __name__ == "__main__":
    unittest.main()
