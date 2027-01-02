import json
"""
tests/test_memory_store.py — Unit tests for the Persistent Memory Store.
"""

import shutil
import tempfile
import unittest
import pathlib

from agent.memory_store import MemoryStore, UserProfile


class TestMemoryStore(unittest.TestCase):
    def setUp(self):
        self.test_dir = pathlib.Path(tempfile.mkdtemp())
        self.store = MemoryStore(memory_dir=self.test_dir)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_identity_initialization(self):
        ident = self.store.get_identity()
        self.assertEqual(ident["full_name"], "Ha Mira")
        self.assertEqual(ident["native_name"], "하미라")
        self.assertIn("voice_rules", ident)
        # Blank life slate: home, past, education, work, money, family, friends all start undecided.
        for field in ("residence", "education", "past_career", "current_vocation", "financial_reality", "family", "friends"):
            self.assertEqual(ident.get(field), "")

        prompt = self.store.format_identity_prompt()
        self.assertIn("Ha Mira", prompt)
        self.assertIn("yours to decide:", prompt)
        self.assertNotIn("Earlier:", prompt)

    def test_she_is_told_her_birthday_in_every_prompt(self):
        # Asked for her birthday, she must not have to invent one: the date itself is in her identity.
        self.assertEqual(self.store.get_identity()["birthday"], "1999-03-09")
        for public in (True, False):
            self.assertIn("born 9 March 1999", self.store.format_identity_prompt(public_persona=public))

    def test_people_get_a_history_but_no_level_or_count(self):
        handle = "bookworm.bsky.social"
        for i in range(3):
            self.store.record_user_interaction(
                handle=handle, incoming_text=f"hello message {i}", outgoing_text=f"reply message {i}", interaction_type="reply")
        prof = self.store.get_user_profile(handle)
        self.assertEqual(len(prof.history), 3)
        self.assertTrue(prof.last_interaction)
        for gone in ("relationship", "interaction_count", "known_facts", "sentiment", "interaction_style"):
            self.assertFalse(hasattr(prof, gone), gone)

    def test_retired_opinions_file_is_removed(self):
        # Only retired preset tastes were ever stored there; her opinions live in continuity memory.
        old = self.store.memory_dir / "opinions_memory.json"
        old.write_text(json.dumps({"roasted_barley_tea": {
            "sentiment": "positive", "stance": "seed", "last_updated": "2026-09-01"}}), encoding="utf-8")
        MemoryStore(memory_dir=self.store.memory_dir)
        self.assertFalse(old.exists())

    def test_recent_context_tracking(self):
        self.store.record_recent_post("post one", topic="test", post_id="p1")
        self.store.record_recent_post("post two", topic="test", post_id="p2")

        ctx = self.store.get_recent_context()
        posts = ctx.get("posts", [])
        self.assertEqual(len(posts), 2)
        self.assertEqual(posts[0]["text"], "post two")
        self.assertAlmostEqual(self.store.get_hours_since_last_post(), 0.0, delta=0.1)

    def test_replied_notification_and_post_tracking(self):
        target_post = "at://did:plc:other/app.bsky.feed.post/12345"
        notif_uri = "at://did:plc:other/app.bsky.feed.post/notif_999"

        # Initially False
        self.assertFalse(self.store.has_replied_to_notification(notif_uri))
        self.assertFalse(self.store.has_replied_to_post(target_post))

        # Record reply
        self.store.record_recent_reply(
            target_handle="user.bsky.social",
            user_text="loved the class!",
            reply_text="glad you enjoyed it.",
            uri="at://did:plc:self/app.bsky.feed.post/my_reply_1",
            target_uri=target_post,
            root_uri=target_post,
            notification_uri=notif_uri,
        )

        # Now should be True
        self.assertTrue(self.store.has_replied_to_notification(notif_uri))
        self.assertTrue(self.store.has_replied_to_post(target_post))

        # Test mark_notification_handled
        another_notif = "at://did:plc:other/app.bsky.feed.post/notif_888"
        self.assertFalse(self.store.has_replied_to_notification(another_notif))
        self.store.mark_notification_handled(another_notif)
        self.assertTrue(self.store.has_replied_to_notification(another_notif))

    def test_naive_iso_timestamps_do_not_crash_recency_checks(self):
        import datetime as dt, json
        naive = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat()
        data = {
            "posts": [{"text": "hi", "created_at": naive}],
            "replies": [{"target_handle": "a.bsky.social", "created_at": naive}],
            "dms": [],
        }
        self.store.recent_context_file.write_text(json.dumps(data), encoding="utf-8")
        self.assertAlmostEqual(self.store.get_hours_since_last_post(), 0.0, delta=0.1)
        self.assertTrue(self.store.has_replied_to_author_recently("a.bsky.social", hours=1.0))

    def test_concurrent_recent_context_and_profile_updates_do_not_lose_writes(self):
        import threading
        threads = []
        for i in range(10):
            t = threading.Thread(
                target=self.store.record_recent_post,
                args=(f"post {i}", "t", f"pid_{i}"),
            )
            threads.append(t)
            t2 = threading.Thread(
                target=self.store.record_user_interaction,
                args=("shared.bsky.social", f"in {i}", f"out {i}", "reply"),
            )
            threads.append(t2)
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        posts = self.store.get_recent_context().get("posts", [])
        self.assertEqual(len({p["post_id"] for p in posts}), 10)
        prof = self.store.get_user_profile("shared.bsky.social")
        self.assertEqual(len(prof.history), 6)  # rolling cap of 6, zero JSON corruption or lost lock

    def test_telegram_outbox_append_uses_file_lock(self):
        from unittest.mock import patch
        import contextlib
        from agent import telegram_transport
        locked = []

        @contextlib.contextmanager
        def spy_lock(path):
            locked.append(pathlib.Path(path))
            yield

        notifier = telegram_transport.TelegramTransport()
        with patch.object(telegram_transport, "LOGS_DIR", self.test_dir), \
             patch.object(telegram_transport, "TELEGRAM_OUTBOX_FILE", self.test_dir / "telegram_outbox.jsonl"), \
             patch.object(telegram_transport, "file_lock", side_effect=spy_lock):
            notifier._log_to_outbox({"text": "secret", "status": "sent"})

        self.assertEqual(locked, [self.test_dir / "telegram_outbox.jsonl"])
        line = json.loads((self.test_dir / "telegram_outbox.jsonl").read_text(encoding="utf-8").strip())
        self.assertEqual(line["text"], "[private message to my human]")


if __name__ == "__main__":
    unittest.main()
