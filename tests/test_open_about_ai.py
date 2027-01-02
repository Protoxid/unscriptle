"""The account says it is an AI before the persona does anything on it."""
import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from agent import own_page
from agent.bsky_client import bsky_client


class TestOpenAboutAI(unittest.TestCase):
    def setUp(self):
        own_page.open_accounts.clear()
        self.addCleanup(own_page.open_accounts.clear)
        self.record = {"displayName": "Mira", "description": "tea and trains", "avatar": {"x": 1}}
        self.written = []

        def write(method, body):
            self.written.append(body["record"])
            self.record = body["record"]
            return {"uri": "at://x"}
        self.write = Mock(side_effect=write)
        for patcher in (patch.object(bsky_client, "did", "did:plc:me"), patch.object(bsky_client, "dry_run", False),
                        patch.object(bsky_client, "ensure_session", return_value=True), patch.object(bsky_client, "xrpc_post", self.write),
                        patch.object(bsky_client, "xrpc_get", side_effect=lambda *a, **k: {"value": dict(self.record)} if self.record else {})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return own_page.open_about_ai(bsky_client)

    def test_a_plain_account_gets_the_label_and_the_words_and_keeps_the_rest(self):
        self.assertTrue(self.check())
        self.assertEqual(self.written, [{"$type": "app.bsky.actor.profile", "displayName": "Mira", "description": "AI character. tea and trains",
                                         "avatar": {"x": 1}, "createdAt": self.written[0]["createdAt"],
                                         "labels": {"$type": "com.atproto.label.defs#selfLabels", "values": [{"val": "bot"}]}}])
        self.assertTrue(self.check())
        self.assertEqual(len(self.written), 1)

    def test_other_labels_stay_and_a_long_bio_still_fits(self):
        self.record.update(description="x" * 256, labels={"$type": "com.atproto.label.defs#selfLabels", "values": [{"val": "!no-unauthenticated"}]})
        self.assertTrue(self.check())
        self.assertEqual([v["val"] for v in self.written[0]["labels"]["values"]], ["!no-unauthenticated", "bot"])
        self.assertLessEqual(len(self.written[0]["description"]), own_page.BIO_LENGTH)
        self.assertRegex(self.written[0]["description"], own_page.AI_WORD)

    def test_an_account_that_says_so_already_is_left_alone(self):
        self.record.update(description="an AI who likes trains", labels={"values": [{"val": "bot"}]})
        self.assertTrue(self.check())
        self.write.assert_not_called()

    def test_without_a_readable_or_writable_profile_it_is_not_open(self):
        self.write.side_effect = lambda *a: {}
        self.assertFalse(self.check())
        self.record = {}
        self.assertFalse(self.check())

    def test_a_run_stays_off_bluesky_until_the_account_says_so(self):
        import inspect

        from agent import tick
        source = inspect.getsource(tick.run_tick)
        self.assertLess(source.index("open_about_ai"), source.index("recover_delivery"))


if __name__ == "__main__":
    unittest.main()
