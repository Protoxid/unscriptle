"""However these tests are started, they get no real keys, no network and none of her real data."""
import os
import pathlib
import socket
import tempfile
import unittest

KEYS = ("TELEGRAM_BOT_TOKEN", "BSKY_APP_PASSWORD", "OPENROUTER_API_KEY", "KIE_API_KEY")


class TestTheseTestsCannotReachOut(unittest.TestCase):
    def test_no_real_keys(self):
        from agent.config import config
        self.assertEqual(os.environ.get("ENV"), "test")
        for key in KEYS:
            self.assertEqual(os.environ.get(key, ""), "", key)
        self.assertFalse(config.telegram_bot_token)

    def test_none_of_her_real_data(self):
        from agent.config import DATA_DIR
        temporary = pathlib.Path(tempfile.gettempdir()).resolve()
        self.assertTrue(DATA_DIR.resolve().is_relative_to(temporary), "tests must use a throwaway data folder")

    def test_no_network(self):
        with self.assertRaisesRegex(RuntimeError, "Tests may not access the network"):
            socket.create_connection(("127.0.0.1", 9), timeout=1)


if __name__ == "__main__":
    unittest.main()
