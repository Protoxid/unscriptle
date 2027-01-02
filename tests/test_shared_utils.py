"""Unit tests for shared agent/net_utils.py and agent/media_utils.py helpers."""
from __future__ import annotations

import errno
import io
import socket
import unittest
import urllib.error

from PIL import Image

from agent import bsky_transport, comfy_engine, config, llm_transport, telegram_transport
from agent.bsky_content import BskyContent
from agent.media_utils import compress_jpeg_to_limit
from agent.net_utils import is_connection_refused, is_pre_connect_error


def _make_noisy_png(width: int = 800, height: int = 800) -> bytes:
    """Create a high-entropy PNG that compresses poorly so JPEG loops must work."""
    import random

    rng = random.Random(42)
    raw = bytes(rng.randrange(256) for _ in range(width * height * 3))
    img = Image.frombytes("RGB", (width, height), raw)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestNetUtils(unittest.TestCase):
    def test_is_connection_refused_direct_and_wrapped(self):
        refused = ConnectionRefusedError("refused")
        self.assertTrue(is_connection_refused(refused))
        self.assertTrue(is_connection_refused(urllib.error.URLError(refused)))
        self.assertFalse(is_connection_refused(TimeoutError("timed out")))
        self.assertFalse(is_connection_refused(urllib.error.URLError(TimeoutError("timed out"))))

    def test_is_pre_connect_error_stdlib_cases(self):
        self.assertTrue(is_pre_connect_error(socket.gaierror("dns failed")))
        self.assertTrue(is_pre_connect_error(ConnectionRefusedError("refused")))
        self.assertTrue(is_pre_connect_error(urllib.error.URLError(socket.gaierror("dns"))))
        self.assertTrue(is_pre_connect_error(urllib.error.URLError(ConnectionRefusedError("refused"))))
        self.assertTrue(is_pre_connect_error(OSError(errno.ENETUNREACH, "network unreachable")))
        self.assertTrue(is_pre_connect_error(urllib.error.URLError(OSError(errno.EHOSTUNREACH, "host unreachable"))))

    def test_is_pre_connect_error_rejects_ambiguous_errors(self):
        self.assertFalse(is_pre_connect_error(TimeoutError("timed out")))
        self.assertFalse(is_pre_connect_error(urllib.error.URLError(TimeoutError("timed out"))))
        self.assertFalse(is_pre_connect_error(ConnectionResetError("reset")))
        self.assertFalse(is_pre_connect_error(OSError(errno.EPIPE, "broken pipe")))
        self.assertFalse(is_pre_connect_error(RuntimeError("unexpected")))

    def test_is_pre_connect_error_requests_urllib3(self):
        import requests
        from urllib3.exceptions import MaxRetryError, NameResolutionError, NewConnectionError, ReadTimeoutError

        pool = None
        new_conn = NewConnectionError(pool, "no route")
        name_err = NameResolutionError("example.invalid", None, socket.gaierror("no dns"))
        read_to = ReadTimeoutError(pool, "http://example.invalid", "timed out")

        self.assertTrue(is_pre_connect_error(requests.exceptions.ConnectionError(MaxRetryError(pool, "/", new_conn))))
        self.assertTrue(is_pre_connect_error(requests.exceptions.ConnectionError(MaxRetryError(pool, "/", name_err))))
        self.assertFalse(is_pre_connect_error(requests.exceptions.ConnectionError(MaxRetryError(pool, "/", read_to))))
        self.assertFalse(is_pre_connect_error(requests.exceptions.ConnectionError("plain message")))

    def test_transports_delegate_to_shared_helpers(self):
        refused = urllib.error.URLError(ConnectionRefusedError("refused"))
        timeout = urllib.error.URLError(TimeoutError("timed out"))

        self.assertTrue(llm_transport._never_left(refused))
        self.assertFalse(llm_transport._never_left(timeout))
        self.assertTrue(bsky_transport.BskyTransport._is_pre_connect(refused))
        self.assertFalse(bsky_transport.BskyTransport._is_pre_connect(timeout))
        self.assertTrue(telegram_transport._never_left(refused))
        self.assertFalse(telegram_transport._never_left(timeout))
        self.assertTrue(comfy_engine._is_conn_refused(refused))
        self.assertFalse(comfy_engine._is_conn_refused(socket.gaierror("dns")))


class TestMediaUtils(unittest.TestCase):
    def test_compress_jpeg_to_limit_recompresses_and_downscales(self):
        raw = _make_noisy_png(800, 800)
        data, w, h = compress_jpeg_to_limit(raw, 40_000, initial_quality=90, min_quality=50, min_side=160)
        self.assertIsNotNone(data)
        self.assertLessEqual(len(data), 40_000)
        self.assertTrue(data.startswith(b"\xff\xd8"))
        self.assertGreaterEqual(min(w, h), 160)
        self.assertLessEqual(w, 800)

    def test_compress_jpeg_to_limit_invalid_bytes_calls_error_hook(self):
        seen = []
        data, w, h = compress_jpeg_to_limit(b"not an image", 10_000, on_decode_error=seen.append)
        self.assertIsNone(data)
        self.assertEqual((w, h), (0, 0))
        self.assertEqual(len(seen), 1)

    def test_compress_jpeg_to_limit_returns_none_when_over_hard_limit(self):
        raw = _make_noisy_png(400, 400)
        data, w, h = compress_jpeg_to_limit(raw, 100, hard_limit_bytes=100, initial_quality=55, min_quality=50, min_side=320)
        self.assertIsNone(data)
        self.assertEqual((w, h), (0, 0))

    def test_bsky_and_telegram_wrappers_match_contract(self):
        raw = _make_noisy_png(600, 600)
        bsky_data, bw, bh = BskyContent._prepare_jpeg_for_bluesky(raw, target_bytes=50_000)
        self.assertIsNotNone(bsky_data)
        self.assertLessEqual(len(bsky_data), 50_000)
        self.assertGreater(bw, 0)
        self.assertGreater(bh, 0)

        tg_data = telegram_transport.TelegramTransport._prepare_jpeg_for_telegram(raw, max_bytes=150_000)
        self.assertIsNotNone(tg_data)
        self.assertLessEqual(len(tg_data), 150_000)
        self.assertIsNone(telegram_transport.TelegramTransport._prepare_jpeg_for_telegram(b"broken"))


class TestConfigInit(unittest.TestCase):
    def test_init_environment_is_idempotent(self):
        from unittest.mock import patch

        prev = config._ENV_INITIALIZED
        try:
            config._ENV_INITIALIZED = False
            with patch.object(config.safe_http, "install") as mock_install, patch.object(config, "_load_env_files") as mock_load:
                config.init_environment()
                config.init_environment()
                self.assertEqual(mock_install.call_count, 1)
                self.assertEqual(mock_load.call_count, 1)
                config.init_environment(force=True)
                self.assertEqual(mock_install.call_count, 2)
                self.assertEqual(mock_load.call_count, 2)
        finally:
            config._ENV_INITIALIZED = prev


if __name__ == "__main__":
    unittest.main()
