"""Sending on Telegram: what certainly did not go out is sent again, what may have arrived never is."""
import contextlib
import email.message
import io
import json
import pathlib
import socket
import tempfile
import unittest
import urllib.error
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.config import config
from agent.delivery import Outbox
from agent.notifier import OperatorNotifier
from agent.runtime import execution_mode


def answer(payload):
    response = MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__.return_value = response
    return response


def refused(code, body=None):
    return urllib.error.HTTPError("https://api.telegram.org", code, "no", email.message.Message(),
                                  io.BytesIO(json.dumps(body or {"ok": False}).encode("utf-8")))


SENT = {"ok": True, "result": {"message_id": 7}}
NO_NAME = urllib.error.URLError(socket.gaierror("name resolution"))


class SendCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = pathlib.Path(folder.name) / "outbox.json"
        self.waits = []
        for patcher in (
            patch.object(config, "telegram_bot_token", "t"), patch.object(config, "telegram_chat_id", "1"),
            patch("agent.delivery.Outbox", side_effect=lambda: Outbox(self.path, persist=lambda: None)),
            patch.object(OperatorNotifier, "_log_to_outbox"),
            patch("agent.telegram_transport.time.sleep", side_effect=self.waits.append),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.notifier = OperatorNotifier()
        self.notifier.action_identity = "operator:1"

    def send(self, *outcomes, text="hello"):
        with execution_mode("live"), contextlib.redirect_stdout(io.StringIO()), \
                patch("agent.telegram_transport.urllib.request.urlopen", side_effect=list(outcomes)) as opened:
            return self.notifier.send_telegram_message(text), opened.call_count


class TestResending(SendCase):
    def test_an_unreachable_telegram_is_tried_again(self):
        self.assertEqual(self.send(NO_NAME, answer(SENT)), (True, 2))

    def test_too_many_requests_waits_as_long_as_telegram_asks(self):
        busy = refused(429, {"ok": False, "parameters": {"retry_after": 9}})
        self.assertEqual(self.send(busy, answer(SENT)), (True, 2))
        self.assertEqual(self.waits, [9])

    def test_what_never_left_is_not_held_for_review_and_goes_out_next_time(self):
        sent, _ = self.send(*[NO_NAME] * 10)
        self.assertFalse(sent)
        self.assertEqual(Outbox(self.path).pending(), {})
        self.assertEqual(self.send(answer(SENT)), (True, 1))

    def test_a_timeout_may_have_arrived_so_it_is_never_sent_twice(self):
        self.assertEqual(self.send(TimeoutError("timed out")), (False, 1))
        self.assertEqual(len(Outbox(self.path).pending()), 1)
        self.assertEqual(self.send(answer(SENT)), (False, 0))

    def test_a_server_error_may_have_arrived_too(self):
        self.assertEqual(self.send(refused(502)), (False, 1))
        self.assertEqual(len(Outbox(self.path).pending()), 1)

    def test_a_refused_message_is_known_to_be_refused(self):
        self.assertEqual(self.send(refused(400)), (False, 1))
        self.assertTrue(self.notifier.last_refused)
        self.assertEqual(Outbox(self.path).pending(), {})

    def test_a_long_wait_is_left_to_the_next_wakeup(self):
        busy = refused(429, {"ok": False, "parameters": {"retry_after": 4000}})
        self.assertEqual(self.send(busy), (False, 1))
        self.assertEqual(self.waits, [])


class TestPhotoResending(SendCase):
    def test_a_photo_that_never_left_is_not_held_for_review(self):
        import requests
        from urllib3.exceptions import MaxRetryError, NewConnectionError
        gone = requests.exceptions.ConnectionError(MaxRetryError(None, "/", NewConnectionError(None, "refused")))
        with execution_mode("live"), contextlib.redirect_stdout(io.StringIO()), patch("requests.post", side_effect=gone):
            self.assertFalse(self.notifier.send_telegram_photo(b"image"))
        self.assertEqual(Outbox(self.path).pending(), {})


class TestRecovery(SendCase):
    def test_a_message_that_never_left_does_not_hold_up_bluesky(self):
        from agent.delivery import recover_delivery
        self.send(*[NO_NAME] * 10)
        self.assertTrue(recover_delivery())


class TestRefusedReply(unittest.TestCase):
    def test_a_reply_telegram_refuses_does_not_block_his_later_messages(self):
        from agent.operator_channel import OperatorChannel
        with tempfile.TemporaryDirectory() as tmp:
            channel = OperatorChannel(pathlib.Path(tmp) / "c.json", persist=lambda: None)
            for n in ("1", "2"):
                channel.update(n, inbound="hi", reply="hey " + n, stage="prepared", ack_sent=False, directive={})
            notifier = OperatorNotifier()
            sent = []

            def bubbles(text, dry_run=None):
                notifier.last_refused = text == "hey 1"
                sent.append(text)
                return not notifier.last_refused
            queue = [{"update_id": 1, "text": "hi"}, {"update_id": 2, "text": "hi"}]
            with execution_mode("live"), patch("agent.operator_channel.OperatorChannel", return_value=channel), \
                    patch.object(notifier, "get_operator_messages", return_value=queue), \
                    patch.object(notifier, "send_telegram_bubbles", side_effect=bubbles), \
                    patch.object(notifier, "_forget_queued"), patch.object(notifier, "operational_alert"), \
                    patch("agent.continuity.learn_interaction"):
                notifier.process_operator_inbox(SimpleNamespace())
            self.assertEqual(sent, ["hey 1", "hey 2"])
            self.assertEqual(channel.load()["turns"]["2"]["stage"], "done")


class TestWhatHeSends(unittest.TestCase):
    def read(self, **content):
        from agent.memory_store import memory_store
        from agent.vault import vault
        update = {"update_id": 5, "message": {"message_id": 1, "from": {"id": 9}, "chat": {"id": 9}, **content}}
        with tempfile.TemporaryDirectory() as tmp, \
                patch("urllib.request.urlopen", return_value=answer({"ok": True, "result": [update]})), \
                patch.object(config, "telegram_bot_token", "t"), patch.object(config, "telegram_chat_id", "9"), \
                patch.object(memory_store, "get_telegram_last_update_id", return_value=0), \
                patch.object(memory_store, "set_telegram_last_update_id"), patch("agent.delivery.checkpoint"), \
                patch.object(vault, "vault_dir", pathlib.Path(tmp)), execution_mode("live"):
            return OperatorNotifier().get_operator_messages()

    def test_a_voice_message_reaches_her_as_something_she_cannot_hear(self):
        [item] = self.read(voice={"file_id": "f", "duration": 12})
        self.assertEqual(item["text"], "")
        self.assertIn("voice message", item["sent_you"])
        self.assertIn("12 seconds", item["sent_you"])

    def test_a_sticker_keeps_its_emoji(self):
        [item] = self.read(sticker={"file_id": "f", "emoji": "😂"})
        self.assertIn("😂", item["sent_you"])

    def test_telegrams_own_notices_are_not_messages(self):
        self.assertEqual(self.read(pinned_message={"message_id": 3}), [])

    def test_she_takes_it_in_but_it_is_never_his_words_for_an_order(self):
        from agent.generator import generator
        item = {"update_id": 5, "text": "", "sent_you": "[He sent you a voice message (12 seconds), which you can't listen to here.]"}
        notifier = OperatorNotifier()
        with patch.object(notifier, "get_operator_messages", return_value=[item]), \
                patch.object(notifier, "send_telegram_message", return_value=True), \
                patch.object(generator, "parse_operator_directive") as orders, \
                patch.object(generator, "generate_operator_reply", return_value=("can't listen now", "m")) as reply:
            notifier.process_operator_inbox(SimpleNamespace(), dry_run=True)
        self.assertIn("voice message", reply.call_args.args[0])
        orders.assert_not_called()


class TestOrdersThatCannotBeDone(unittest.TestCase):
    """He asked for it, so he hears that it did not happen, and why as far as that is known."""

    def order(self, method, directive=None, draft="", **client_answers):
        from agent.generator import generator
        notifier = OperatorNotifier()
        context = SimpleNamespace(date_display="2026-12-22", local_time_display="now")
        with patch.object(generator, "generate_post", return_value=(draft, "m")), \
                patch.object(generator, "determine_image_scene", return_value=""), \
                patch("agent.bsky_client.bsky_client") as client, patch.object(notifier, "report_to_operator") as report:
            client.held_back = client_answers.pop("held_back", "")
            for name, value in client_answers.items():
                getattr(client, name).return_value = value
            result = getattr(notifier, method)(directive or {}, context, False, False, "the sea", {"success": False})
        self.assertFalse(result["success"])
        report.assert_called_once()
        return report.call_args.args[1]

    def test_a_text_post_she_could_not_write(self):
        self.assertIn("could not be written", self.order("_directive_text_post"))

    def test_a_text_post_that_was_held_back(self):
        told = self.order("_directive_text_post", draft="hi", publish_text_post={}, held_back="held_name")
        self.assertIn("private", told)

    def test_a_text_post_bluesky_did_not_confirm(self):
        self.assertIn("not confirmed", self.order("_directive_text_post", draft="hi", publish_text_post={}))

    def test_an_image_post_she_could_not_write(self):
        self.assertIn("could not be written", self.order("_directive_image_post"))

    def test_an_image_post_without_a_scene(self):
        with patch("agent.privacy_guard.screen", return_value=""):
            self.assertIn("picture", self.order("_directive_image_post", draft="hi"))

    def test_a_private_photo_without_a_scene(self):
        self.assertIn("picture", self.order("_directive_private_photo"))
