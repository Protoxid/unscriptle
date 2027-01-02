"""What reaches him on Telegram starts with what it says, never with a bracketed label like "[operations]"."""
import pathlib
import re
import unittest
from unittest.mock import patch

from agent.notifier import notifier

_LABEL = re.compile(r"""["']\[(health|settings|private|life|web|operations|plan|bluesky|needs your judgment)\]""")


class TestNoBracketedLabels(unittest.TestCase):
    def test_no_text_for_him_is_written_with_a_bracketed_label(self):
        agent = pathlib.Path(__file__).resolve().parent.parent / "agent"
        found = [f"{p.name}:{n}" for p in sorted(agent.glob("*.py"))
                 for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if _LABEL.search(line)]
        self.assertEqual(found, [])

    def test_an_alert_is_kept_and_logged_but_never_sent_to_him(self):
        import contextlib
        import io
        with patch.object(notifier, "send_telegram_message") as send, \
             patch("agent.operator_channel.OperatorChannel.load", return_value={"alerts": {}}), \
             patch("agent.operator_channel.OperatorChannel.record") as record, \
             patch("agent.runtime.may_publish", return_value=True), \
             contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertTrue(notifier.operational_alert("model_unavailable"))
        send.assert_not_called()
        self.assertIn("Language model selection failed repeatedly", log.getvalue())
        section, _key, value = record.call_args.args
        self.assertEqual((section, value["code"]), ("alerts", "model_unavailable"))

    def test_the_same_alert_is_kept_once_a_day(self):
        from agent.context_engine import home_now
        today = home_now().date().isoformat()
        with patch.object(notifier, "send_telegram_message") as send, \
             patch("agent.operator_channel.OperatorChannel.load", return_value={"alerts": {today + ":delivery_pending": True}}), \
             patch("agent.operator_channel.OperatorChannel.record") as record:
            self.assertFalse(notifier.operational_alert("delivery_pending"))
        send.assert_not_called()
        record.assert_not_called()

    def test_a_change_in_her_life_is_not_sent_to_him(self):
        with patch.object(notifier, "send_telegram_message") as send:
            notifier.tell_life_changes([{"what": "work", "now": "a bakery"}])
        send.assert_not_called()

    def test_a_question_for_him_is_just_the_question(self):
        with patch.object(notifier, "send_telegram_message", return_value=True) as send:
            notifier.ask_operator("Should I answer this stranger?", dry_run=True)
        self.assertTrue(send.call_args.args[0].startswith("Should I answer this stranger?"))


if __name__ == "__main__":
    unittest.main()
