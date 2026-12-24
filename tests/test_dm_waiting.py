"""A message still waits for her after somebody opened the chat in the app."""
import contextlib
import datetime as dt
import io
import unittest
from unittest.mock import Mock, patch

from agent.config import config
from agent.context_engine import build_environment_context
from agent.candidates import ActionType, gather_candidates, waits_for_answer
from agent.runtime import execution_mode

ME, THEM = "did:plc:me", "did:plc:sam"


def convo(convo_id="c1", unread=0, hours=1.0, sender=THEM, text="hi, are you there?"):
    sent = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)).isoformat().replace("+00:00", "Z")
    return {"id": convo_id, "unreadCount": unread,
            "members": [{"did": ME, "handle": "me.test"}, {"did": THEM, "handle": "sam.test"}],
            "lastMessage": {"id": "m-" + convo_id, "text": text, "sender": {"did": sender}, "sentAt": sent}}


class TestWaitsForAnswer(unittest.TestCase):
    def test_rule(self):
        self.assertTrue(waits_for_answer(convo(unread=1), ME, False))
        self.assertTrue(waits_for_answer(convo(unread=1, hours=500), ME, False))
        self.assertTrue(waits_for_answer(convo(), ME, False))
        self.assertFalse(waits_for_answer(convo(hours=80), ME, False))
        self.assertFalse(waits_for_answer(convo(sender=ME), ME, False))
        self.assertFalse(waits_for_answer(convo(), ME, True))
        self.assertFalse(waits_for_answer(convo(text=""), ME, False))

    def test_odd_data_never_crashes(self):
        for odd in ({}, {"id": "c"}, {"id": "c", "unreadCount": None, "lastMessage": None},
                    {"id": "c", "lastMessage": {"text": "x", "sender": None, "sentAt": 5}},
                    {"id": "c", "lastMessage": {"text": "x", "sender": {"did": THEM}, "sentAt": "soon"}}):
            self.assertFalse(waits_for_answer(odd, ME, False))

    def candidates(self, convos):
        memory = Mock()
        memory.has_replied_to_dm.return_value = False
        memory.get_user_profile.return_value = Mock(relationship="stranger", did=THEM)
        with execution_mode("offline"), patch("agent.memory_store.memory_store", memory), \
             patch("agent.bsky_client.bsky_client.did", ME), patch.object(config, "allow_dms", True), \
             contextlib.redirect_stdout(io.StringIO()):
            self.offered, _ = gather_candidates(build_environment_context(), [], convos, [])
        return [c.target_data["convo_id"] for c in self.offered]

    def test_read_but_unanswered_message_is_offered(self):
        self.assertEqual(self.candidates([convo()]), ["c1"])

    def test_old_read_message_does_not_hide_a_new_one(self):
        self.assertEqual(self.candidates([convo("old", hours=2000), convo("new")]), ["new"])

    def test_multiple_waiting_dms_are_surfaced(self):
        got = self.candidates([convo("c1", hours=2.0), convo("c2", hours=1.0), convo("c3", hours=0.5), convo("c4", hours=0.2)])
        self.assertEqual(got, ["c1", "c2", "c3"])

    def test_mind_is_shown_that_she_can_answer_and_how_long_it_waits(self):
        from agent import mind
        from agent.candidates import ActionCandidate
        waiting = convo(hours=3)
        candidate = ActionCandidate(ActionType.ANSWER_DM, "", {
            "convo_id": "c1", "handle": "sam.test", "last_message_id": "m1", "sent_at": waiting["lastMessage"]["sentAt"]})
        with execution_mode("offline"), contextlib.redirect_stdout(io.StringIO()):
            picture, refs = mind.build_picture(build_environment_context(), {}, [candidate], {}, {})
        card = picture["phone"]["messages"][0]
        self.assertEqual((card["can"], card["hours_waiting"]), (["answer_dm"], 3.0))
        self.assertEqual(refs[card["ref"]], [candidate])
        self.assertNotIn("are you there", str(picture))  # private between the two of them

    def test_candidate_carries_when_it_was_sent(self):
        waiting = convo()
        self.candidates([waiting])
        self.assertEqual(self.offered[0].target_data["sent_at"], waiting["lastMessage"]["sentAt"])

    def test_operator_order_also_finds_it(self):
        from agent.notifier import OperatorNotifier
        from agent.generator import generator
        notifier = OperatorNotifier()
        with execution_mode("offline"), patch("agent.bsky_client.bsky_client") as client, patch("agent.memory_store.memory_store") as memory, \
             patch.object(generator, "generate_dm_reply", return_value=("hey", "m")), patch.object(notifier, "report_to_operator"), \
             contextlib.redirect_stdout(io.StringIO()):
            client.did = ME
            client.list_convos.return_value = [convo()]
            client.get_convo_messages.return_value = [convo()["lastMessage"]]
            client.send_dm.return_value = {"id": "sent"}
            memory.has_replied_to_dm.return_value = False
            result = notifier._directive_answer_dm({}, None, True, True, "", {"success": False})
        self.assertTrue(result["success"])
        client.send_dm.assert_called_once_with("c1", "hey")


class TestChoosingSilence(unittest.TestCase):
    def attempt(self, status, attempts=1, model="failed"):
        from agent import runner
        from agent.candidates import DecisionOutcome
        from agent.generator import generator
        outcome = DecisionOutcome(ActionType.ANSWER_DM, "", {"convo_id": "c1", "handle": "sam.test", "profile": Mock(did=THEM), "last_message_id": "m1"}, "")
        with patch.object(runner, "memory_store") as memory, patch.object(runner, "bsky_client") as client, \
             patch.object(runner, "_log_abort"), patch.object(generator, "generate_dm_reply", return_value=("", model)), \
             patch.object(generator, "last_discussion_status", status, create=True), contextlib.redirect_stdout(io.StringIO()):
            memory.has_replied_to_dm.return_value = False
            memory.record_notification_attempt.return_value = attempts
            client.did, client.get_convo_messages.return_value = ME, [convo()["lastMessage"]]
            runner._execute_dm(outcome, None, False)
            client.send_dm.assert_not_called()
            return memory.mark_dm_handled.called

    def test_silence_she_chose_closes_the_message(self):
        self.assertTrue(self.attempt("chosen_silence"))

    def test_failed_drafts_close_it_after_two_attempts(self):
        self.assertFalse(self.attempt("review_rejected", 1))
        self.assertTrue(self.attempt("review_rejected", 2))

    def test_an_outage_never_closes_it(self):
        self.assertFalse(self.attempt("draft_unavailable", 9))
        self.assertFalse(self.attempt("review_unavailable", 9))
        self.assertFalse(self.attempt("review_rejected", 9, model="budget_exceeded"))


if __name__ == "__main__":
    unittest.main()
