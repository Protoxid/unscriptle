"""She talks on Bluesky the way people do: no form for small talk, one more try after a refusal, and her own time for telling him things."""

import datetime as dt
import io
import contextlib
import json
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch

from agent.config import config
from agent.context_engine import build_environment_context
from agent.discussion import casual_draft, grounded_draft
from agent.generator import ContentGenerator, generator
from agent.memory_store import UserProfile
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode

OK = '{"approved":true,"issue":"none"}'
SOURCE = {"id": "source1", "url": "https://www.unicode.org/faq/korean.html", "text": "Hangul syllables consist of jamo letters.",
          "partial": False, "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat()}
UTC = dt.timezone.utc


def refused(issue, why="too much like a doctor"):
    return json.dumps({"approved": False, "issue": issue, "why": why})


class TestSmallTalk(unittest.TestCase):
    def talk(self, *answers, sources=(), **kwargs):
        self.gen = ContentGenerator()
        with patch("agent.discussion.source_packet", return_value=list(sources)), patch("agent.discussion.ReferenceLibrary") as self.library, \
             patch.object(self.gen, "_call_llm", side_effect=[(a, "m") for a in answers]) as self.call:
            return grounded_draft(self.gen, "SYSTEM", "hello", content_type=kwargs.pop("content_type", "reply"), plain=True, **kwargs)[0]

    def test_a_reply_is_written_as_plain_text_and_still_reviewed(self):
        self.assertEqual(self.talk("haha same", OK), "haha same")
        write, review = self.call.call_args_list
        self.assertNotIn("claims", write.args[0])
        self.assertIn("Independently review", review.args[0])
        self.assertEqual(json.loads(review.args[1])["draft"]["text"], "haha same")

    def test_she_can_still_say_nothing(self):
        self.assertEqual(self.talk("SKIP"), "")
        self.assertEqual(self.gen.last_discussion_status, "chosen_silence")
        self.assertEqual(self.call.call_count, 1)

    def test_a_refused_reply_gets_one_more_try_with_the_reason(self):
        self.assertEqual(self.talk("take some ibuprofen", refused("advice"), "ugh, that sounds rough", OK), "ugh, that sounds rough")
        again = self.call.call_args_list[2]
        self.assertIn("too much like a doctor", again.args[1])
        self.assertIn("take some ibuprofen", again.args[1])
        self.assertNotIn("claims", again.args[0])

    def test_twice_refused_is_not_sent(self):
        self.assertEqual(self.talk("one", refused("advice"), "two", refused("advice")), "")
        self.assertEqual(self.gen.last_discussion_status, "review_rejected")
        self.assertEqual(self.call.call_count, 4)

    def test_no_review_means_no_reply_and_no_second_try(self):
        self.assertEqual(self.talk("haha same", None), "")
        self.assertEqual(self.call.call_count, 2)

    def test_an_outside_fact_goes_through_the_evidence_form(self):
        form = json.dumps({"text": "syllables are built from jamo", "kind": "knowledge",
                           "claims": [{"claim": "Hangul uses jamo", "source_id": "source1", "quote": SOURCE["text"]}]})
        self.assertEqual(self.talk("syllables are built from jamo", refused("unsupported"), form, OK, sources=[SOURCE]),
                         "syllables are built from jamo")
        self.assertIn("claims", self.call.call_args_list[2].args[0])
        self.library.return_value.remember.assert_called_once()

    def test_a_link_is_never_sent_without_the_form(self):
        text = "read this " + SOURCE["url"]
        form = json.dumps({"text": text, "kind": "social", "claims": []})
        self.assertEqual(self.talk(text, form, OK, sources=[SOURCE]), text)
        self.assertIn("claims", self.call.call_args_list[1].args[0])
        self.assertEqual(self.talk("see https://invented.example/x", "see https://invented.example/x"), "")

    def test_private_messages_stay_private_in_every_call(self):
        self.talk("one", refused("advice"), "two", OK, content_type="dm", private=True)
        self.assertTrue(all(c.kwargs.get("private") for c in self.call.call_args_list))

    def test_her_own_post_gets_one_more_try_too(self):
        gen = ContentGenerator()
        with patch.object(gen, "_call_llm", side_effect=[("one", "m"), (refused("private", "names her operator"), "m"), ("two", "m"), (OK, "m")]) as call:
            self.assertEqual(casual_draft(gen, "SYSTEM", "idea")[0], "two")
        self.assertIn("names her operator", call.call_args_list[2].args[1])


class TestOneVoice(unittest.TestCase):
    def test_posts_and_replies_come_from_the_same_writer_unless_he_chose_another(self):
        context, profile = build_environment_context(), UserProfile("a.example", did="did:plc:a")
        for chosen, used in (("", config.post_text_model), ("his/choice", "his/choice")):
            with patch.object(config, "reply_text_model", chosen), patch("agent.discussion.grounded_draft", return_value=("ok", "m")) as draft:
                generator.generate_reply("a.example", "tea?", None, profile, context)
                generator.generate_quote_post("a.example", "tea?", context)
                generator.generate_dm_reply([{"sender_handle": "a.example", "text": "tea?"}], profile, context)
            for call in draft.call_args_list:
                self.assertTrue(call.kwargs["plain"])
            self.assertEqual([c.kwargs["model"] for c in draft.call_args_list], [used] * 3)


class TestLikes(unittest.TestCase):
    def reply_to_feed(self, liked_today=0, cap=0, **target):
        from agent import runner, social_actions  # noqa: F401 - runner first, the way the app loads them
        from agent.candidates import ActionType, DecisionOutcome
        post = {"uri": "at://them/1", "cid": "c", "author": {"handle": "a.example"}, "record": {"text": "hi"}}
        bsky, memory = Mock(), Mock()
        bsky.can_reply_to_thread.return_value = (True, "")
        bsky.publish_reply.return_value, bsky.like_post.return_value = {"uri": "at://me/1"}, {"uri": "at://me/like"}
        memory.has_replied_to_post.return_value = False
        memory.get_activity_counts_today.return_value = (0, 0, 0, liked_today)
        memory.get_recent_context.return_value = {"likes": []}
        with patch.object(social_actions, "bsky_client", bsky), patch.object(social_actions, "memory_store", memory), \
             patch.object(social_actions.generator, "generate_reply", return_value=("hey", "m")), \
             patch.object(social_actions, "_held_back", return_value=False), patch.object(social_actions, "_record_life"), \
             patch("agent.continuity.learn_interaction"), patch.object(config, "allow_likes", True), \
             patch.object(config, "wakeup_max_likes_per_day", cap), contextlib.redirect_stdout(io.StringIO()):
            social_actions._execute_browse_reply(
                DecisionOutcome(ActionType.BROWSE_AND_REPLY, "", {"post": post, **target}, ""), build_environment_context(), False)
        return bsky.like_post.call_count

    def test_she_likes_the_post_she_answers_only_when_she_wants_to(self):
        self.assertEqual(self.reply_to_feed(like_target=True), 1)
        self.assertEqual(self.reply_to_feed(like_target=False), 0)
        self.assertEqual(self.reply_to_feed(), 0)

    def test_a_like_that_comes_with_a_reply_counts_toward_the_limit(self):
        self.assertEqual(self.reply_to_feed(like_target=True, liked_today=3, cap=3), 0)
        self.assertEqual(self.reply_to_feed(like_target=True, liked_today=2, cap=3), 1)


class TestHerOwnTimeForHim(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.channel = OperatorChannel(pathlib.Path(folder.name) / "operator_channel.json", persist=lambda: None)
        patcher = patch("agent.operator_channel.OperatorChannel", side_effect=lambda *a, **k: self.channel)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.notifier, self.context = OperatorNotifier(), build_environment_context()

    def at(self, hours):
        return (dt.datetime.now(UTC) - dt.timedelta(hours=hours)).isoformat()

    def she_wrote(self, hours, key, date="2020-01-01"):
        self.channel.record("outreach", key, {"sent": True, "sent_at": self.at(hours), "date": date, "message": "x"})

    def he_wrote(self, hours, key):
        self.channel.update(key, inbound="hi", reply="hey", ack_sent=True, stage="done", created_at=self.at(hours))

    def felt(self):
        with execution_mode("live"), patch.object(config, "dry_run", False), patch("agent.runtime.may_publish", return_value=True), \
             patch.object(generator, "appraise_moment", return_value=[]) as felt:
            self.notifier.appraise_silence(self.context)
        return felt.called

    def test_no_report_at_a_fixed_hour(self):
        self.assertFalse(hasattr(self.notifier, "check_and_send_evening_summary"))

    def test_his_wish_to_hear_about_her_day_is_there_until_she_wrote_today(self):
        from agent.context_engine import home_now
        wish = "he_would_like_to_hear_about_your_day"
        self.assertTrue(self.notifier.bond_facts()[wish])
        self.she_wrote(1, "o", date=home_now().date().isoformat())
        self.assertNotIn(wish, self.notifier.bond_facts())
        for mode in ("meaningful", "off"):
            self.channel.setting(mode)
            self.channel.record("outreach", "o", {})
            self.assertNotIn(wish, self.notifier.bond_facts())

    def test_what_she_did_today_is_at_hand_when_she_tells_him(self):
        day = {"posts": [{"text": "POST-MARKER"}], "replies": []}
        with patch.object(generator, "_call_operator_llm", return_value=("SKIP", "m")) as call, \
             patch("agent.memory_store.memory_store.get_daily_activity_summary", return_value=day):
            generator.draft_outreach(self.context, {}, "", {"he_would_like_to_hear_about_your_day": True})
            self.assertIn("POST-MARKER", call.call_args.args[1])
            generator.draft_outreach(self.context, {}, "", {})
            self.assertNotIn("POST-MARKER", call.call_args.args[1])

    def test_silence_is_noticed_when_it_is_longer_than_he_usually_takes(self):
        for day in (3, 4, 5):  # he usually answers her within the hour
            self.she_wrote(day * 24, f"o{day}")
            self.he_wrote(day * 24 - 1, f"t{day}")
        self.she_wrote(0.5, "now")
        self.assertFalse(self.felt())
        self.she_wrote(2, "now")
        self.assertTrue(self.felt())

    def test_the_time_she_set_herself_comes_first(self):
        self.she_wrote(9, "now")
        self.channel.notice_him("tired", 60)
        self.assertFalse(self.felt())
        with patch.object(self.channel, "look_for_him_at", return_value=dt.datetime.now(UTC) - dt.timedelta(minutes=1)):
            self.assertTrue(self.felt())


if __name__ == "__main__":
    unittest.main()
