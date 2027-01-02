"""She writes the way people talk, and old scripted material no longer sets her subjects or style."""

import datetime as dt
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent.context_engine import build_environment_context
from agent.continuity import ContinuityStore
from agent.discussion import POLICY, grounded_draft
from agent.generator import generator
from agent.memory_store import UserProfile
from agent.voice import HER_WORDS, PRIVATE_TEXTING_VOICE, VOICE


def stamp(days_ago):
    return (dt.datetime.now(dt.UTC) - dt.timedelta(days=days_ago)).isoformat()


class TestOldDraftsStayOutOfPrompts(unittest.TestCase):
    def context(self, query="", **collections):
        with tempfile.TemporaryDirectory() as tmp:
            store = ContinuityStore(pathlib.Path(tmp) / "continuity.json")
            data = store.load()
            for name, rows in collections.items():
                data[name] = {key: {"scope": "public", "subject": "self", **row} for key, row in rows.items()}
            with patch.object(store, "load", return_value=data):
                return store.context(query, subject="self")

    def test_old_own_work_is_hidden_even_when_the_topic_matches(self):
        shown = self.context(
            "pilates practice",
            drafts={"d": {"text": "OLD-DRAFT pilates practice", "status": "kept", "updated_at": "2026-11-20T00:00:00+00:00"}},
            pursuits={"p": {"title": "OLD-PURSUIT pilates", "status": "active", "updated_at": "2026-11-20T00:00:00+00:00"}},
            artifacts={"a": {"title": "OLD-ARTIFACT", "updated_at": "2026-11-20T00:00:00+00:00"}})
        self.assertNotIn("OLD-", shown)

    def test_drafts_expire_but_memories_and_commitments_do_not(self):
        with patch("agent.continuity.NOTES_FROM", "2000-01-01"):
            shown = self.context(
                drafts={"new": {"text": "NEW-DRAFT", "status": "kept", "updated_at": stamp(1)},
                        "old": {"text": "STALE-DRAFT", "status": "kept", "updated_at": stamp(30)}},
                pursuits={"p": {"title": "LONG-PURSUIT", "status": "active", "updated_at": stamp(30)}},
                memories={"m": {"text": "A-MEMORY", "updated_at": "2026-10-01T00:00:00+00:00"}},
                commitments={"c": {"topic": "A-PROMISE", "status": "open", "updated_at": "2026-10-01T00:00:00+00:00"}})
        for kept in ("NEW-DRAFT", "LONG-PURSUIT", "A-MEMORY", "A-PROMISE"):
            self.assertIn(kept, shown)
        self.assertNotIn("STALE-DRAFT", shown)


class TestNoFixedStyle(unittest.TestCase):
    def setUp(self):
        self.ctx = build_environment_context()

    def test_public_writing_is_not_told_to_be_plain(self):
        # No fixed style in public either: the line names the choices without making any of them.
        self.assertNotIn("write like you talk", VOICE.lower())
        self.assertNotIn("plain, quick", VOICE)
        self.assertNotIn("nothing composed", VOICE)
        self.assertIn("yours to choose", VOICE)

    def test_her_texts_to_him_are_not_told_to_be_plain(self):
        # "plain" and "nothing composed" pulled every Telegram model toward flat, emotionless texts.
        # How she texts is left to her: the line names the choices without making any of them.
        self.assertNotIn("plain", PRIVATE_TEXTING_VOICE.lower())
        self.assertNotIn("nothing composed", PRIVATE_TEXTING_VOICE)
        self.assertIn("yours to choose", PRIVATE_TEXTING_VOICE)

    def test_she_knows_she_is_in_a_messaging_app(self):
        self.assertIn("in a messaging app", PRIVATE_TEXTING_VOICE)

    def test_the_choice_is_left_open_without_putting_one_into_her_head(self):
        """"capitals or not" was read as a hint: every single text to him came in small letters, from the first one on."""
        for hint in ("capitals", "punctuated", "lowercase"):
            self.assertNotIn(hint, PRIVATE_TEXTING_VOICE.lower())

    def test_her_old_texts_come_back_without_added_capitals_or_closing_periods(self):
        """Shown with capitals she had not typed, every text of hers got them from then on; a period closed each one."""
        from agent.private_writing import _without_her_habits
        shown = lambda text: _without_her_habits([{"inbound": "hey. i'm back.", "reply": text}])[0]
        self.assertEqual(shown("yeah, i'm home. what about you? i am tired.")["reply"], "yeah, i'm home. what about you? i am tired")
        self.assertEqual(shown("I'm home.\n||\nIt rained. ")["reply"], "I'm home\n||\nIt rained")
        for own in ("no idea...", "wait..", "Really?", "오늘은 집에 있어", "."):  # trailing off is a tone, not a habit
            self.assertEqual(shown(own)["reply"], own)
        self.assertEqual(shown("ok.")["inbound"], "hey. i'm back.")  # his words stay his

    def test_she_sees_when_only_her_texts_all_close_with_a_period(self):
        from agent.habits import only_hers_close_with_a_period as only_hers
        neat = ["I'm home.", "It rained.\nA lot.", "Okay.", "Going to bed."]
        self.assertTrue(only_hers(neat, ["hey", "how was it?", "nice", "ok"]))
        self.assertFalse(only_hers(neat, ["Hey.", "How was it.", "Nice.", "ok"]))  # he does the same
        self.assertFalse(only_hers(neat[:2] + ["okay", "night"], ["hey", "ok", "nice"]))
        self.assertFalse(only_hers(["no idea...", "well...", "hm...", "ok..."], ["hey", "ok", "nice"]))
        self.assertFalse(only_hers(neat[:3], ["hey"]))  # too few to say anything
        self.assertFalse(only_hers(neat, []))

    def test_that_reaches_both_her_answers_and_the_texts_she_starts(self):
        def asked(reply, reply_end):
            rows = [{"when": "2 minutes ago", "inbound": "hey", "reply": f"{reply} {i}{end}", "result": {}} for i, end in enumerate(reply_end * 5)]
            with patch("agent.operator_channel.OperatorChannel.history", return_value=rows), \
                 patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
                 patch("agent.continuity.ContinuityStore.context", return_value=[]), \
                 patch.object(generator, "_call_operator_llm", return_value=("mm ok", "m")) as call:
                generator.generate_operator_reply("how was it", self.ctx, {"intent": "CHAT"})
                generator.draft_outreach(self.ctx, {"location": "home", "activity": "reading"}, "", {})
            answer, own = (json.loads(c.args[1]) for c in (call.call_args_list[0], call.call_args_list[-1]))
            return answer["now"], own["chat_turn_prompt"]

        for reply_end, told in ((".", True), ("!", False)):
            for prompt in asked("I'm home", reply_end):
                self.assertEqual("closed with a period" in prompt, told, prompt)

    def test_reply_dm_and_quote_prompts_ask_for_talk_not_analysis(self):
        profile = UserProfile(handle="a.example", did="did:plc:a")
        with patch("agent.discussion.grounded_draft", return_value=("ok", "m")) as draft:
            generator.generate_reply("a.example", "which one do you like?", None, profile, self.ctx)
            generator.generate_dm_reply([{"sender_handle": "a.example", "text": "hi"}], profile, self.ctx)
            generator.generate_quote_post("a.example", "tea or coffee?", self.ctx)
        self.assertEqual(draft.call_count, 3)
        for call in draft.call_args_list:
            for stiff in ("literary insight", "textual interpretation", "supported distinction", "Legacy relationship label",
                          "disclosure policy", "Intention:"):
                self.assertNotIn(stiff, call.args[2])

    def test_evidence_bookkeeping_is_kept_apart_from_the_wording(self):
        with patch.object(generator, "_call_llm", return_value=(None, "failed")) as call:
            grounded_draft(generator, "SYSTEM", "hello", content_type="reply")
        system = call.call_args.args[0]
        self.assertIn("the rest is bookkeeping and must not show in it", system)
        self.assertNotIn("Keep interpretations visibly interpretive", system)
        self.assertIn("verbatim quote", system)
        self.assertIn("no medical, exercise, legal, financial", system)
        self.assertIn("No personalized medical", POLICY)

    def test_the_writer_gets_short_limits_and_the_reviewer_the_full_ones(self):
        draft = '{"text":"no way","kind":"social","claims":[]}'
        with patch.object(generator, "_call_llm", side_effect=[(draft, "m"), ('{"approved":true,"issue":"none"}', "m")]) as call:
            self.assertEqual(grounded_draft(generator, "SYSTEM", "hello", content_type="reply")[0], "no way")
        write, review = call.call_args_list
        self.assertNotIn(POLICY, write.args[0])
        self.assertNotIn("character_context", write.args[1])  # it already is her instructions; sent twice it buried the conversation
        self.assertIn(POLICY, review.args[0])
        self.assertIn("never meet people from here in person", write.args[0])
        self.assertIn("arranging to meet someone in real life", review.args[0])
        self.assertIn("SYSTEM", json.loads(review.args[1])["character_context"])

    def test_what_she_decided_to_say_is_not_sent_off_to_be_reworded(self):
        profile = UserProfile("a.example", did="did:plc:a")
        with patch("agent.discussion.grounded_draft", return_value=("ok", "m")) as draft:
            generator.generate_reply("a.example", "are you going back?", None, profile, self.ctx, idea="yes, out of spite")
            generator.generate_quote_post("a.example", "tea or coffee?", self.ctx, idea="yes, out of spite")
        with patch("agent.discussion.casual_draft", return_value=("ok", "m")) as own:
            generator.generate_post("share_ordinary_thought", self.ctx, topic_hint="yes, out of spite", post_kind="own")
            generator.generate_post("share_ordinary_thought", self.ctx, topic_hint="버스를 놓쳤다", post_kind="own")
        for call in draft.call_args_list:
            self.assertIn("yes, out of spite\n" + HER_WORDS, call.args[2])
        with patch("agent.discussion.casual_draft", return_value=("ok", "m")) as ordered:
            generator.generate_post("share_ordinary_thought", self.ctx, topic_hint="hello from the rain", post_kind="ordered")
        self.assertIn("hello from the rain\n" + HER_WORDS, ordered.call_args.args[2])  # his order's words are kept
        # Her own post is written from her idea, like a message on her phone, not copied from the planning step.
        self.assertIn("yes, out of spite", own.call_args_list[0].args[2])
        self.assertNotIn(HER_WORDS, own.call_args_list[0].args[2])
        self.assertNotIn(self.ctx.weather.summary(), own.call_args_list[0].args[2])  # the weather is in her context once
        # ASCII impulse does not force English lock-in; Korean impulse keeps Korean.
        self.assertNotIn("Write in English.", own.call_args_list[0].args[2])
        self.assertIn("Write in Korean.", own.call_args_list[1].args[2])

    def test_base_public_system_prompt_has_no_raw_vs_json_conflict(self):
        sys_prompt = generator._build_system_prompt(self.ctx)
        self.assertNotIn("Output ONLY the raw post or reply text", sys_prompt)


class TestPublicPersonality(unittest.TestCase):
    def test_it_reaches_public_writing_only_and_never_mixes_with_the_private_one(self):
        ctx = build_environment_context()
        texts = {"public_personality": "PUBLIC-MARKER", "personality": "PRIVATE-MARKER", "private_persona": "PERSONA-MARKER"}
        with patch("agent.private_prompts._load", return_value=texts):
            public, private = generator._build_system_prompt(ctx), generator._build_private_system_prompt(ctx)
        self.assertIn("PUBLIC-MARKER", public)
        self.assertNotIn("PRIVATE-MARKER", public)
        self.assertNotIn("PERSONA-MARKER", public)
        self.assertNotIn("PUBLIC-MARKER", private)

    def test_key_is_loaded_from_the_secret(self):
        from agent import private_prompts
        private_prompts.reload()
        try:
            with patch.dict("os.environ", {"PRIVATE_PROMPTS": json.dumps({"public_personality": " x "})}):
                self.assertEqual(private_prompts.private_prompt("public_personality", ""), "x")
        finally:
            private_prompts.reload()


if __name__ == "__main__":
    unittest.main()


class TestOwnPostIsWrittenLikeTexting(unittest.TestCase):
    def test_a_single_post_is_framed_as_posting_from_her_phone_without_a_length_number(self):
        from unittest.mock import Mock

        from agent.discussion import casual_draft
        from agent.voice import OWN_POST_VOICE
        gen = Mock()
        gen._call_llm.side_effect = [("missed the bus again", "mock"), (json.dumps({"approved": True, "issue": "none"}), "mock")]
        with patch("agent.validator.validator.validate_outgoing_text", return_value=(True, "missed the bus again", "")):
            casual_draft(gen, "SYS", "moment")
        system = gen._call_llm.call_args_list[0].args[0]
        self.assertIn("from your phone", OWN_POST_VOICE)
        self.assertIn(OWN_POST_VOICE, system)
        self.assertNotIn("300", system)


class TestThePlannerHandsOverAnIdea(unittest.TestCase):
    def test_a_post_idea_is_rough_and_its_wording_comes_later(self):
        from agent import mind
        self.assertIn("written afterwards", mind.ACTION_RULES)
        self.assertNotIn("under 400 characters. post", mind.ACTION_RULES)
        self.assertIn("exact words", mind.ORDER)  # a post he dictates keeps his words
