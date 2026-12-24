"""How she writes: no dashes, no stock phrases over and over, texts that fit his, posts that are not all built alike."""

import datetime as dt
import json
import unittest
from unittest.mock import patch

from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.habits import lengths, weather_already_told, worn_phrases
from agent.validator import validator

CHAT = {"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}


def sent(text, content_type="operator"):
    return validator.validate_outgoing_text(text, content_type=content_type, check_repetition=False)[1]


class TestDashes(unittest.TestCase):
    def test_a_dash_becomes_what_a_phone_would_have(self):
        for content_type in ("operator", "post", "reply"):
            self.assertEqual(sent("yes — morning shift tomorrow", content_type), "yes, morning shift tomorrow")
            self.assertEqual(sent("done.— home now", content_type), "done. home now")
            self.assertEqual(sent("i was going to say—", content_type), "i was going to say")

    def test_a_typed_dash_between_words_goes_too_when_she_texts_him(self):
        self.assertEqual(sent("i trust you - carry that for now"), "i trust you, carry that for now")

    def test_times_words_and_lists_keep_theirs(self):
        for text in ("9:30 - 16:30", "9:30-16:30", "art-house cinema", "it was -5 out", "- milk\n- eggs", "https://a.test/x-y"):
            self.assertEqual(sent(text), text)
        self.assertEqual(sent("from 9–16"), "from 9-16")


class TestWornPhrases(unittest.TestCase):
    def test_what_she_keeps_saying_is_found_whole(self):
        texts = ["ok. keep my phone close tonight", "I'll keep my phone close, promise", "keep my phone close and wait", "soup was good"]
        self.assertEqual(worn_phrases(texts), ["keep my phone close"])

    def test_twice_is_no_habit_and_his_own_words_are_theirs_together(self):
        texts = ["see you at eight then", "see you at eight love", "home now"]
        self.assertEqual(worn_phrases(texts), [])
        self.assertEqual(worn_phrases(["see you at eight"] * 3, his=["See you at eight!"]), [])
        # A short one built on words of his is theirs too; a longer one of her own is not.
        self.assertEqual(worn_phrases(["my little moon"] * 3, his=["night little moon"]), [])
        self.assertEqual(worn_phrases(["the little moon is up again"] * 3, his=["night little moon"]), ["the little moon is up again"])

    def test_an_emoji_in_message_after_message_counts(self):
        self.assertEqual(worn_phrases(["no 😳", "stop it 😳", "why 😳 though", "tea?"]), ["😳"])

    def test_korean_and_empty(self):
        self.assertEqual(worn_phrases(["지금 이불 속에 있어요"] * 3), ["지금 이불 속에 있어요"])
        self.assertEqual(worn_phrases([]), [])


class TestReplyPrompt(unittest.TestCase):
    def ask(self, history, directive=CHAT):
        with patch("agent.operator_channel.OperatorChannel.history", return_value=history), \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_operator_llm", return_value=("mm ok", "m")) as call:
            generator.generate_operator_reply("hey you", build_environment_context(), dict(directive))
        return call.call_args.args[0], json.loads(call.call_args.args[1])

    def turns(self, reply, inbound="hi there", n=6):
        return [{"when": "2 minutes ago", "inbound": inbound, "reply": f"{reply} {i}", "result": {}} for i in range(n)]

    def test_she_is_told_what_she_keeps_saying(self):
        system, prompt = self.ask(self.turns("still awake with the cat behind my knees"))
        self.assertIn("behind my knees", " ".join(prompt["you_keep_saying"]))
        self.assertIn("you_keep_saying", system)

    def test_she_sees_when_her_texts_are_much_longer_than_his(self):
        _, prompt = self.ask(self.turns("word " * 40))
        self.assertIn("41 words", prompt["now"])
        _, prompt = self.ask(self.turns("word " * 40, inbound="word " * 30))
        self.assertNotIn("words", prompt["now"])
        _, prompt = self.ask([])
        self.assertNotIn("you_keep_saying", prompt)

    def test_what_is_said_about_her_last_texts_reaches_the_model(self):
        """It was written into the prompt and dropped again when the chat was sent as real turns."""
        from agent.llm_transport import _as_chat
        with patch("agent.operator_channel.OperatorChannel.history", return_value=self.turns("word " * 40)), \
             patch.object(generator, "_build_private_system_prompt", return_value="SYS"), \
             patch("agent.continuity.ContinuityStore.context", return_value=[]), \
             patch.object(generator, "_call_llm", return_value=("mm ok", "m")) as call:
            generator.generate_operator_reply("hey you", build_environment_context(), dict(CHAT))
        system, message = call.call_args.args[:2]
        self.assertEqual(message, "hey you")
        self.assertIn("about 41 words", system[system.index("CONTEXT for"):])
        self.assertTrue(_as_chat("SYS", json.dumps({"message": "hey", "now": "LAST-WORD"}))[0].endswith("LAST-WORD"))

    def test_she_knows_in_ordinary_chat_that_she_can_send_photos(self):
        for directive in (CHAT, {**CHAT, "is_order": True, "action_type": "SEND_PHOTO"}):
            self.assertIn("never claim you can't", self.ask([], directive)[0])


class TestLengths(unittest.TestCase):
    def test_only_a_clear_difference_is_worth_saying(self):
        self.assertIsNone(lengths([], []))
        self.assertIsNone(lengths(["a b c"] * 5, ["a"] * 5))
        self.assertEqual(lengths(["w " * 33] * 5, ["w " * 7] * 5), (33, 7))


class TestPosts(unittest.TestCase):
    def post(self, *earlier):
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        context = build_environment_context()
        context.local_place = "Seoul"
        context.weather.description, context.weather.temperature_c = "clear sky", -7
        recent = {"posts": [{"text": t, "created_at": now} for t in earlier], "replies": [], "dms": []}
        with patch("agent.memory_store.memory_store.get_recent_context", return_value=recent), \
             patch.object(generator, "_call_llm", return_value=("", "failed")) as call:
            generator.generate_post("own_idea", context, topic_hint="the cat found the wand", post_kind="own")
        return call.call_args_list[0].args[0], call.call_args_list[0].args[1]

    def test_the_weather_is_left_out_when_she_just_wrote_about_it(self):
        self.assertIn("-7°C", self.post("tea and a film")[0])
        self.assertNotIn("-7°C", self.post("home. -5 out, kettle on")[0])

    def test_a_number_that_is_no_temperature_is_no_weather(self):
        self.assertTrue(weather_already_told(["1 degree, sunset"]))
        self.assertTrue(weather_already_told(["-1.7 out, toast in hand"]))
        self.assertTrue(weather_already_told(["밖은 3도"]))
        self.assertFalse(weather_already_told(["9-5 shift", "ordered it for 6,900 won", "film class at ten"]))

    def test_phrases_she_keeps_using_in_posts_are_named(self):
        _, asked = self.post("he sat there like a landlord again", "asleep like a landlord again", "still like a landlord again")
        self.assertIn("like a landlord again", asked.split("You keep writing")[1])


if __name__ == "__main__":
    unittest.main()
