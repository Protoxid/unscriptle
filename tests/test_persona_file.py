"""One folder says who the persona is; prompts take their pronouns and languages from it."""
import datetime as dt
import json
import pathlib
import tempfile
import unittest

from agent import languages, persona

GOOD = {"full_name": "Noa Berg", "given_name": "Noa", "native_name": "", "pronouns": "he/him", "handle": "noa.bsky.social",
        "birthday": "1990-05-02", "languages": ["en", "de"], "home_timezone": "Europe/Berlin",
        "operator": {"pronouns": "she/her", "language": "German", "timezone": "Europe/Berlin"}}
TODAY = dt.date(2026, 6, 1)


class TestPersonaFile(unittest.TestCase):
    def folder(self, data):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        (pathlib.Path(holder.name) / "persona.json").write_text(json.dumps(data), encoding="utf-8")
        return pathlib.Path(holder.name)

    def test_missing_fields_get_neutral_values(self):
        read = persona.read(self.folder({"full_name": "Noa Berg", "birthday": "1990-05-02"}))
        self.assertEqual((read["given_name"], read["pronouns"], read["languages"], read["home_timezone"]), ("Noa", "they/them", ["en"], "UTC"))
        self.assertEqual(read["operator"], {"pronouns": "they/them", "language": "English", "timezone": ""})

    def test_a_complete_file_has_no_problems(self):
        self.assertEqual(persona.problems(GOOD, TODAY), {})

    def test_an_adult_is_required(self):
        self.assertIn("birthday", persona.problems({**GOOD, "birthday": "2008-06-02"}, TODAY))
        self.assertNotIn("birthday", persona.problems({**GOOD, "birthday": "2008-06-01"}, TODAY))
        for wrong in ("", "yesterday", "2999-01-01", None):
            self.assertIn("birthday", persona.problems({**GOOD, "birthday": wrong}, TODAY), wrong)

    def test_each_wrong_field_is_named(self):
        for key, value in (("full_name", " "), ("pronouns", "x"), ("languages", []), ("languages", ["xx"]), ("home_timezone", "Mars/Base"),
                           ("handle", "not a handle"), ("full_name", "a\nb")):
            self.assertIn(key, persona.problems({**GOOD, key: value}, TODAY), (key, value))
        self.assertIn("operator.pronouns", persona.problems({**GOOD, "operator": {"pronouns": "x"}}, TODAY))

    def test_a_handle_with_a_sign_bluesky_does_not_know_says_which(self):
        self.assertIn("_", persona.problems({**GOOD, "handle": "noa_b.bsky.social"}, TODAY)["handle"])
        self.assertNotIn("_", persona.problems({**GOOD, "handle": "noa"}, TODAY)["handle"])
        self.assertNotIn("handle", persona.problems({**GOOD, "handle": "noa-b.bsky.social"}, TODAY))


class TestWording(unittest.TestCase):
    def say(self, text, who="she/her", operator="he/him"):
        return persona.worded(text, who, operator, "Noa")

    def test_the_wording_it_was_written_in_stays(self):
        text = "She tells him about her day; he likes that, and his answer makes her laugh herself silly."
        self.assertEqual(self.say(text), text)

    def test_he_and_she_swap(self):
        self.assertEqual(self.say("She tells him about her day, and his answer stays with her.", "he/him", "she/her"),
                         "He tells her about his day, and her answer stays with him.")
        self.assertEqual(self.say("Her idea: she took it of herself. A fictional woman.", "he/him"),
                         "His idea: he took it of himself. A fictional man.")

    def test_they_is_said_with_the_name_so_the_verbs_stay_right(self):
        self.assertEqual(self.say("she is who she wants to be; it is up to her, her own life", "they/them"),
                         "Noa is who Noa wants to be; it is up to Noa, Noa's own life")
        self.assertEqual(self.say("He is asleep. text him, not his friend", operator="they/them"),
                         "The operator is asleep. text the operator, not the operator's friend")

    def test_text_from_elsewhere_is_never_changed(self):
        self.assertEqual(self.say("She said ⟦she loves her mum⟧ to him", "he/him", "she/her"), "He said she loves her mum to her")

    def test_names_in_code_are_left_alone(self):
        text = "{about:him|her, how_she_feels, from_him:true}"
        self.assertEqual(self.say(text, "he/him", "she/her"), text)


class TestLanguages(unittest.TestCase):
    def test_names_for_prompts(self):
        self.assertEqual(languages.named(["en", "ko"]), "English or Korean")
        self.assertEqual(languages.named(["de"]), "German")

    def test_the_language_of_a_text(self):
        self.assertEqual(languages.of("오늘은 비가 와서 좋아요", ["en", "ko"]), "ko")
        self.assertEqual(languages.of("i learned the word 정 today and i keep thinking of it", ["en", "ko"]), "en")
        self.assertEqual(languages.of("ich habe das nicht gesehen und bin müde", ["en", "de"]), "de")
        self.assertEqual(languages.of("", ["fr", "en"]), "fr")

    def test_tags_for_a_post(self):
        self.assertEqual(languages.tags("비가 와요", ["en", "ko"]), ["ko"])
        self.assertEqual(languages.tags("rain again", ["en", "ko"]), ["en"])
        self.assertEqual(languages.tags("das ist nicht der Weg und ein Umweg", ["en", "de"]), ["de"])

    def test_posts_in_other_languages_are_not_read(self):
        self.assertTrue(languages.foreign("今日はいい天気です", None, ["en", "ko"]))
        self.assertFalse(languages.foreign("今日はいい天気です", None, ["ja"]))
        self.assertTrue(languages.foreign("vamos con una idea para el libro", None, ["en"]))
        self.assertFalse(languages.foreign("vamos con una idea para el libro", None, ["es"]))
        self.assertTrue(languages.foreign("rain again", ["pt"], ["en"]))
        self.assertFalse(languages.foreign("rain again", ["en-GB"], ["en"]))
        self.assertTrue(languages.foreign("this is not the way and you are late", None, ["de"]))


if __name__ == "__main__":
    unittest.main()
