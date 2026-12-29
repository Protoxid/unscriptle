"""Character cards from SillyTavern and similar programs: Studio reads who the character is, and leaves the scripts out."""
import base64
import io
import json
import struct
import unittest
import zipfile
import zlib

from studio import cards
from studio.store import Refused

MIRA = {"name": "Mira Holt", "description": "{{char}} is a 24-year-old potter. She teases {{user}} when she is nervous.", "personality": "dry, stubborn, warm",
        "scenario": "{{user}} walks into her workshop.", "first_mes": "GREETING", "mes_example": "<START>\n{{char}}: EXAMPLE"}
BOOK = {"entries": [{"keys": ["kiln"], "content": "@@depth 4\nThe kiln of {{char}} is called Bruno.", "enabled": True, "name": "Kiln"},
                    {"keys": ["x"], "content": "OFF", "enabled": False}, {"keys": [], "content": "  "}, "broken"]}


def v2(**more):
    return {"spec": "chara_card_v2", "spec_version": "2.0", "data": {**MIRA, "system_prompt": "SYSTEM", "post_history_instructions": "JAILBREAK",
                                                                     "alternate_greetings": ["OTHER"], "creator_notes": "NOTES", "tags": [], **more}}


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png(**texts):
    """A small picture with these words in it, as SillyTavern writes them."""
    inside = b"".join(chunk(b"tEXt", name.encode() + b"\0" + base64.b64encode(json.dumps(card).encode())) for name, card in texts.items())
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)) + inside + chunk(b"IDAT", zlib.compress(b"\0\0")) + chunk(b"IEND", b"")


def charx(card, name="card.json"):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as box:
        box.writestr(name, card if isinstance(card, (bytes, str)) else json.dumps(card))
    return out.getvalue()


def described(text, **more):
    return cards.read(json.dumps(v2(description=text, **more)).encode())


class TestReading(unittest.TestCase):
    def test_every_kind_of_card_gives_the_same_character(self):
        third = {"spec": "chara_card_v3", "spec_version": "3.0", "data": {**MIRA, "group_only_greetings": []}}
        kinds = {"v1 json": json.dumps(MIRA).encode(), "v2 json": json.dumps(v2()).encode(), "with a byte mark": b"\xef\xbb\xbf" + json.dumps(v2()).encode(),
                 "v2 png": png(chara=v2()), "v3 png": png(ccv3=third), "charx": charx(third)}
        found = {kind: cards.read(data) for kind, data in kinds.items()}
        for kind, card in found.items():
            self.assertEqual(card, found["v1 json"], kind)
        self.assertEqual(found["v1 json"]["name"], "Mira Holt")

    def test_the_newer_words_in_a_picture_win(self):
        self.assertEqual(cards.read(png(chara=v2(), ccv3={"spec": "chara_card_v3", "data": {**MIRA, "name": "Newer"}}))["name"], "Newer")

    def test_who_the_character_is_comes_over_and_the_scripts_stay_out(self):
        card = cards.read(json.dumps(v2(character_book=BOOK)).encode())
        self.assertEqual(card["personality"], "Mira Holt is a 24-year-old potter. She teases your human when she is nervous.\n\ndry, stubborn, warm")
        self.assertEqual(card["more"], [{"title": "Scenario", "text": "your human walks into her workshop."}, {"title": "Kiln", "text": "The kiln of Mira Holt is called Bruno."}])
        for script in ("GREETING", "EXAMPLE", "SYSTEM", "JAILBREAK", "OTHER", "NOTES", "OFF"):
            self.assertNotIn(script, json.dumps(card))

    def test_what_the_card_says_beside_the_text_is_only_offered(self):
        card = cards.read(json.dumps(v2()).encode())
        self.assertEqual((card["age"], card["pronouns"]), (24, "she/her"))
        plain = described("Quiet and precise.", personality="", scenario="")
        self.assertEqual((plain["age"], plain["pronouns"], plain["more"]), (None, "", []))

    def test_a_nickname_is_the_everyday_name(self):
        card = described("{{char}} hates mornings. <BOT> naps. <USER> knows.", nickname="Mimi")
        self.assertEqual((card["name"], card["given_name"]), ("Mira Holt", "Mimi"))
        self.assertIn("Mimi hates mornings. Mimi naps. your human knows.", card["personality"])

    def test_the_other_signs_in_braces_are_worked_out_or_dropped(self):
        said = described("A{{// secret}}B {{comment: no}}{{hidden_key:kiln}}{{reverse:olleh}} {{Random:tea,tea}} {{pick::tea::tea}} {{roll:d1}} {{time}}C ⟦D⟧")["personality"]
        self.assertTrue(said.startswith("AB hello tea tea 1 C D"), said)

    def test_strange_values_do_no_harm(self):
        card = cards.read(json.dumps({"name": ["x"], "description": "Kind.", "personality": None, "scenario": 5, "character_book": "no"}).encode())
        self.assertEqual((card["name"], card["personality"], card["more"]), ("", "Kind.", []))
        self.assertEqual(cards.read(json.dumps({**MIRA, "name": " Mira\n\tHolt " + "x" * 200}).encode())["name"], ("Mira Holt " + "x" * 200)[:80])

    def test_what_is_no_card_is_refused_in_plain_words(self):
        bomb = charx(b"[" + b" " * (cards.LARGEST + 1) + b"]")
        for data in (b"", b"{}", b"[]", b"\xff\xfe", b"hello", png(), png(chara=[]), charx(MIRA, "persona.json"), charx("not json"), bomb, png()[:20],
                     png(chara=v2()).replace(b"chara\0", b"chara\0%%%"), json.dumps({"name": "Nobody"}).encode(), b"[" * 100_000):
            with self.assertRaises(Refused):
                cards.read(data)


class TestAdults(unittest.TestCase):
    """The program's fixed limit: a card about a minor is not taken, whatever birthday would be typed in."""

    def test_a_minor_is_refused_however_the_card_says_it(self):
        for text in ("{{char}} is a 16-year-old student.", "Age: 17", '[Character("Mira"){Age("15") Likes("tea")}]', "Age = 16 years", "She is 16.", "Mira Holt is sixteen years old.",
                     "{{char}}, 14 years old, lives here.", "16 year old girl.", "Age: 400. Looks like a 12-year-old.", "A demon who appears to be 13.", "mira is only 17 y/o"):
            with self.assertRaises(Refused, msg=text) as refused:
                described(text)
            self.assertIn("adult", str(refused.exception))
        for more in ({"tags": ["Loli"]}, {"personality": "Age: 16"}, {"scenario": "{{char}} is 17."}):
            with self.assertRaises(Refused):
                described("Kind.", **more)

    def test_an_age_in_the_parts_that_stay_out_counts_too(self):
        note = lambda text: {"character_book": {"entries": [{"keys": ["x"], "content": text}]}}
        for more in (note("{{char}} is 16 years old."), note("Mira, 15 years old, sings."), {"creator_notes": "Mira Holt is 17."}, {"first_mes": "{{char}} is only sixteen."}):
            with self.assertRaises(Refused, msg=str(more)):
                described("Kind.", **more)
        for more in (note("Her brother Tom. Age: 12"), note("He is 9 years old."), {"creator_notes": "Version 3, 12 greetings."}):  # somebody else, or no age at all
            described("Kind.", **more)

    def test_other_numbers_are_no_age(self):
        for text in ("She is 5 feet tall.", "She is 170 cm.", "She lost her keys at age 12.", "When she was 12 years old, she moved.", "Her brother has a 5-year-old son.",
                     "She has worked there for 10 years.", "She looks at 12 photos.", "Age: 31"):
            described(text)
        self.assertEqual(described("Age: 31")["age"], 31)


if __name__ == "__main__":
    unittest.main()
