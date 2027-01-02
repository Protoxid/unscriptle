"""Unscriptle Studio: what it writes, what it refuses, and that only its own page can use it."""
import http.client
import http.server
import io
import json
import os
import pathlib
import tempfile
import threading
import unittest
import urllib.error
import zipfile
from unittest.mock import patch
from urllib.parse import quote

from PIL import Image

from agent import sealed
from studio import accounts, server, updates
from studio.characters import Characters
from studio.store import SETTINGS, Refused, Store

GOOD = {"full_name": "Noa Lind", "given_name": "Noa", "native_name": "", "pronouns": "she/her", "handle": "noa.example.com", "birthday": "1997-05-02",
        "languages": ["en", "sv"], "home_timezone": "Europe/Stockholm",
        "operator": {"pronouns": "he/him", "language": "English", "timezone": ""}}


def picture(size=(60, 80), kind="JPEG", **info):
    out = io.BytesIO()
    Image.new("RGB", size, "teal").save(out, kind, **info)
    return out.getvalue()


class WithStore(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.store = Store(self.root / "persona", self.root / ".env", self.root / "data")

    def env(self):
        return self.store.env()


class TestPersona(WithStore):
    def test_a_good_persona_is_written_and_read_back(self):
        self.assertEqual(self.store.save_persona(GOOD), {})
        self.assertEqual(json.loads(sealed.read(self.root / "persona/persona.json")), GOOD)
        self.assertEqual(self.store.state()["persona"]["full_name"], "Noa Lind")

    def test_a_minor_or_a_nameless_persona_is_not_written(self):
        wrong = self.store.save_persona({**GOOD, "birthday": "2015-01-01", "full_name": " "})
        self.assertEqual(set(wrong), {"birthday", "full_name"})
        self.assertFalse((self.root / "persona/persona.json").exists())

    def test_unknown_fields_never_reach_the_file(self):
        self.store.save_persona({**GOOD, "evil": 1, "operator": {**GOOD["operator"], "evil": 2}})
        self.assertNotIn("evil", sealed.read(self.root / "persona/persona.json").decode())

    def test_every_time_zone_on_the_list_can_be_saved_and_is_found_by_its_country(self):
        zones = self.store.state()["options"]["timezones"]
        self.assertEqual(zones[0], ["UTC", "UTC"])
        for row in (["Asia/Tokyo", "Japan: Tokyo"], ["America/New_York", "United States: New York"], ["America/Puerto_Rico", "Puerto Rico: Puerto Rico"]):
            self.assertIn(row, zones)
        labels = [label for _, label in zones[1:]]
        self.assertEqual((labels, len(labels)), (sorted(labels), len(set(labels))))
        from agent.persona import problems
        self.assertEqual([zone for zone, _ in zones if problems({**GOOD, "home_timezone": zone})], [])

    def test_character_texts(self):
        self.store.save_prompts({"personality": "  dry humour ", "who_he_is": "", "other": "x"})
        self.assertEqual(json.loads(sealed.read(self.root / "persona/prompts.json")), {"personality": "dry humour"})
        with self.assertRaises(Refused):
            self.store.save_prompts({"personality": "x" * 20001})


class TestKeys(WithStore):
    def test_keys_are_saved_but_never_shown_again(self):
        self.store.save_keys({"OPENROUTER_API_KEY": "sk-secret-1", "BSKY_APP_PASSWORD": "abcd-secret"})
        shown = json.dumps(self.store.state())
        self.assertNotIn("secret", shown)
        self.assertTrue(self.store.state()["keys"]["OPENROUTER_API_KEY"])
        self.assertFalse(self.store.state()["keys"]["KIE_API_KEY"])

    def test_the_memory_key_is_made_once_and_never_replaced(self):
        self.store.save_keys({"OPENROUTER_API_KEY": "one"})
        first = self.env()["DATA_ENCRYPTION_KEY"]
        self.assertGreater(len(first), 30)
        self.store.save_keys({"OPENROUTER_API_KEY": "two", "DATA_ENCRYPTION_KEY": "mine"})
        self.assertEqual((self.env()["DATA_ENCRYPTION_KEY"], self.env()["OPENROUTER_API_KEY"]), (first, "two"))

    def test_a_lost_memory_key_is_not_replaced_by_a_new_one(self):
        (self.root / "data").mkdir()
        (self.root / "data/vault.enc").write_bytes(b"hers")
        self.store.save_keys({"OPENROUTER_API_KEY": "one"})
        self.assertNotIn("DATA_ENCRYPTION_KEY", self.env())

    def test_an_empty_field_keeps_the_key_and_other_lines_stay(self):
        (self.root / ".env").write_text("# mine\nMY_OWN=1\nKIE_API_KEY=old\n", encoding="utf-8")
        self.store.save_keys({"KIE_API_KEY": "", "TELEGRAM_CHAT_ID": "42"})
        self.assertEqual((self.env()["KIE_API_KEY"], self.env()["MY_OWN"], self.env()["TELEGRAM_CHAT_ID"]), ("old", "1", "42"))
        self.assertIn("# mine", (self.root / ".env").read_text(encoding="utf-8"))
        self.store.remove_key("KIE_API_KEY")
        self.assertNotIn("KIE_API_KEY", self.env())
        with self.assertRaises(Refused):
            self.store.remove_key("DATA_ENCRYPTION_KEY")

    def test_a_value_cannot_smuggle_in_another_line(self):
        for bad in ("a\nEMERGENCY_STOP=1", "a\rb", "x" * 600, 5):
            with self.assertRaises(Refused):
                self.store.save_keys({"KIE_API_KEY": bad})
        with self.assertRaises(Refused):
            self.store.save_keys({"PATH": "x"})

    def test_settings_are_checked_and_show_the_programs_own_defaults(self):
        rows = {s["name"]: s for s in self.store.state()["settings"]}
        from agent.config import config
        self.assertEqual(rows["DAILY_AI_BUDGET"]["default"], config.daily_ai_budget)
        self.assertEqual(self.store.save_settings({"DAILY_AI_BUDGET": "2.5", "ALLOW_POSTS": "false"}), {})
        self.assertEqual((self.env()["DAILY_AI_BUDGET"], self.env()["ALLOW_POSTS"]), ("2.5", "false"))
        self.assertEqual(set(self.store.save_settings({"DAILY_AI_BUDGET": "lots", "ALLOW_POSTS": "maybe", "NOPE": "1", "MONTHLY_AI_BUDGET": "-1"})),
                         {"DAILY_AI_BUDGET", "ALLOW_POSTS", "NOPE", "MONTHLY_AI_BUDGET"})
        self.store.save_settings({"DAILY_AI_BUDGET": ""})
        self.assertNotIn("DAILY_AI_BUDGET", self.env())  # empty: the default again


class TestPictures(WithStore):
    def test_an_upload_becomes_a_clean_png_where_the_program_looks_for_it(self):
        self.store.save_picture("portrait", "front", picture(comment=b"where I live"))
        path = self.root / "persona/pictures/portraits/front.png"
        with Image.open(io.BytesIO(sealed.read(path))) as saved:
            self.assertEqual((saved.format, saved.size), ("PNG", (60, 80)))
        self.assertNotIn(b"where I live", sealed.read(path))
        self.assertEqual(self.store.state()["pictures"]["portraits"]["front"], True)

    def test_rooms_are_found_by_the_program(self):
        from agent.image_engine import available_locations
        name = self.store.save_picture("room", "Living Room", picture())
        self.store.save_picture("room", "Living Room", picture())
        self.assertEqual(available_locations(self.root / "persona/pictures/rooms"), ["living_room"])
        self.assertEqual(self.store.state()["pictures"]["rooms"], {"living_room": ["living_room_01.png", "living_room_02.png"]})
        self.store.delete_picture("room", name)
        self.assertEqual(self.store.state()["pictures"]["rooms"], {"living_room": ["living_room_02.png"]})

    def test_only_pictures_and_only_in_their_place(self):
        for kind, name, data in (("portrait", "front", b"<svg onload=x>"), ("portrait", "../front", picture()), ("room", "../../x", picture()),
                                 ("room", "", picture()), ("other", "front", picture()), ("portrait", "front", b"")):
            with self.subTest(name), self.assertRaises(Refused):
                self.store.save_picture(kind, name, data)
        for name in ("../../.env", "living_room/../../x.png"):
            with self.assertRaises(Refused):
                self.store.delete_picture("room", name)
        self.assertEqual([p for p in self.root.rglob("*") if p.is_file()], [])


class TestSharing(WithStore):
    def test_an_exported_persona_holds_no_keys_and_no_memory(self):
        self.store.save_persona(GOOD)
        self.store.save_prompts({"personality": "dry"})
        self.store.save_picture("portrait", "front", picture())
        self.store.save_keys({"KIE_API_KEY": "sk-secret"})
        (self.root / "persona/notes.txt").write_text("private", encoding="utf-8")
        packed = self.store.export()
        with zipfile.ZipFile(io.BytesIO(packed)) as bundle:
            self.assertEqual(sorted(bundle.namelist()), ["persona.json", "pictures/portraits/front.png", "prompts.json"])
        other = Store(self.root / "second", self.root / "second.env", self.root / "second-data")
        other.bring_in(packed)
        self.assertEqual(other.state()["persona"]["full_name"], "Noa Lind")
        self.assertTrue(other.state()["pictures"]["portraits"]["front"])
        with self.assertRaises(Refused):
            other.bring_in(packed)  # never over a persona that is there

    def test_a_bad_file_changes_nothing(self):
        def packed(files):
            out = io.BytesIO()
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle:
                for name, data in files.items():
                    bundle.writestr(name, data)
            return out.getvalue()
        good = json.dumps(GOOD)
        for bad in (b"no zip", packed({"persona.json": good, "../../.env": "X=1"}), packed({"prompts.json": "{}"}), packed({"persona.json": "[]"}),
                    packed({"persona.json": json.dumps({**GOOD, "birthday": "2020-01-01"})}), packed({"persona.json": good, "pictures/portraits/front.png": "no"}),
                    packed({"persona.json": good, "pictures/portraits/front.png": b"0" * 90_000_000})):
            with self.assertRaises(Refused):
                self.store.bring_in(bad)
        self.assertEqual([p for p in self.root.rglob("*") if p.is_file()], [])


class TestReady(WithStore):
    def missing(self):
        return {row["id"] for row in self.store.state()["ready"] if row["needed"] and not row["done"]}

    def test_the_list_empties_as_things_are_filled_in(self):
        self.assertEqual(self.missing(), {"persona", "character", "openrouter", "telegram", "memory"})
        self.store.save_persona(GOOD)
        self.store.save_prompts({"personality": "dry"})
        self.store.save_keys({"BSKY_APP_PASSWORD": "a", "OPENROUTER_API_KEY": "b", "TELEGRAM_BOT_TOKEN": "c", "TELEGRAM_CHAT_ID": "1"})
        self.assertEqual(self.missing(), {"memory"})
        self.assertEqual(self.store.begin_life(), "")
        self.assertEqual(self.missing(), set())
        self.assertIn("vault.enc", self.store.begin_life())

    def test_a_bluesky_account_is_optional_but_not_half_of_one(self):
        self.store.save_persona({**GOOD, "handle": ""})
        self.assertNotIn("bluesky", self.missing())
        self.store.save_keys({"BSKY_APP_PASSWORD": "a"})
        self.assertIn("bluesky", self.missing())
        self.store.save_persona(GOOD)
        self.assertNotIn("bluesky", self.missing())

    def test_no_life_begins_before_there_is_a_persona(self):
        with self.assertRaises(Refused):
            self.store.begin_life()

    def test_comfyui_settings_exposed_and_primary_comfyui_marks_looks_ready(self):
        names = {s["name"] for s in self.store.state()["settings"]}
        for needed in ("COMFYUI_LORA", "COMFYUI_LORA_STRENGTH", "COMFYUI_TRIGGER", "COMFYUI_BODY_ANCHOR", "COMFYUI_TIMEOUT", "UNPROMPTED_FEELINGS_PER_DAY", "FANVUE_ENABLED", "FANVUE_AUDIENCE", "FANVUE_POST_EVERY_HOURS", "FANVUE_LOW_QUEUE_ALERT"):
            self.assertIn(needed, names)
        self.store.save_keys({
            "FANVUE_CLIENT_ID": "fv-cid",
            "FANVUE_CLIENT_SECRET": "fv-sec",
            "FANVUE_REFRESH_TOKEN": "fv-rtok",
        })
        st_keys = self.store.state()["keys"]
        self.assertTrue(st_keys["FANVUE_CLIENT_ID"])
        self.assertTrue(st_keys["FANVUE_CLIENT_SECRET"])
        self.assertTrue(st_keys["FANVUE_REFRESH_TOKEN"])
        self.assertNotIn("fv-sec", json.dumps(self.store.state()))
        self.assertNotIn("fv-rtok", json.dumps(self.store.state()))
        self.assertIn("FANVUE_AUDIENCE", self.store.save_settings({"FANVUE_AUDIENCE": "everyone"}))
        self.assertEqual(self.store.save_settings({"FANVUE_AUDIENCE": "subscribers"}), {})
        self.store.save_picture("portrait", "front", picture())
        self.store.save_picture("portrait", "body", picture())
        self.store.save_settings({
            "COMFYUI_PRIMARY": "true",
            "COMFYUI_URL": "http://127.0.0.1:8188",
            "COMFYUI_WORKFLOW": "wf.json",
            "COMFYUI_LORA_STRENGTH": "1.2",
        })
        looks = next(r for r in self.store.state()["ready"] if r["id"] == "looks")
        self.assertTrue(looks["done"])


class TestAccounts(WithStore):
    def test_answers_are_plain_and_hold_no_secret(self):
        self.store.save_persona(GOOD)
        self.store.save_keys({"BSKY_APP_PASSWORD": "s-bsky", "OPENROUTER_API_KEY": "s-router", "TELEGRAM_BOT_TOKEN": "77:s-bot"})
        asked = []

        def ask(url, body=None, headers=None):
            asked.append(url)
            if "bsky" in url:
                raise OSError("s-bsky refused")
            return {"ok": True, "result": {"username": "noa_bot"}, "data": {"label": "x"}}
        with patch.object(accounts, "ask", ask):
            result = accounts.check(self.store)
        self.assertEqual({k: v["ok"] for k, v in result.items()}, {"bluesky": False, "openrouter": True, "telegram": True})
        self.assertNotRegex(json.dumps(result), "s-bsky|s-router|s-bot")
        self.assertEqual(len(asked), 3)

    def test_keys_are_tested_as_typed_and_not_saved_by_it(self):
        self.store.save_persona(GOOD)
        self.store.save_keys({"OPENROUTER_API_KEY": "old-router", "BSKY_APP_PASSWORD": "old-bsky"})
        sent = []

        def ask(url, body=None, headers=None):
            sent.append(json.dumps([body, headers]))
            return {"ok": True}
        with patch.object(accounts, "ask", ask):
            result = accounts.check(self.store, {"OPENROUTER_API_KEY": " new-router ", "BSKY_APP_PASSWORD": ""})
            self.assertTrue(result["openrouter"]["ok"] and result["bluesky"]["ok"])
            with self.assertRaises(Refused):
                accounts.check(self.store, {"PATH": "x"})
        self.assertIn("Bearer new-router", " ".join(sent))
        self.assertIn("old-bsky", " ".join(sent))  # an empty box means the saved one
        self.assertEqual(self.env()["OPENROUTER_API_KEY"], "old-router")

    def test_no_bluesky_account_is_no_failure(self):
        self.store.save_persona({**GOOD, "handle": ""})
        found = accounts.check(self.store)["bluesky"]
        self.assertIsNone(found["ok"])
        self.assertIn("optional", found["says"].lower())
        self.store.save_persona(GOOD)
        self.assertFalse(accounts.check(self.store)["bluesky"]["ok"] is None)  # a handle alone is half an account

    def test_a_missing_handle_is_named(self):
        self.store.save_keys({"BSKY_APP_PASSWORD": "s-bsky"})
        self.assertIn("handle", accounts.check(self.store)["bluesky"]["says"])

    def test_a_telegram_id_that_never_wrote_to_the_bot_is_told(self):
        """A phone number has the same length as an ID, so only Telegram can tell them apart."""
        self.store.save_keys({"TELEGRAM_BOT_TOKEN": "77:s-bot", "TELEGRAM_CHAT_ID": "5550001234"})
        known = False

        def ask(url, body=None, headers=None):
            if "getChat" in url and not known:
                raise urllib.error.HTTPError(url, 400, "chat not found", None, None)
            return {"ok": True, "result": {"username": "noa_bot"}}
        with patch.object(accounts, "ask", ask):
            told = accounts.check(self.store)["telegram"]
            self.assertFalse(told["ok"])
            self.assertIn("phone number", told["says"])
            self.assertNotRegex(told["says"], "s-bot|5550001234")
            known = True
            self.assertTrue(accounts.check(self.store)["telegram"]["ok"])

    def test_a_telegram_id_is_digits(self):
        for bad in ("+39 555 000 1234", "@noa", "555-000"):
            with self.assertRaises(Refused):
                self.store.save_keys({"TELEGRAM_CHAT_ID": bad})
        self.assertFalse(self.env().get("TELEGRAM_CHAT_ID"))

    def test_your_telegram_id_comes_from_a_message_you_sent(self):
        self.store.save_keys({"TELEGRAM_BOT_TOKEN": "77:s-bot"})
        rows = {"ok": True, "result": [{"message": {"chat": {"id": -5, "type": "group"}}},
                                       {"message": {"chat": {"id": 4242, "type": "private", "first_name": "Sam"}, "text": "hello"}}]}
        with patch.object(accounts, "ask", return_value=rows) as ask:
            self.assertEqual(accounts.telegram_people(self.store), [{"id": "4242", "name": "Sam"}])
        self.assertNotIn("offset", ask.call_args.args[0])  # only looks: her own first run still gets the message


class TestServer(WithStore):
    def setUp(self):
        super().setUp()
        shelf = patch.dict(os.environ, {"UNSCRIPTLE_FOLDER": str(self.root / "people")})
        shelf.start()
        self.addCleanup(shelf.stop)
        self.people = Characters(self.store)
        self.store = self.people.open(self.people.create("Noa"))
        self.http = server.make(self.people, port=0)
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def ask(self, method, path, body=None, host=None, **headers):
        """Straight to the handler's socket: the tests have no network, so the connection is made here by hand."""
        import socket
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        with patch.object(socket.socket, "connect", socket._socket.socket.connect):
            connection.connect()
        connection.putrequest(method, path, skip_host=True)
        connection.putheader("Host", host or f"127.0.0.1:{self.port}")
        for name, value in headers.items():
            connection.putheader(name.replace("_", "-"), value)
        if body is not None:
            connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body)
        answer = connection.getresponse()
        data = answer.read()
        connection.close()
        return answer, data

    def good(self, **more):
        return {"X_Studio_Token": self.http.token, "X_Studio_Character": "noa", **more}

    def test_it_listens_on_this_computer_only(self):
        self.assertEqual(self.http.server_address[0], "127.0.0.1")

    def test_the_page_opens_and_carries_its_own_pass(self):
        answer, page = self.ask("GET", "/?open=" + self.http.token)
        self.assertEqual(answer.status, 200)
        self.assertIn(self.http.token.encode(), page)
        self.assertIn("default-src 'none'", answer.headers["Content-Security-Policy"])
        self.assertEqual(self.ask("GET", "/app.js")[0].status, 200)
        self.assertEqual(self.ask("GET", "/../store.py")[0].status, 404)
        self.assertEqual(self.ask("GET", "/%2e%2e/store.py")[0].status, 404)

    def test_the_page_opens_only_with_the_address_from_the_studio_window(self):
        for path in ("/", "/?open=", "/?open=wrong"):  # another program or account on this computer
            answer, page = self.ask("GET", path)
            self.assertEqual(answer.status, 403)
            self.assertNotIn(self.http.token.encode(), page)
            self.assertIn(b"Studio window", page)

    def test_the_page_makes_no_claim_about_what_kind_of_photos_are_made(self):
        settings = {s["name"]: s["help"] for s in SETTINGS}
        for text in (self.ask("GET", "/app.js")[1].decode(), settings["ALLOW_IMAGES"]):
            for claim in ("clothed", "explicit", "everyday photos"):
                self.assertNotIn(claim, text)

    def test_a_new_persona_starts_in_the_time_zone_of_this_computer(self):
        """UTC names no city: whoever left the field alone got a persona without weather and with the wrong clock."""
        page = self.ask("GET", "/app.js")[1].decode()
        self.assertIn("Intl.DateTimeFormat().resolvedOptions().timeZone", page)
        self.assertIn("state.exists ? p.home_timezone : hereZone() || p.home_timezone", page)

    def test_an_update_on_the_disk_does_not_mix_a_new_page_with_the_running_program(self):
        before = {path: self.ask("GET", path)[1] for path in ("/app.js", "/style.css", "/?open=" + self.http.token)}
        for name in ("app.js", "style.css", "index.html"):
            (self.root / name).write_text("newer", encoding="utf-8")
        with patch.object(server, "PAGE", self.root):
            self.assertEqual({path: self.ask("GET", path)[1] for path in before}, before)

    def test_the_answer_needs_the_pass_and_does_not_hold_up_other_requests(self):
        self.assertEqual(self.ask("GET", "/api/update")[0].status, 403)
        with self.http.lock, patch.object(updates, "look", return_value={"status": "latest"}):  # somebody is saving meanwhile
            answer, data = self.ask("GET", "/api/update", **self.good())
        self.assertEqual((answer.status, json.loads(data)), (200, {"status": "latest"}))

    def test_a_test_chat_that_is_starting_does_not_hold_up_the_rest_of_studio(self):
        """The page looks at the chat every second, and a start can take a minute: neither may wait for the other's lock."""
        with self.http.lock, patch.object(self.http.chats, "view", return_value={"now": "off"}), patch.object(self.http.chats, "stop"):
            self.assertEqual(self.ask("GET", "/api/test", **self.good())[0].status, 200)
            self.assertEqual(self.ask("POST", "/api/test-stop", b"{}", **self.good())[0].status, 200)

    def test_choosing_a_found_local_model_counts_as_a_change_to_save(self):
        page = self.ask("GET", "/app.js")[1].decode()
        use = next(line for line in page.splitlines() if "const use = (server, model)" in line)
        self.assertIn("changed();", use)

    def test_reading_a_character_card_needs_the_pass_and_writes_nothing(self):
        card = json.dumps({"name": "Mira Holt", "description": "{{char}} is dry and warm."}).encode()
        self.assertEqual(self.ask("POST", "/api/card", card)[0].status, 403)
        answer, data = self.ask("POST", "/api/card", card, X_Studio_Token=self.http.token)  # also before there is any character
        self.assertEqual((answer.status, json.loads(data)["personality"]), (200, "Mira Holt is dry and warm."))
        self.assertEqual(self.ask("POST", "/api/card", b"hello", **self.good())[0].status, 400)
        state = self.store.state()
        self.assertEqual((state["exists"], state["prompts"]), (False, {}))

    def test_a_second_studio_never_shares_the_address_of_the_first(self):
        """Windows lets two programs listen at one address if both allow it. The first then answers, and refuses the link of the second."""
        with self.assertRaises(OSError):
            server.make(self.people, self.port).server_close()
        older = http.server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)  # as Studio did up to 0.3.0
        self.addCleanup(older.server_close)
        with self.assertRaises(OSError):
            server.make(self.people, older.server_address[1]).server_close()

    def test_studio_opens_again_right_after_it_was_closed(self):
        self.assertEqual(self.ask("GET", "/app.js")[0].status, 200)
        self.http.shutdown()
        self.http.server_close()
        server.make(self.people, self.port).server_close()

    def test_a_second_start_says_that_studio_is_open(self):
        import runpy

        import studio as package
        said = io.StringIO()
        at_once = patch("http.server.ThreadingHTTPServer.serve_forever", side_effect=KeyboardInterrupt)  # if it opens after all, it ends at once
        with patch("sys.argv", ["studio.py", "--no-browser", "--port", str(self.port)]), patch("sys.stdout", said), at_once, self.assertRaises(SystemExit) as end:
            runpy.run_path(str(pathlib.Path(package.__file__).resolve().parent.parent / "studio.py"), run_name="__main__")
        self.assertEqual(end.exception.code, 1)
        self.assertIn("open already", said.getvalue())
        self.assertIn("Ctrl+C", said.getvalue())

    def test_the_folder_can_be_renamed_from_the_page(self):
        answer, data = self.ask("POST", "/api/rename", b'{"name": "New Name"}', **self.good())
        self.assertEqual((answer.status, json.loads(data)), (200, {"id": "new-name"}))
        self.assertEqual([row["id"] for row in self.people.list()], ["new-name"])
        self.assertIn('ask("rename"', self.ask("GET", "/app.js")[1].decode())

    def test_a_card_only_fills_in_the_form_and_the_birthday_stays_open(self):
        page = self.ask("GET", "/app.js")[1].decode()
        for part in ('ask("card", file, true)', ".charx", 'value: state.exists ? p.birthday : ""'):
            self.assertIn(part, page)

    def test_comfyui_is_tested_with_what_is_typed_and_nothing_is_saved(self):
        typed = {"url": " http://127.0.0.1:8188/ ", "workflow": "mine", "lora": 5}
        self.assertEqual(self.ask("POST", "/api/comfyui", json.dumps(typed).encode())[0].status, 403)
        with patch("agent.comfy_engine.check", return_value=[{"ok": None, "says": "Fine."}]) as check:
            answer, data = self.ask("POST", "/api/comfyui", json.dumps(typed).encode(), **self.good())
        self.assertEqual((answer.status, json.loads(data)), (200, {"rows": [{"ok": None, "says": "Fine."}]}))
        self.assertEqual(check.call_args.args, ("http://127.0.0.1:8188", "mine", ""))
        self.assertEqual(check.call_args.kwargs, {"home": self.store.home.parent})
        self.assertNotIn("COMFYUI_URL", self.store.env())
        page = self.ask("GET", "/app.js")[1].decode()
        self.assertIn('ask("comfyui"', page)
        self.assertIn("ComfyUI is off", page)

    def test_the_page_can_leave_github_alone(self):
        page = self.ask("GET", "/app.js")[1].decode()
        self.assertIn('localStorage.getItem("updates") !== "off"', page)

    def test_the_page_starts_and_stops_only_the_character_it_names_and_only_with_its_pass(self):
        with patch.object(self.http.running, "start") as start, patch.object(self.http.running, "stop") as stop, \
             patch.object(self.http.running, "state", return_value={"now": "on", "said": ""}):
            for path in ("/api/start", "/api/stop"):
                self.assertEqual(self.ask("POST", path, b"")[0].status, 403)
            start.assert_not_called()
            answer, data = self.ask("POST", "/api/start", b"", **self.good())
            self.assertEqual((answer.status, json.loads(data)["now"]), (200, "on"))
            self.assertEqual(start.call_args.args[0].name, "noa")
            self.assertEqual(self.ask("POST", "/api/stop", b"", **self.good())[0].status, 200)
            self.assertEqual(stop.call_args.args[0].name, "noa")
            self.assertEqual(json.loads(self.ask("GET", "/api/running", **self.good())[1])["now"], "on")

    def test_the_page_says_which_version_it_is(self):
        from agent import version
        page = self.ask("GET", "/?open=" + self.http.token)[1].decode()
        self.assertIn(f'<meta name="studio-version" content="{version.current()}">', page)

    def test_the_logo_is_shown_and_is_only_a_drawing(self):
        answer, data = self.ask("GET", "/logo.svg")
        self.assertEqual((answer.status, answer.getheader("Content-Type")), (200, "image/svg+xml"))
        self.assertNotRegex(data.decode(), r"(?i)<script|\bon\w+=|href")
        page = self.ask("GET", "/?open=" + self.http.token)[1].decode()
        self.assertEqual(page.count('"/logo.svg"'), 2)  # in the tab and beside the name

    def test_the_test_chat_is_for_the_character_the_page_names_and_only_with_its_pass(self):
        import base64
        chats = self.http.chats
        with patch.object(chats, "start") as start, patch.object(chats, "stop") as stop, patch.object(chats, "say") as say, patch.object(chats, "edit") as edit:
            for path in ("start", "stop", "say", "edit"):
                self.assertEqual(self.ask("POST", "/api/test-" + path, b"{}")[0].status, 403)
            for path, body in (("start", {"memory": "fresh"}), ("say", {"text": "hi", "reply_to": 5, "photo": base64.b64encode(b"JPG").decode()}),
                               ("edit", {"id": 7, "text": "ho"}), ("stop", {})):
                answer, data = self.ask("POST", "/api/test-" + path, json.dumps(body).encode(), **self.good())
                self.assertEqual(answer.status, 200, data)
            self.assertEqual([c.call_args.args[0].name for c in (start, stop, say, edit)], ["noa"] * 4)
            self.assertEqual((start.call_args.args[1:], say.call_args.args[1:], edit.call_args.args[1:]), (("fresh",), ("hi", 5, b"JPG"), (7, "ho")))
            self.assertEqual(self.ask("POST", "/api/test-say", b'{"text": "hi", "photo": "%%%"}', **self.good())[0].status, 400)
        self.assertEqual(self.ask("GET", "/api/test")[0].status, 403)
        seen = json.loads(self.ask("GET", "/api/test", **self.good())[1])
        self.assertEqual((seen["now"], seen["messages"], seen["can_copy"]), ("off", [], False))
        with patch.object(chats, "photo", return_value=picture()):
            answer, _ = self.ask("GET", "/api/test-photo?id=9", **self.good())
        self.assertEqual((answer.status, answer.getheader("Content-Type")), (200, "image/jpeg"))

    def test_the_memory_key_is_shown_in_a_window_of_its_own_and_never_on_the_page(self):
        with patch("studio.running.show_memory_key") as show:
            self.assertEqual(self.ask("POST", "/api/show-key", b"")[0].status, 403)
            answer, data = self.ask("POST", "/api/show-key", b"", **self.good())
        self.assertEqual((answer.status, json.loads(data)), (200, {}))
        self.assertEqual(show.call_args.args[0].name, "noa")

    def test_show_memory_key_reaps_subprocess_on_daemon_thread(self):
        import threading
        from unittest.mock import MagicMock

        from studio import running
        proc = MagicMock()
        waited = threading.Event()
        proc.wait.side_effect = lambda: waited.set()
        with patch.object(running, "WINDOWS", True), \
             patch.object(running.subprocess, "Popen", return_value=proc) as popen, \
             patch.object(running.subprocess, "CREATE_NEW_CONSOLE", 0x10, create=True):
            running.show_memory_key(self.store)
        self.assertTrue(popen.called)
        self.assertTrue(waited.wait(timeout=2.0), "Popen handle was not waited on")

    def test_other_websites_cannot_use_it(self):
        body = json.dumps(GOOD).encode()
        for headers in ({}, {"X_Studio_Token": "wrong"}, self.good(host="evil.example"), self.good(Origin="https://evil.example")):
            host = headers.pop("host", None)
            answer, _ = self.ask("POST", "/api/persona", body, host=host, **headers)
            self.assertEqual(answer.status, 403)
        self.assertEqual(self.ask("GET", "/?open=" + self.http.token, host="evil.example")[0].status, 403)
        self.assertEqual(self.ask("GET", "/api/state")[0].status, 403)
        self.assertFalse((self.store.home / "persona.json").exists())

    def test_a_character_is_made_and_each_request_goes_to_the_one_it_names(self):
        answer, data = self.ask("GET", "/api/characters", **self.good())
        self.assertEqual((json.loads(data)["start"], [row["id"] for row in json.loads(data)["characters"]]), ("noa", ["noa"]))
        answer, data = self.ask("POST", "/api/new", json.dumps({"name": "미라"}).encode(), **self.good())
        self.assertEqual(json.loads(data), {"id": "미라"})
        self.assertEqual(json.loads(self.ask("GET", "/api/characters", **self.good())[1])["start"], "")  # two: the page asks
        there = self.good(X_Studio_Character=quote("미라"))
        self.assertEqual(self.ask("POST", "/api/persona", json.dumps(GOOD).encode(), **there)[0].status, 200)
        self.assertTrue((self.root / "people/미라/persona/persona.json").exists())
        self.assertFalse((self.store.home / "persona.json").exists())
        for name in ("", "nobody", "..%2fnoa"):
            self.assertEqual(self.ask("GET", "/api/state", **self.good(X_Studio_Character=name))[0].status, 400, name)

    def test_the_page_refuses_a_bot_or_account_of_another_character(self):
        other = self.people.open(self.people.create("Mio"))
        other.save_keys({"TELEGRAM_BOT_TOKEN": "12:ab"})
        other.save_persona({**GOOD, "handle": "noa.bsky.social"})
        self.assertEqual(self.ask("POST", "/api/keys", b'{"TELEGRAM_BOT_TOKEN": "12:ab"}', **self.good())[0].status, 400)
        self.assertEqual(self.ask("POST", "/api/persona", json.dumps({**GOOD, "handle": "noa.bsky.social"}).encode(), **self.good())[0].status, 400)
        self.assertFalse(self.store.env().get("TELEGRAM_BOT_TOKEN"))
        self.assertFalse((self.store.home / "persona.json").exists())

    def test_saving_through_the_page(self):
        answer, data = self.ask("POST", "/api/persona", json.dumps(GOOD).encode(), **self.good(Origin=f"http://127.0.0.1:{self.port}"))
        self.assertEqual((answer.status, json.loads(data)["errors"]), (200, {}))
        answer, data = self.ask("POST", "/api/picture?kind=portrait&name=front", picture(), **self.good())
        self.assertEqual(answer.status, 200)
        answer, shown = self.ask("GET", "/api/picture?kind=portrait&name=front", **self.good())
        self.assertEqual((answer.status, answer.headers["Content-Type"], shown[:4]), (200, "image/png", b"\x89PNG"))
        self.assertEqual(self.ask("GET", "/api/picture?kind=room&name=..%2f..%2fpersona.json", **self.good())[0].status, 400)

    def test_bad_requests_get_a_plain_answer(self):
        for path, body, status in (("/api/persona", b"{", 400), ("/api/persona", b"[]", 400), ("/api/nothing", b"{}", 404)):
            self.assertEqual(self.ask("POST", path, body, **self.good())[0].status, status, path)
        answer, _ = self.ask("POST", "/api/persona", None, **self.good(Content_Length=str(10 ** 10)))
        self.assertEqual(answer.status, 413)


if __name__ == "__main__":
    unittest.main()
