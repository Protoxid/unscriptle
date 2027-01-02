"""The fixed check before anything leaves for Bluesky. Every record here is made up."""

import contextlib
import datetime as dt
import io
import json
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent import diagnostics, privacy_guard
from agent.bsky_client import BlueskyClient
from agent.continuity import ContinuityStore
from agent.life import LifeJournal
from agent.mind_state import MindStateStore
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode
from agent.storage import read_json, write_json

POST = "app.bsky.feed.post"


class GuardCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.journal = LifeJournal(self.dir / "life.json")
        self.mind = MindStateStore(self.dir / "mind_state.json")
        self.channel = OperatorChannel(self.dir / "operator_channel.json", persist=lambda: None)
        self.continuity = ContinuityStore(self.dir / "continuity.json")
        self.prompts = {}
        for target, value in (("agent.life.journal", lambda: self.journal), ("agent.mind_state.mind_store", lambda: self.mind),
                              ("agent.operator_channel.OperatorChannel", lambda: self.channel),
                              ("agent.continuity.ContinuityStore", lambda: self.continuity),
                              ("agent.vault.vault.vault_dir", self.dir),
                              ("agent.private_prompts._load", lambda: self.prompts)):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def said(self, inbound, reply="", key="1"):
        self.channel.update(key, inbound=inbound, reply=reply, ack_sent=True, stage="done", directive={})


class TestWhatIsFound(GuardCase):
    def test_a_name_from_a_private_detail_is_found(self):
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.assertEqual(privacy_guard.find("miso knocked my glass over again"), "name")

    def test_a_name_is_found_with_its_endings(self):
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.said("안녕, 내 이름은 토비야")
        for text in ("miso's bowl is empty", "MISO’S bowl", "Miso가 또 깼어", "토비가 웃었다"):
            self.assertEqual(privacy_guard.find(text), "name", text)

    def test_the_same_name_is_fine_once_it_is_public(self):
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.journal.change_life("2026-12-16", "pet", "Miso, a grey cat")
        self.assertEqual(privacy_guard.find("miso knocked my glass over again"), "")

    def test_an_earlier_value_of_a_private_detail_stays_private(self):
        self.journal.change_life("2026-12-15", "hideout", "Yongmaru", private=True)
        self.journal.change_life("2026-12-16", "hideout", "Seongbuk", private=True)
        self.assertEqual(privacy_guard.find("walked around yongmaru all day"), "name")

    def test_a_detail_told_in_other_words_is_found(self):
        self.journal.change_life("2026-12-16", "secret habit", "smokes clove cigarettes behind the laundromat", private=True)
        self.assertEqual(privacy_guard.find("clove cigarettes, laundromat, nobody around. she smokes."), "details")

    def test_ordinary_words_of_a_private_detail_are_not_enough(self):
        self.journal.change_life("2026-12-16", "love life", "Single. Happy to wait for the right person", private=True)
        for text in ("single origin coffee today", "happy people on the train", "waiting for the right bus"):
            self.assertEqual(privacy_guard.find(text), "", text)

    def test_a_sentence_from_the_private_chat_is_found(self):
        self.said("hey", "I burned the rice again and cried over the kitchen sink tonight")
        self.assertEqual(privacy_guard.find("so yeah. burned the rice again and cried over the kitchen sink, classic"), "phrase")

    def test_a_korean_sentence_from_the_private_chat_is_found(self):
        self.said("뭐해", "어제 새벽에 옥상에서 혼자 라면 먹다가 울었어")
        self.assertEqual(privacy_guard.find("어제 새벽에 옥상에서 혼자 라면 먹다가 잠들었다"), "phrase")

    def test_talking_about_the_same_thing_as_in_the_private_chat_is_fine(self):
        self.said("Did you watch Parasite? I loved the basement scene in Seoul", "yes, and I made coffee after it")
        for text in ("watched parasite again. the basement still gets me", "made coffee, finally awake", "seoul is freezing today"):
            self.assertEqual(privacy_guard.find(text), "", text)

    def test_a_sentence_she_already_made_public_is_fine(self):
        self.said("hey", "the old bakery downstairs finally closed its doors this morning")
        self.journal.record("2026-12-16", "the old bakery downstairs finally closed its doors this morning")
        self.assertEqual(privacy_guard.find("the old bakery downstairs finally closed its doors this morning, still sad"), "")

    def test_her_diary_private_chapters_notes_and_operator_prompts_are_private(self):
        sentence = "promised him blue curtains before winter reaches the harbour again"
        (self.dir / "private_journal.jsonl").write_text(json.dumps({"entry": sentence}) + "\nnot json\n", encoding="utf-8")
        self.assertEqual(privacy_guard.find("i " + sentence), "phrase")
        (self.dir / "private_journal.jsonl").unlink()
        self.assertEqual(privacy_guard.find("i " + sentence), "")
        self.mind.add_chapter("operator", "2026-12", sentence)
        self.assertEqual(privacy_guard.find("i " + sentence), "phrase")
        self.mind._change(lambda d: d.update(operator_chapters=[]))
        self.prompts = {"private_persona": sentence}
        self.assertEqual(privacy_guard.find("i " + sentence), "phrase")

    def test_public_chapters_and_moments_are_not_private(self):
        sentence = "sorted blue curtains before winter reaches the harbour again"
        self.mind.add_chapter("public", "2026-12", sentence)
        self.mind.add_stream({"location": "home", "activity": sentence, "private": True})
        self.assertEqual(privacy_guard.find("i " + sentence), "")

    def test_the_place_of_an_open_private_plan_is_found_but_not_of_a_public_one(self):
        plan = {"title": "a weekend away", "start_date": "2026-12-20", "end_date": "2026-12-21", "public_steps": []}
        self.mind.add_plan({**plan, "place": "Gangneung", "visibility": "private_only"})
        self.mind.add_plan({**plan, "place": "Busan", "visibility": "public_ok"})
        self.assertEqual(privacy_guard.find("packing for gangneung"), "name")
        self.assertEqual(privacy_guard.find("packing for busan"), "")

    def test_his_name_is_found_wherever_he_gave_it(self):
        self.said("my name is Tobiasz by the way")
        self.assertEqual(privacy_guard.find("tobiasz says hi"), "name")
        self.prompts = {"who_he_is": "He is Leonhard, her human. He lives in Germany and speaks English."}
        self.assertEqual(privacy_guard.find("leonhard made me laugh"), "name")
        self.assertEqual(privacy_guard.find("a german film, in English, from Germany"), "")

    def test_phone_numbers_and_mail_addresses_are_found_in_any_spelling(self):
        self.said("call me on +49 170 555 01 99 or write to some.one@example.org")
        self.assertEqual(privacy_guard.find("his number is 0049-170-5550199"), "number")
        self.assertEqual(privacy_guard.find("write to Some.One@example.org"), "address")

    def test_dates_and_round_sums_are_not_phone_numbers(self):
        self.said("rent is 1,200,000 won, due 2026-12-24")
        self.assertEqual(privacy_guard.find("1,200,000 won for a room. and it is 2026-12-24 already"), "")

    def test_private_continuity_counts_and_public_does_not(self):
        row = {"text": "Bakes sourdough bread with her neighbour every Thursday", "updated_at": "2026-12-16", "status": "open"}
        told = "sourdough bread! my neighbour bakes it every thursday"
        write_json(self.continuity.path, {"memories": {"a": {**row, "scope": "operator"}}})
        self.assertEqual(privacy_guard.find(told), "details")
        write_json(self.continuity.path, {"memories": {"a": {**row, "scope": "public"}}})
        self.assertEqual(privacy_guard.find(told), "")

    def test_someone_elses_messages_are_private_in_a_post_but_not_inside_messages(self):
        line = "honestly the surgery went badly and grandma still cannot walk"
        (self.dir / "private_dms.jsonl").write_text(json.dumps({"incoming": line, "outgoing": ""}) + "\n", encoding="utf-8")
        self.assertEqual(privacy_guard.find(line), "phrase")
        self.assertEqual(privacy_guard.find(line, direct=True), "")

    def test_an_order_may_use_what_was_just_said_about_it(self):
        draft = "the last tram home always smells like oranges and wet wool"
        self.said("write me a post about the tram", draft)
        self.assertEqual(privacy_guard.find(draft), "phrase")
        self.assertEqual(privacy_guard.find(draft, ordered=True), "")
        for n in range(2, 12):
            self.said("ok", "ok", key=str(n))
        self.assertEqual(privacy_guard.find(draft, ordered=True), "phrase")

    def test_an_order_still_may_not_give_away_a_private_detail(self):
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.assertEqual(privacy_guard.find("miso again", ordered=True), "name")

    def test_records_in_an_old_or_odd_shape_do_not_stop_the_check(self):
        write_json(self.dir / "private_life.json", {"details": {"cat": "Miso", "x": None}, "changes": ["?"]})
        write_json(self.dir / "mind_state.json", {"operator_chapters": ["text", 3], "active_plans": [None, {"place": 4}]})
        write_json(self.dir / "operator_channel.json", {"turns": {"1": None, "2": {"inbound": None}}})
        self.assertEqual(privacy_guard.find("a quiet evening"), "")

    def test_unreadable_private_records_hold_everything_back(self):
        (self.dir / "private_life.json").write_text("{broken", encoding="utf-8")
        self.assertEqual(privacy_guard.find("a quiet evening"), "unavailable")

    def test_internal_scene_scaffolding_in_photo_shows_does_not_flag_unrelated_scene(self):
        self.channel.update(
            "1",
            inbound="send a photo",
            reply="here",
            ack_sent=True,
            stage="done",
            directive={},
            result={
                "photo_shows": (
                    "Sitting on the sofa. What things in the picture look like: "
                    "clothes, as far as the frame shows them: oversized grey sweater; "
                    "sofa: wearing the dark green corduroy sweater behind the hidden studio door"
                )
            },
        )
        for n in range(2, 10):
            self.said("ok", "ok", key=str(n))

        unrelated = (
            "Standing by the window. What things in the picture look like: "
            "clothes, as far as the frame shows them: white lace top"
        )
        self.assertEqual(privacy_guard.find(unrelated, ordered=True), "")
        self.assertEqual(privacy_guard.find(unrelated, ordered=False), "")

        # Real leaked phrase or private name inside photo_shows is STILL caught.
        self.assertEqual(
            privacy_guard.find("wearing the dark green corduroy sweater behind the hidden studio door", ordered=True),
            "phrase",
        )
        self.assertEqual(
            privacy_guard.find("wearing the dark green corduroy sweater behind the hidden studio door", ordered=False),
            "phrase",
        )
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.assertEqual(
            privacy_guard.find(
                "Standing by the window with Miso. What things in the picture look like: "
                "clothes, as far as the frame shows them: white lace top",
                ordered=True,
            ),
            "name",
        )


class SendingCase(GuardCase):
    """Nothing is frozen, sent, logged or paid for once something private is found."""

    def setUp(self):
        super().setUp()
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.client = BlueskyClient()
        self.client.dry_run = False
        self.client.did = "did:plc:me"
        for p in (patch.object(self.client, "ensure_session", return_value=True), patch("agent.delivery.checkpoint"),
                  patch("agent.notifier.notifier.operational_alert")):
            self.alert = p.start()
            self.addCleanup(p.stop)
        raw = patch.object(self.client, "_xrpc_post_raw", return_value={"uri": "at://x/1", "cid": "c"})
        chat = patch.object(self.client, "chat_xrpc", return_value={"id": "m1"})
        self.raw, self.chat = raw.start(), chat.start()
        self.addCleanup(raw.stop)
        self.addCleanup(chat.stop)
        on = execution_mode("live")
        on.__enter__()
        self.addCleanup(on.__exit__, None, None, None)

    def quietly(self, call):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = call()
        self.assertNotIn("miso", out.getvalue().lower())
        return result


class TestBeforeSending(SendingCase):
    def test_every_kind_of_text_is_held_back(self):
        calls = {
            "post": lambda: self.client.publish_text_post("miso is asleep"),
            "reply": lambda: self.client.publish_reply("miso is asleep", "at://p", "c", "at://r", "c"),
            "quote": lambda: self.client.quote_post("miso is asleep", "at://p", "c"),
            "message": lambda: self.client.send_dm("convo", "miso is asleep"),
        }
        for name, call in calls.items():
            with self.subTest(name):
                self.assertEqual(self.quietly(call), {})
                self.assertEqual(self.client.held_back, "name")
        with patch.object(self.client, "upload_image_blob", return_value={"ref": 1}):
            self.assertEqual(self.quietly(lambda: self.client.publish_image_post("asleep", b"x", alt_text="Miso on a chair")), {})
        with patch.object(self.client, "xrpc_get", return_value={}):
            self.assertEqual(self.quietly(lambda: self.client.update_profile(description="miso's person")), {})
        self.raw.assert_not_called()
        self.chat.assert_not_called()
        self.assertFalse((self.dir / "outbox.json").exists())

    def test_ordinary_text_still_goes_out(self):
        self.quietly(lambda: self.client.publish_text_post("miso is asleep"))
        self.assertEqual(self.client.publish_text_post("finally some sun")["uri"], "at://x/1")
        self.assertEqual(self.client.held_back, "")

    def test_a_like_needs_no_check(self):
        with patch("agent.privacy_guard.find", side_effect=AssertionError("not text")):
            self.assertTrue(self.client.like_post("at://p", "c").get("uri"))

    def test_it_is_counted_and_the_operator_is_told_without_the_text(self):
        self.quietly(lambda: self.client.publish_text_post("miso is asleep"))
        self.alert.assert_called_once_with("private_detail_held")
        self.assertEqual(diagnostics.totals(7), {"held_name": 1})
        self.assertNotIn("miso", (self.dir / "diagnostics.json").read_text(encoding="utf-8").lower())

    def test_an_order_is_recognised_by_its_delivery_identity(self):
        draft = "the last tram home always smells like oranges and wet wool"
        self.said("write me a post about the tram", draft)
        self.client.action_identity = "operator:7"
        self.assertTrue(self.client.publish_text_post(draft).get("uri"))

    def test_a_text_frozen_earlier_is_still_recovered(self):
        """It was checked when it was frozen, and may be public already; recovery must be able to finish."""
        from agent.delivery import Outbox
        Outbox(self.dir / "outbox.json").prepare("k", "com.atproto.repo.createRecord",
                                                 {"repo": "r", "collection": POST, "rkey": "1", "record": {"text": "miso"}})
        from agent import delivery
        with patch("agent.bsky_client.bsky_client", self.client), patch.object(self.client, "xrpc_get", return_value={}), \
                patch("agent.memory_store.memory_store"):
            self.assertTrue(delivery.recover_delivery())


class TestBeforeLoggingAndPaying(GuardCase):
    def setUp(self):
        super().setUp()
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.context = SimpleNamespace(date_display="2026-12-16", local_time_display="now")

    def run_action(self, function, target, draft, **more):
        from agent import social_actions as actions
        outcome = SimpleNamespace(intent="x", target_data=target, reason="")
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            on = stack.enter_context
            client, memory = on(patch.object(actions, "bsky_client")), on(patch.object(actions, "memory_store"))
            client.can_reply_to_thread.return_value = (True, "")
            client.extract_image_urls.return_value = []
            client.has_attached_images.return_value = False
            client.extract_image_alt_texts.return_value = []
            memory.has_replied_to_notification.return_value = memory.has_replied_to_post.return_value = False
            memory.has_replied_to_dm.return_value = False
            memory.record_notification_attempt.side_effect = [1, 2]
            on(patch.object(actions, "log_tick"))
            photo = on(patch.object(actions, "_generate_reviewed_photo", return_value=(b"img", "window light", "approved")))
            for name in ("generate_post", "generate_reply", "generate_quote_post"):
                on(patch.object(actions.generator, name, return_value=(draft, "mock")))
            on(contextlib.redirect_stdout(out))
            results = [getattr(actions, function)(outcome, self.context, False, **more) for _ in range(2)]
        self.assertNotIn("miso", out.getvalue().lower())
        self.assertEqual(results[0], actions._EARLY_EXIT)
        return client, memory, photo

    def test_a_held_back_post_is_neither_logged_nor_sent(self):
        client, _, _ = self.run_action("_execute_text_post", {}, "a post.\n---\nand miso")
        client.publish_text_post.assert_not_called()

    def test_no_photo_is_made_for_a_held_back_impulse_or_scene(self):
        # Photo-first flow screens the impulse before photo generation and screens the final caption before logging/publishing.
        client, _, photo = self.run_action("_execute_image_post", {"topic_hint": "miso in the sun"}, "nice sunlight")
        photo.assert_not_called()
        client.publish_image_post.assert_not_called()

    def test_held_back_caption_after_photo_is_neither_logged_nor_published(self):
        client, _, _ = self.run_action("_execute_image_post", {"topic_hint": "window light"}, "miso in the sun")
        client.publish_image_post.assert_not_called()

    def test_no_budget_spent_when_planned_scene_contains_private_detail(self):
        from agent import social_actions as actions
        with patch.object(actions.generator, "determine_image_scene", return_value="miso sleeping on the sofa"), \
             patch.object(actions.budget_manager, "reserve") as reserve, \
             patch.object(actions.image_engine, "generate_image") as gen_img, \
             contextlib.redirect_stdout(io.StringIO()):
            img, alt, status = actions._generate_reviewed_photo("sofa light", self.context, "sofa light", 0, 1, False)
        self.assertIsNone(img)
        self.assertEqual(status, "held_back")
        reserve.assert_not_called()
        gen_img.assert_not_called()

    def test_second_frame_held_back_aborts_post_and_defers_visual_history(self):
        from agent import social_actions as actions
        outcome = SimpleNamespace(intent="x", target_data={"topic_hint": "cafe table", "photos": 2}, reason="")
        calls = [0]

        def fake_gen(*args, **kwargs):
            calls[0] += 1
            self.assertFalse(kwargs.get("record_history", True))
            if calls[0] == 1:
                kwargs["meta"]["visual_entry"] = {"scene": "cup"}
                return (b"img1", "coffee cup", "approved")
            kwargs["meta"]["found"] = "name"
            return (None, "", "held_back")

        with patch.object(actions, "bsky_client") as bsky, \
             patch.object(actions, "memory_store"), \
             patch.object(actions, "image_engine") as eng, \
             patch.object(actions, "budget_manager") as budget, \
             patch.object(actions, "log_tick") as log_tick, \
             patch.object(actions, "_generate_reviewed_photo", side_effect=fake_gen), \
             contextlib.redirect_stdout(io.StringIO()):
            budget.can_generate_image.return_value = (True, "ok")
            res = actions._execute_image_post(outcome, self.context, False)
        self.assertEqual(res, actions._EARLY_EXIT)
        bsky.publish_image_post.assert_not_called()
        eng.record_visual_entry.assert_not_called()
        self.assertEqual(log_tick.call_args.args[0]["details"], {"status": "held_back", "found": "name"})

    def test_a_held_back_reply_is_tried_twice_and_then_closed(self):
        client, memory, _ = self.run_action("_execute_reply_comment", {"notification": {"uri": "at://n"}, "text": "hi"}, "miso says hi", auth_ok=True)
        client.publish_reply.assert_not_called()
        self.assertEqual(memory.mark_notification_handled.call_count, 1)

    def test_held_back_comments_and_quotes_are_not_logged(self):
        post = {"post": {"uri": "at://p", "record": {"text": "hi"}}}
        for function in ("_execute_browse_reply", "_execute_quote"):
            client, _, _ = self.run_action(function, post, "miso says hi")
            client.publish_reply.assert_not_called()
            client.quote_post.assert_not_called()


class TestHisOrders(GuardCase):
    def setUp(self):
        super().setUp()
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.context = SimpleNamespace(date_display="2026-12-16", local_time_display="now")

    def test_an_ordered_photo_is_not_paid_for_when_its_caption_is_held_back(self):
        from agent.generator import generator
        from agent.notifier import OperatorNotifier
        with patch.object(generator, "generate_post", return_value=("miso in the sun", "mock")), \
                patch.object(generator, "determine_image_scene") as scene, patch("agent.bsky_client.bsky_client") as client:
            result = OperatorNotifier()._directive_image_post({}, self.context, False, False, "", {"success": False})
        self.assertFalse(result["success"])
        scene.assert_not_called()
        client.publish_image_post.assert_not_called()

    def test_an_ordered_reply_that_is_held_back_ends_the_search(self):
        """Otherwise she would draft an answer to every post in turn, each one paid for."""
        from agent.generator import generator
        from agent.notifier import OperatorNotifier
        notifs = [{"reason": "mention", "uri": f"at://{n}", "cid": "c", "author": {"handle": "a.b"}, "record": {"text": "hi"}} for n in range(5)]
        with patch.object(generator, "generate_reply", return_value=("miso says hi", "mock")) as draft, \
                patch("agent.bsky_client.bsky_client") as client, patch("agent.memory_store.memory_store") as memory, \
                patch("agent.recency.post_recency", return_value="recent"):
            memory.has_replied_to_notification.return_value = memory.has_replied_to_post.return_value = False
            client.list_notifications.return_value = notifs
            client.get_discovery_feed.return_value = [{"post": {"uri": f"at://f{n}", "cid": "c", "record": {"text": "hi"}}} for n in range(5)]
            client.can_reply_to_thread.return_value = (True, "")
            client.publish_reply.return_value = {}
            client.held_back = "name"
            notifier = OperatorNotifier()
            with patch.object(notifier, "report_to_operator") as report:
                result = notifier._directive_reply({}, self.context, False, False, "", {"success": False})
        self.assertFalse(result["success"])
        self.assertEqual(draft.call_count, 1)
        report.assert_called_once()


class TestNameAndBirthday(unittest.TestCase):
    """Her name and birthday are authored and fixed. A slip is only noted: wording can be a joke or a quote."""
    TODAY = dt.date(2026, 12, 16)

    def check(self, text, today=None):
        from agent.validator import canon_conflict
        return canon_conflict(text, today or self.TODAY)

    def test_another_name_is_noted(self):
        for text in ("hi, my name is Mina", "My name’s Sora.", "제 이름은 민지예요", "i'm mina, 25, seoul"):
            self.assertEqual(self.check(text), "canon_name", text)

    def test_her_own_name_in_any_spelling_is_fine(self):
        for text in ("my name is Mira", "my name is Ha Mira", "my name is mira.", "내 이름은 미라이야", "제 이름은 하미라입니다", "i'm mira, 25"):
            self.assertEqual(self.check(text), "", text)

    def test_another_birthday_is_noted(self):
        for text in ("my birthday is March 3", "my birthday's on 12 May", "it's my birthday today!", "i was born in 1998", "내 생일은 5월 2일", "오늘 내 생일이야"):
            self.assertEqual(self.check(text), "canon_birthday", text)

    def test_her_real_birthday_is_fine(self):
        for text in ("my birthday is March 9", "my birthday was 9 March", "my birthday is on mar 9th", "i was born in 1999", "내 생일은 3월 9일"):
            self.assertEqual(self.check(text), "", text)
        self.assertEqual(self.check("it's my birthday today!", dt.date(2026, 3, 9)), "")

    def test_her_old_birthday_is_now_another_one(self):
        for text in ("my birthday is October 23", "내 생일은 10월 23일"):
            self.assertEqual(self.check(text), "canon_birthday", text)
        self.assertEqual(self.check("it's my birthday today!", dt.date(2026, 10, 23)), "canon_birthday")

    def test_ordinary_sentences_are_not_noted(self):
        for text in ("my name is on the list again", "my name is always spelled wrong", "my birthday is months away", "it's my mom's birthday today",
                     "i'm tired, cold, hungry", "i'm fine, 25 minutes to go", "she was born in 1998", "his name is Mina", "i was born in the wrong city"):
            self.assertEqual(self.check(text), "", text)


class TestCanonWhenSending(SendingCase):
    def test_the_text_still_goes_out_and_is_counted(self):
        self.assertTrue(self.client.publish_text_post("my name is Mina").get("uri"))
        self.assertEqual(diagnostics.totals(7), {"canon_name": 1})
        self.alert.assert_not_called()


class TestDiagnostics(GuardCase):
    def test_only_known_names_are_counted(self):
        diagnostics.count("held_name")
        diagnostics.count("a private sentence")
        self.assertEqual(diagnostics.totals(7), {"held_name": 1})

    def test_old_days_are_dropped(self):
        write_json(self.dir / "diagnostics.json", {"days": {"2020-01-01": {"held_name": 4}}})
        diagnostics.count("held_phrase")
        self.assertEqual(list(read_json(self.dir / "diagnostics.json", {})["days"].values()), [{"held_phrase": 1}])

    def test_a_damaged_file_never_stops_her(self):
        (self.dir / "diagnostics.json").write_text("{", encoding="utf-8")
        self.assertEqual(diagnostics.totals(7), {})
        diagnostics.count("held_name")
        self.assertEqual(diagnostics.totals(7), {"held_name": 1})


class TestStatCache(GuardCase):
    def test_unchanged_files_are_not_reread_or_retokenized(self):
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.assertEqual(privacy_guard.screen("quiet afternoon walk", dry_run=True), "")

        with patch.object(self.journal, "_load_private", side_effect=AssertionError("re-read private life")), \
             patch.object(self.mind, "load", side_effect=AssertionError("re-read mind")), \
             patch.object(self.channel, "load", side_effect=AssertionError("re-read channel")), \
             patch.object(self.continuity, "load", side_effect=AssertionError("re-read continuity")), \
             patch("agent.privacy_guard._names", side_effect=AssertionError("re-tokenized names")):
            self.assertEqual(privacy_guard.screen("another quiet walk", dry_run=True), "")
            self.assertEqual(privacy_guard.find("miso jumped on the table"), "name")

    def test_cache_invalidates_on_edit_addition_deletion_and_root_change(self):
        self.assertEqual(privacy_guard.find("a quiet evening"), "")

        # File edit
        self.journal.change_life("2026-12-16", "cat", "a grey cat named Miso", private=True)
        self.assertEqual(privacy_guard.find("miso is here"), "name")

        # File addition
        sentence = "kept the brass key under the blue flower pot outside"
        journal_path = self.dir / "private_journal.jsonl"
        journal_path.write_text(json.dumps({"entry": sentence}) + "\n", encoding="utf-8")
        self.assertEqual(privacy_guard.find("i " + sentence), "phrase")

        # File deletion
        journal_path.unlink()
        self.assertEqual(privacy_guard.find("i " + sentence), "")

        # Persona / directory root change
        with tempfile.TemporaryDirectory() as other_tmp:
            other_dir = pathlib.Path(other_tmp)
            other_journal = LifeJournal(other_dir / "life.json")
            other_mind = MindStateStore(other_dir / "mind_state.json")
            other_channel = OperatorChannel(other_dir / "operator_channel.json", persist=lambda: None)
            other_continuity = ContinuityStore(other_dir / "continuity.json")
            other_journal.change_life("2026-12-16", "dog", "a tiny dog named Biscuit", private=True)
            with patch("agent.life.journal", lambda: other_journal), \
                 patch("agent.mind_state.mind_store", lambda: other_mind), \
                 patch("agent.operator_channel.OperatorChannel", lambda: other_channel), \
                 patch("agent.continuity.ContinuityStore", lambda: other_continuity), \
                 patch("agent.vault.vault.vault_dir", other_dir):
                self.assertEqual(privacy_guard.find("miso is here"), "")
                self.assertEqual(privacy_guard.find("biscuit is here"), "name")


if __name__ == "__main__":
    unittest.main()
