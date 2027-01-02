import contextlib
import datetime as dt
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.config import config
from agent.context_engine import build_environment_context
from agent.generator import generator
from agent.notifier import OperatorNotifier
from agent.operator_channel import OperatorChannel
from agent.runtime import execution_mode


class TestOperatorChannel(unittest.TestCase):
    def test_selfie_authorization_carries_runtime_capability_and_image_type(self):
        message="please post a selfie"
        answer={"mode":"execute","action_type":"PUBLISH_IMAGE_POST","confidence":1,
                "authorization_quote":message,"image_kind":"selfie"}
        with patch.object(generator,"_call_llm",return_value=(json.dumps(answer),"mock")) as call:
            directive=generator.parse_operator_directive(message)
        self.assertTrue(directive["is_order"])
        self.assertEqual(directive["image_kind"],"selfie")
        packet=json.loads(call.call_args.args[1])
        self.assertIn("canonical face references",packet["capabilities"]["PUBLISH_IMAGE_POST"])
        with patch.object(generator,"_call_llm",return_value=("i'll make one, my human","mock")) as reply:
            generator.generate_operator_reply(message,self.context,directive)
        # The reply goes as a conversation: what she can do is context in her instructions.
        self.assertIn(json.dumps(packet["capabilities"],ensure_ascii=False),reply.call_args.args[0])
        self.assertEqual(reply.call_args.args[1],message)

    def test_selfie_scene_cannot_silently_switch_to_pov(self):
        for is_selfie, accepted in ((False,False),(True,True)):
            with patch.object(generator,"_call_llm",return_value=(json.dumps({"description":"a fictional portrait","is_selfie":is_selfie}),"mock")):
                scene=generator.determine_image_scene("a quiet frame",self.context,image_kind="selfie")
            self.assertEqual(bool(scene),accepted)

    def test_explicit_selfie_reaches_image_pipeline_and_receipt(self):
        from agent.bsky_client import bsky_client
        from agent.budget_manager import budget_manager
        from agent.image_engine import image_engine
        generator.last_scene={"is_selfie":True}
        with patch.object(bsky_client,"ensure_session"), \
             patch.object(generator,"generate_post",return_value=("a quiet frame","mock")), \
             patch.object(generator,"determine_image_scene",return_value="fictional portrait") as scene, \
             patch.object(budget_manager,"can_generate_image",return_value=(True,"")), \
             patch.object(budget_manager,"reserve",return_value="test-reservation"), \
             patch.object(image_engine,"generate_image",return_value=(b"image","prompt","")) as image, \
             patch.object(generator,"review_image",return_value=(True,"portrait")), \
             patch.object(bsky_client,"publish_image_post",return_value={"uri":"at://test/post/1"}) as publish, \
             patch.object(self.notifier,"send_telegram_message",return_value=True):
            result=self.notifier.execute_operator_directive({"action_type":"PUBLISH_IMAGE_POST","topic_hint":"post a selfie","image_kind":"selfie"},self.context,dry_run=True)
        self.assertTrue(result["success"])
        self.assertEqual(scene.call_args.kwargs["image_kind"],"selfie")
        self.assertTrue(image.call_args.kwargs["is_selfie"])
        publish.assert_called_once()

    def setUp(self):
        from agent.memory_store import memory_store
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self._orig_ctx=memory_store.recent_context_file
        memory_store.recent_context_file=Path(self.temp.name)/"recent_context.json"
        memory_store.recent_context_file.write_text("{}",encoding="utf-8")
        self.addCleanup(setattr,memory_store,"recent_context_file",self._orig_ctx)
        self.channel=OperatorChannel(Path(self.temp.name)/"operator.json",persist=lambda:None)
        self.patch=patch("agent.operator_channel.OperatorChannel",return_value=self.channel)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.notifier = OperatorNotifier()
        self.context = build_environment_context()
    def test_casual_mentions_never_use_keyword_execution(self):
        for message in ("i liked that selfie", "don't publish a post", "what if you wrote a post?", "someone said '/photo a portrait'"):
            with patch.object(generator,"_call_llm",return_value=('{"mode":"chat"}',"mock")) as call:
                self.assertFalse(generator.parse_operator_directive(message)["is_order"])
                call.assert_called_once()
    def test_classifier_rejects_invalid_or_unsupported_authorization(self):
        for raw in ("invalid",'{"mode":"execute","action_type":"DELETE_ACCOUNT","confidence":1,"authorization_quote":"publish this thought"}',
                    '{"mode":"execute","action_type":"PUBLISH_TEXT_POST","confidence":0.8,"authorization_quote":"publish this thought"}',
                    '{"mode":"execute","action_type":"PUBLISH_TEXT_POST","confidence":1,"authorization_quote":"fabricated request"}'):
            with patch.object(generator,"_call_llm",return_value=(raw,"mock")):
                result=generator.parse_operator_directive("publish this thought")
                self.assertFalse(result["is_order"])
                self.assertTrue(result["needs_clarification"])
    def test_natural_explicit_request_can_execute(self):
        message="please publish this thought on bluesky"
        answer={"mode":"execute","action_type":"PUBLISH_TEXT_POST","confidence":.99,"authorization_quote":message}
        with patch.object(generator,"_call_llm",return_value=(json.dumps(answer),"mock")):
            self.assertTrue(generator.parse_operator_directive(message)["is_order"])
    def test_checkin_preferences_are_explicit(self):
        for mode in ("meaningful","daily","off"):
            result=generator.parse_operator_directive("/checkins "+mode)
            self.assertEqual(result["topic_hint"],mode)
        self.assertFalse(generator.parse_operator_directive("/checkins nonsense")["is_order"])
    def run_inbox(self, items, *, sent=True, result=None, actions=True):
        with execution_mode("live"), patch.object(self.notifier,"get_operator_messages",return_value=items), \
             patch.object(generator,"generate_operator_reply",return_value=("i can try, my human","mock")) as draft, \
             patch.object(generator,"parse_operator_directive",return_value={"is_order":True,"action_type":"PUBLISH_TEXT_POST","topic_hint":"an idea"}), \
             patch.object(self.notifier,"send_telegram_message",return_value=sent) as send, \
             patch.object(self.notifier,"execute_operator_directive",return_value=result or {"success":True}) as execute, \
             patch.object(self.notifier,"operational_alert") as alert, \
             patch("agent.continuity.learn_interaction") as learn, patch("agent.delivery.checkpoint"):
            count=self.notifier.process_operator_inbox(self.context,actions_available=actions)
        return count,draft,send,execute,learn,alert
    def test_the_life_command_shows_her_people(self):
        from agent.mind_state import MindStateStore
        store = MindStateStore(Path(self.temp.name) / "mind_state.json")
        store.change_people([{"id": None, "name": "Mirae", "who": "old school friend"}])
        with execution_mode("live"), patch.object(self.notifier, "get_operator_messages", return_value=[{"update_id": 41, "text": "/life"}]), \
             patch.object(generator, "generate_operator_reply", return_value=("ok", "mock")), patch("agent.mind_state.mind_store", return_value=store), \
             patch.object(self.notifier, "send_telegram_message", return_value=True) as send, \
             patch("agent.continuity.learn_interaction"), patch("agent.delivery.checkpoint"):
            self.notifier.process_operator_inbox(self.context)
        self.assertIn("Mirae (old school friend)", " ".join(str(c.args[0]) for c in send.call_args_list))

    def test_indirect_photo_requests_and_no_false_promises_are_in_the_prompts(self):
        answer = {"mode": "execute", "action_type": "SEND_PRIVATE_PHOTO", "confidence": 0.92, "authorization_quote": "let me see"}
        with patch.object(generator, "_call_llm", return_value=(json.dumps(answer), "mock")) as call:
            directive = generator.parse_operator_directive("let me see 😏")
        self.assertEqual(directive["action_type"], "SEND_PRIVATE_PHOTO")
        self.assertIn("'i want to see you'", call.call_args.args[0])
        with patch.object(generator, "_call_llm", return_value=("i miss you too", "mock")) as call:
            generator.generate_operator_reply("i miss you", self.context, {"is_order": False})
        self.assertIn("never say one is coming", call.call_args.args[0])

    def test_photo_he_sends_is_seen_but_never_authorizes_anything(self):
        item = {"update_id": 40, "text": "", "photo_file_id": "FILE"}
        with execution_mode("live"), patch.object(self.notifier, "get_operator_messages", return_value=[item]), \
             patch.object(self.notifier, "_download_telegram_file", return_value=b"jpeg") as download, \
             patch.object(generator, "describe_operator_photo", return_value="a grey cat asleep on a sofa"), \
             patch.object(generator, "parse_operator_directive") as parse, \
             patch.object(generator, "generate_operator_reply", return_value=("cute!!", "mock")) as draft, \
             patch.object(self.notifier, "send_telegram_message", return_value=True), \
             patch.object(self.notifier, "execute_operator_directive") as execute, \
             patch("agent.continuity.learn_interaction"), patch("agent.delivery.checkpoint"):
            self.assertEqual(self.notifier.process_operator_inbox(self.context), 1)
        download.assert_called_once_with("FILE")
        parse.assert_not_called()
        execute.assert_not_called()
        heard = draft.call_args.args[0]
        self.assertIn("a grey cat asleep on a sofa", heard)
        self.assertFalse(draft.call_args.kwargs["directive"]["is_order"])

    def test_photo_that_cannot_be_opened_is_still_acknowledged(self):
        with patch.object(self.notifier, "_download_telegram_file", return_value=None):
            heard = self.notifier._with_photo("look", "FILE", False)
        self.assertTrue(heard.startswith("look\n"))
        self.assertIn("would not open", heard)
        self.assertEqual(self.notifier._with_photo("just text", None, False), "just text")

    def test_photo_file_id_picks_a_usable_size(self):
        from agent.notifier import _photo_file_id
        msg = {"photo": [{"file_id": "s", "width": 90, "height": 120}, {"file_id": "m", "width": 960, "height": 1280},
                         {"file_id": "xl", "width": 2560, "height": 1920}]}
        self.assertEqual(_photo_file_id(msg), "m")
        self.assertEqual(_photo_file_id({"document": {"file_id": "d", "mime_type": "image/png", "file_size": 1000}}), "d")
        self.assertIsNone(_photo_file_id({"document": {"file_id": "p", "mime_type": "application/pdf"}}))
        self.assertIsNone(_photo_file_id({"text": "hi"}))

    def test_photo_is_described_only_by_the_vision_model(self):
        from agent.config import config
        with patch.object(generator, "_call_llm", return_value=('{"description": "a cat"}', "m")) as call:
            self.assertEqual(generator.describe_operator_photo(b"not really an image", "my cat"), "a cat")
        self.assertEqual(call.call_args.kwargs["model_override"], config.primary_text_model)
        with patch.object(generator, "_call_llm", return_value=("I can't help with that.", "m")):
            self.assertEqual(generator.describe_operator_photo(b"x"), "")

    def test_failed_ack_reuses_frozen_reply_and_does_not_execute(self):
        item={"update_id":10,"text":"private request"}
        first=self.run_inbox([item],sent=False)
        self.assertEqual(first[0], 0)
        first[3].assert_not_called()
        second=self.run_inbox([item])
        second[1].assert_not_called()
        second[3].assert_called_once()
        self.assertEqual(first[2].call_args.args[0],second[2].call_args.args[0])
    def test_completed_command_not_reexecuted_after_restart(self):
        item={"update_id":11,"text":"private request"}
        self.run_inbox([item])
        replay=self.run_inbox([item])
        replay[1].assert_not_called()
        replay[2].assert_not_called()
        replay[3].assert_not_called()
    def test_interrupted_command_is_held_and_can_be_resolved_without_retry(self):
        self.channel.update("12",inbound="secret",reply="ack",ack_sent=True,stage="running",directive={"is_order":True})
        result=self.run_inbox([{"update_id":12,"text":"secret"}])
        result[3].assert_not_called()
        result[5].assert_called_once()
        self.channel.resolve("12","verified delivery receipt")
        result=self.run_inbox([{"update_id":12,"text":"secret"}])
        result[3].assert_not_called()
    def test_failed_command_is_not_automatically_retried(self):
        item={"update_id":13,"text":"private request"}
        first=self.run_inbox([item],result={"success":False})
        first[5].assert_called_once()
        self.run_inbox([item])[3].assert_not_called()
    def test_unavailable_bluesky_keeps_private_response_but_blocks_action(self):
        result=self.run_inbox([{"update_id":14,"text":"private request"}],actions=False)
        result[2].assert_called_once()
        result[3].assert_not_called()
        self.assertFalse(result[1].call_args.kwargs["directive"]["execution_available"])
    def test_operator_learning_stays_in_operator_scope(self):
        result=self.run_inbox([{"update_id":15,"text":"private preference"}])
        self.assertEqual(result[4].call_args.kwargs["scope"],"operator")
    def test_private_logs_do_not_print_messages_without_token(self):
        output=io.StringIO()
        with execution_mode("live"), patch.object(config,"telegram_bot_token",""), patch.object(self.notifier,"bot_token",""), patch.object(self.notifier,"_log_to_outbox"), contextlib.redirect_stdout(output):
            self.notifier.send_telegram_message("unique private marker",dry_run=False)
        self.assertNotIn("unique private marker",output.getvalue())
    def test_operator_reply_retrieves_private_history(self):
        self.channel.update("1",inbound="private favorite film",reply="understood",ack_sent=True,stage="done")
        with patch.object(generator,"_call_llm",return_value=("i remember","mock")) as call:
            generator.generate_operator_reply("remember?",self.context)
        self.assertIn({"role":"user","content":"private favorite film"},call.call_args_list[0].kwargs["turns"])
        self.assertIn("reported as they are",call.call_args_list[0].args[0])
    def test_off_suppresses_personal_notes_and_alerts_are_only_kept(self):
        self.channel.setting("off")
        with patch.object(generator,"generate_daily_report") as report, patch.object(self.notifier,"send_telegram_message",return_value=True) as send:
            self.assertFalse(self.notifier.bond_facts()["can_message_him"])
            self.assertTrue(self.notifier.operational_alert("authentication_failed"))
            report.assert_not_called()
            send.assert_not_called()
        self.assertEqual([v["code"] for v in self.channel.load()["alerts"].values()],["authentication_failed"])
    def test_no_like_success_without_receipt(self):
        from agent.bsky_client import bsky_client
        with patch.object(bsky_client,"ensure_session"),patch.object(bsky_client,"get_discovery_feed",return_value=[{"post":{"uri":"at://test","cid":"cid","record":{"createdAt":dt.datetime.now(dt.UTC).isoformat()}}}]),patch.object(bsky_client,"like_post",return_value={}),patch.object(self.notifier,"send_telegram_message") as send:
            result=self.notifier.execute_operator_directive({"action_type":"BROWSE_AND_LIKE"},self.context,dry_run=True)
        self.assertFalse(result["success"])
        self.assertIn("not confirmed", send.call_args.args[0])  # he hears that it failed, never "done"

    def pending_reply(self):
        self.channel.update("10",inbound="reply to someone else's post",reply="shall i choose?",
            directive={"needs_clarification":True,"pending_action":"BROWSE_AND_REPLY"},
            stage="done",ack_sent=True,created_at=dt.datetime.now(dt.UTC).isoformat())

    def test_delegated_choice_continues_only_exact_pending_action(self):
        self.pending_reply()
        answer={"mode":"continue","pending_id":"10","action_type":"BROWSE_AND_REPLY",
                "confidence":1,"authorization_quote":"your choice"}
        with patch.object(generator,"_call_llm",return_value=(json.dumps(answer),"mock")) as call:
            result=generator.parse_operator_directive("your choice")
        self.assertTrue(result["is_order"])
        self.assertEqual(result["continued_request_id"],"10")
        self.assertIn("reply to someone else's post",result["topic_hint"])
        self.assertEqual(json.loads(call.call_args.args[1])["pending_request"]["id"],"10")
        for field,value in (("pending_id","other"),("action_type","PUBLISH_IMAGE_POST"),("authorization_quote","made up")):
            with patch.object(generator,"_call_llm",return_value=(json.dumps({**answer,field:value}),"mock")):
                self.assertFalse(generator.parse_operator_directive("your choice")["is_order"])

    def test_expired_completed_or_intervening_chat_cannot_be_continued(self):
        self.pending_reply()
        self.channel.update("10",created_at=(dt.datetime.now(dt.UTC)-dt.timedelta(days=2)).isoformat())
        self.assertIsNone(self.channel.pending_request())
        self.pending_reply()
        self.channel.update("11",stage="done",ack_sent=True,directive={"is_order":False},inbound="never mind")
        self.assertIsNone(self.channel.pending_request())
        answer={"mode":"continue","pending_id":"10","action_type":"BROWSE_AND_REPLY","confidence":1,"authorization_quote":"yes"}
        with patch.object(generator,"_call_llm",return_value=(json.dumps(answer),"mock")):
            self.assertFalse(generator.parse_operator_directive("yes")["is_order"])
        self.channel.update("11",directive={"is_order":True,"action_type":"BROWSE_AND_REPLY"})
        self.assertIsNone(self.channel.pending_request())

    def test_cancelled_request_does_not_execute(self):
        self.pending_reply()
        with patch.object(generator,"_call_llm",return_value=('{"mode":"chat"}',"mock")):
            self.assertFalse(generator.parse_operator_directive("don't do it")["is_order"])

    def test_browse_request_can_execute_without_supplied_post(self):
        message="please answer someone else's post"
        answer={"mode":"execute","action_type":"BROWSE_AND_REPLY","confidence":1,"authorization_quote":message}
        with patch.object(generator,"_call_llm",return_value=(json.dumps(answer),"mock")):
            self.assertEqual(generator.parse_operator_directive(message)["action_type"],"BROWSE_AND_REPLY")
        with patch.object(generator,"_call_llm",return_value=("i'll look for a conversation", "mock")) as call:
            generator.generate_operator_reply(message,self.context,{"is_order":True,"action_type":"BROWSE_AND_REPLY"})
        self.assertIn("browsing Bluesky notifications and the feed",call.call_args.args[0])

    def test_fenced_json_and_null_image_kind_in_directive(self):
        message="Please post an image on Bluesky"
        fenced="```json\n"+json.dumps({
            "mode":"execute",
            "action_type":"PUBLISH_IMAGE_POST",
            "confidence":0.99,
            "authorization_quote":"post an image on bluesky",
            "image_kind":None,
        })+"\n```"
        with patch.object(generator,"_call_llm",return_value=(fenced,"mock")):
            directive=generator.parse_operator_directive(message)
        self.assertTrue(directive["is_order"])
        self.assertEqual(directive["action_type"],"PUBLISH_IMAGE_POST")
        self.assertEqual(directive["image_kind"],"unspecified")

    def test_clarification_preserves_pending_image_action_for_confirmation(self):
        # When the operator asks 'post a picture', even if confidence is 0.90 or mode is clarify, she acts directly.
        for mode_val, conf_val in (("execute", 0.90), ("clarify", 0.90)):
            direct_raw = json.dumps({
                "mode": mode_val,
                "action_type": "PUBLISH_IMAGE_POST",
                "confidence": conf_val,
                "authorization_quote": "post a picture",
                "image_kind": "unspecified",
            })
            with patch.object(generator, "_call_llm", return_value=(direct_raw, "mock")):
                direct_res = generator.parse_operator_directive("post a picture")
            self.assertTrue(direct_res["is_order"])
            self.assertEqual(direct_res["action_type"], "PUBLISH_IMAGE_POST")

        # Only low-confidence (< 0.85) ambiguous requests hold as pending clarification.
        first_msg="maybe post a selfie?"
        clarify_raw=json.dumps({
            "mode":"clarify",
            "action_type":"PUBLISH_IMAGE_POST",
            "confidence":0.80,
            "authorization_quote":"post a selfie",
            "image_kind":"selfie",
        })
        with patch.object(generator,"_call_llm",return_value=(clarify_raw,"mock")):
            d1=generator.parse_operator_directive(first_msg)
        self.assertFalse(d1["is_order"])
        self.assertTrue(d1["needs_clarification"])
        self.assertEqual(d1.get("pending_action"),"PUBLISH_IMAGE_POST")
        self.assertEqual(d1.get("image_kind"),"selfie")

        self.channel.update(
            "42",
            inbound=first_msg,
            reply="do you want me to generate and post a selfie now, my human?",
            directive=d1,
            stage="done",
            ack_sent=True,
            created_at=dt.datetime.now(dt.UTC).isoformat(),
        )
        pending=self.channel.pending_request()
        self.assertIsNotNone(pending)
        self.assertEqual(pending["action_type"],"PUBLISH_IMAGE_POST")
        self.assertEqual(pending["image_kind"],"selfie")

        confirm_raw=json.dumps({
            "mode":"continue",
            "pending_id":42,
            "action_type":"PUBLISH_IMAGE_POST",
            "confidence":0.99,
            "authorization_quote":"yes",
            "image_kind":None,
        })
        with patch.object(generator,"_call_llm",return_value=(confirm_raw,"mock")):
            d2=generator.parse_operator_directive("yes")
        self.assertTrue(d2["is_order"])
        self.assertEqual(d2["action_type"],"PUBLISH_IMAGE_POST")
        self.assertEqual(d2["image_kind"],"selfie")
        self.assertEqual(d2["continued_request_id"],"42")

    def test_operator_multi_photo_directive_generates_and_publishes_multiple_images(self):
        from agent.bsky_client import bsky_client
        from agent.budget_manager import budget_manager
        from agent.image_engine import image_engine
        msg = "Make a post about your last trip and attach a few photos from there"
        raw_over = json.dumps({
            "mode": "execute",
            "action_type": "PUBLISH_IMAGE_POST",
            "confidence": 0.99,
            "authorization_quote": "Make a post about your last trip and attach a few photos",
            "image_kind": "pov",
            "photos": 5,
        })
        with patch.object(generator, "_call_llm", return_value=(raw_over, "mock")):
            parsed = generator.parse_operator_directive(msg)
        self.assertEqual(parsed["photos"], 3)

        raw_two = json.dumps({
            "mode": "execute",
            "action_type": "PUBLISH_IMAGE_POST",
            "confidence": 0.99,
            "authorization_quote": msg,
            "image_kind": "pov",
            "photos": 2,
        })
        with patch.object(generator, "_call_llm", return_value=(raw_two, "mock")):
            directive = generator.parse_operator_directive(msg)
        self.assertEqual(directive["photos"], 2)

        generator.last_scene = {"is_selfie": False}
        with patch.object(bsky_client, "ensure_session"), \
             patch.object(generator, "generate_post", return_value=("day trip across town", "mock")), \
             patch.object(generator, "determine_image_scene", side_effect=["train window view", "harbor walkway"]) as scene, \
             patch.object(budget_manager, "can_generate_image", return_value=(True, "")), \
             patch.object(budget_manager, "reserve", side_effect=["res-1", "res-2"]), \
             patch.object(image_engine, "generate_image", side_effect=[(b"img1", "p1", ""), (b"img2", "p2", "")]), \
             patch.object(generator, "review_image", side_effect=[(True, "alt 1"), (True, "alt 2")]), \
             patch.object(bsky_client, "publish_image_post", return_value={"uri": "at://test/post/trip1"}) as publish, \
             patch.object(self.notifier, "send_telegram_message", return_value=True):
            result = self.notifier.execute_operator_directive(directive, self.context, dry_run=True)

        self.assertTrue(result["success"])
        self.assertEqual(result["photos"], 2)
        self.assertEqual(scene.call_count, 2)
        publish.assert_called_once_with("day trip across town", [b"img1", b"img2"], alt_text=["alt 1", "alt 2"])

    def test_pending_continuation_preserves_original_request_when_classifier_returns_execute(self):
        first_msg = "Write it as a short day trip and generate them"
        d1 = {"needs_clarification": True, "pending_action": "PUBLISH_IMAGE_POST", "image_kind": "pov", "photos": 3}
        self.channel.update(
            "77",
            inbound=first_msg,
            reply="pov trip shots?",
            directive=d1,
            stage="done",
            ack_sent=True,
            created_at=dt.datetime.now(dt.UTC).isoformat(),
        )
        follow = "Just post them"
        reply_json = json.dumps({
            "mode": "execute",
            "pending_id": "77",
            "action_type": "PUBLISH_IMAGE_POST",
            "confidence": 0.99,
            "authorization_quote": follow,
            "image_kind": None,
        })
        with patch.object(generator, "_call_llm", return_value=(reply_json, "mock")):
            d2 = generator.parse_operator_directive(follow)
        self.assertTrue(d2["is_order"])
        self.assertEqual(d2["continued_request_id"], "77")
        self.assertIn(first_msg, d2["topic_hint"])
        self.assertIn(follow, d2["topic_hint"])
        self.assertEqual(d2["image_kind"], "pov")
        self.assertEqual(d2["photos"], 3)

    def test_operator_reply_for_authorized_order_knows_it_goes_ahead_and_is_not_done_yet(self):
        with patch.object(generator, "_call_llm", return_value=("on it, my human.", "mock")) as call:
            generator.generate_operator_reply(
                "Make a post about your last trip",
                self.context,
                {"is_order": True, "action_type": "PUBLISH_IMAGE_POST", "execution_available": True},
            )
        instructions = call.call_args.args[0]
        self.assertIn("It has not happened yet, so don't say it has", instructions)
        self.assertIn("without waiting for another answer from him", instructions)

    def test_picture_request_without_publication_word_stays_private(self):
        message = "more pics please"
        answer = {"mode": "execute", "action_type": "PUBLISH_IMAGE_POST", "confidence": 0.97, "authorization_quote": message}
        with patch.object(generator, "_call_llm", return_value=(json.dumps(answer), "mock")):
            self.assertEqual(generator.parse_operator_directive(message)["action_type"], "SEND_PRIVATE_PHOTO")
        posted = "post a photo of your coffee on bluesky"
        answer = {**answer, "authorization_quote": posted}
        with patch.object(generator, "_call_llm", return_value=(json.dumps(answer), "mock")):
            self.assertEqual(generator.parse_operator_directive(posted)["action_type"], "PUBLISH_IMAGE_POST")

    def test_directive_parser_sees_recent_conversation_for_follow_ups(self):
        history = [{"inbound": "send me a bathroom selfie", "reply": "one sec", "result": {"success": False, "action_type": "SEND_PRIVATE_PHOTO"}}]
        answer = {"mode": "execute", "action_type": "SEND_PRIVATE_PHOTO", "confidence": 0.95, "authorization_quote": "send it again"}
        with patch.object(self.channel, "history", return_value=history), \
             patch.object(generator, "_call_llm", return_value=(json.dumps(answer), "mock")) as call:
            directive = generator.parse_operator_directive("send it again")
        payload = json.loads(call.call_args.args[1])
        self.assertEqual(payload["recent_private_conversation"][0]["he_said"], "send me a bathroom selfie")
        self.assertEqual(payload["recent_private_conversation"][0]["action"], "SEND_PRIVATE_PHOTO")
        self.assertTrue(directive["is_order"])
        self.assertIn("never authorizes anything by itself", call.call_args.args[0])

    def test_private_scene_sees_recent_conversation_for_follow_ups(self):
        from agent.context_engine import build_environment_context
        history = [{"inbound": "a bikini selfie by the window", "reply": "ok", "result": {"success": True, "action_type": "SEND_PRIVATE_PHOTO"}}]
        scene = {"description": "bikini selfie by the window", "is_selfie": True, "location": None, "place": "Seoul"}
        with patch.object(self.channel, "history", return_value=history), \
             patch.object(generator, "_call_llm", return_value=(json.dumps(scene), "mock")) as call:
            generator.determine_image_scene("send it again", build_environment_context(), hint="send it again",
                                            image_kind="selfie", private_only=True)
        payload = json.loads(call.call_args.args[1])
        self.assertEqual(payload["recent_private_conversation"][0]["he_said"], "a bikini selfie by the window")
        self.assertIn("follow-up", call.call_args.args[0])
        with patch.object(generator, "_call_llm", return_value=(json.dumps(scene), "mock")) as call:
            generator.determine_image_scene("a coffee", build_environment_context(), hint="a coffee")
        self.assertNotIn("recent_private_conversation", json.loads(call.call_args.args[1]))

    def test_selfie_scene_gets_her_feelings_and_returns_an_expression(self):
        from agent.context_engine import build_environment_context
        scene = {"description": "selfie in the kitchen", "is_selfie": True, "location": None, "place": "Seoul",
                 "expression": "red-rimmed eyes, no smile"}
        with patch("agent.state_manager.StateManager.feelings_text", return_value="quite sad (he is leaving)"), \
             patch.object(generator, "_call_llm", return_value=(json.dumps(scene), "mock")) as call:
            generator.determine_image_scene("send me a selfie", build_environment_context(), hint="send me a selfie",
                                            image_kind="selfie", private_only=True)
        self.assertEqual(json.loads(call.call_args.args[1])["how_she_feels"], "quite sad (he is leaving)")
        self.assertEqual(generator.last_scene["expression"], "red-rimmed eyes, no smile")
        pov = {**scene, "is_selfie": False}
        with patch.object(generator, "_call_llm", return_value=(json.dumps(pov), "mock")) as call:
            generator.determine_image_scene("my coffee", build_environment_context(), hint="my coffee", image_kind="pov")
        self.assertNotIn("how_she_feels", json.loads(call.call_args.args[1]))
        self.assertIsNone(generator.last_scene["expression"])

    def test_a_private_photo_is_a_paid_picture_and_one_try(self):
        from agent.budget_manager import budget_manager
        from agent.image_engine import image_engine
        for outcome, released in (("rejected", 1), ("uncertain", 0)):  # money that may have been spent stays booked
            def refuse(*args, _outcome=outcome, **kwargs):
                image_engine.last_outcome = _outcome
                return None, "p", "refused"
            with patch.object(budget_manager, "can_generate_image", return_value=(True, "")), \
                 patch.object(budget_manager, "reserve", return_value="res") as reserve, \
                 patch.object(budget_manager, "release") as release, \
                 patch.object(image_engine, "generate_image", side_effect=refuse) as made:
                img, why, blocked = self.notifier._make_private_photo("selfie at the cafe", {}, is_dry=True, counts_toward_limit=False, purpose="t")
            self.assertEqual((img, why, blocked), (None, "refused", False))
            self.assertEqual((made.call_count, release.call_count), (1, released))
            self.assertEqual((reserve.call_args.args[0], reserve.call_args.kwargs["provider"]), (config.image_price_usd, "kie.ai"))

    def test_a_close_up_without_her_face_reaches_the_engine(self):
        from agent.budget_manager import budget_manager
        from agent.image_engine import image_engine
        with patch.object(budget_manager, "can_generate_image", return_value=(True, "")), \
             patch.object(budget_manager, "reserve", return_value="res"), \
             patch.object(budget_manager, "release"), \
             patch.object(image_engine, "generate_image", return_value=(b"gpt", "p", None)) as gpt:
            self.notifier._make_private_photo("close-up of her hands around a mug", {"face_in_photo": False},
                                              is_dry=True, counts_toward_limit=False, purpose="t")
            self.assertFalse(gpt.call_args.kwargs["face_in_photo"])
            self.notifier._make_private_photo("sofa selfie", {}, is_dry=True, counts_toward_limit=False, purpose="t")
            self.assertTrue(gpt.call_args.kwargs["face_in_photo"])

    def test_send_private_photo_delivers_only_to_telegram_never_bluesky(self):
        from agent.bsky_client import bsky_client
        from agent.budget_manager import budget_manager
        from agent.image_engine import image_engine

        slash_dir = generator.parse_operator_directive("/private_photo bathroom mirror selfie")
        self.assertTrue(slash_dir["is_order"])
        self.assertEqual(slash_dir["action_type"], "SEND_PRIVATE_PHOTO")

        nl_msg = "send me two summer swimwear selfies privately on telegram, do not post on bluesky"
        nl_json = json.dumps({
            "mode": "execute",
            "action_type": "SEND_PRIVATE_PHOTO",
            "confidence": 0.99,
            "authorization_quote": nl_msg,
            "image_kind": "selfie",
            "photos": 2,
        })
        with patch.object(generator, "_call_llm", return_value=(nl_json, "mock")):
            directive = generator.parse_operator_directive(nl_msg)
        self.assertTrue(directive["is_order"])
        self.assertEqual(directive["action_type"], "SEND_PRIVATE_PHOTO")
        self.assertEqual(directive["photos"], 2)

        generator.last_scene = {"is_selfie": True, "location": "bathroom"}
        with patch.object(bsky_client, "ensure_session") as bsky_session, \
             patch.object(bsky_client, "publish_image_post") as bsky_publish, \
             patch.object(generator, "determine_image_scene", side_effect=["mirror frame 1", "mirror frame 2"]) as scene, \
             patch.object(budget_manager, "can_generate_image", return_value=(True, "")) as can_img, \
             patch.object(budget_manager, "reserve", side_effect=["res-p1", "res-p2"]) as reserve, \
             patch.object(image_engine, "generate_image", side_effect=[(b"priv1", "p1", ""), (b"priv2", "p2", "")]) as gen_priv, \
             patch.object(generator, "review_image", side_effect=[(True, "alt 1"), (True, "alt 2")]) as review, \
             patch.object(self.notifier, "send_telegram_photo", return_value=True) as tg_photo:
            result = self.notifier.execute_operator_directive(directive, self.context, dry_run=True)

        self.assertTrue(result["success"])
        self.assertEqual(result["channel"], "telegram")
        self.assertEqual(result["photos"], 2)
        self.assertTrue(all(call.kwargs.get("private_only") is True for call in scene.call_args_list))
        review.assert_not_called()
        self.assertTrue(all(call.kwargs.get("counts_toward_limit") is False for call in can_img.call_args_list))
        self.assertTrue(all(call.kwargs.get("counts_toward_image_limit") is False for call in reserve.call_args_list))
        self.assertEqual(gen_priv.call_count, 2)
        self.assertEqual(tg_photo.call_count, 2)
        bsky_session.assert_not_called()
        bsky_publish.assert_not_called()


class TestHistoryTimes(unittest.TestCase):
    def test_past_messages_say_how_long_ago_they_were(self):
        from datetime import datetime, timedelta

        from agent.operator_channel import ago
        now = datetime.now(dt.UTC)
        self.assertEqual(ago((now - timedelta(seconds=20)).isoformat(), now), "just now")
        self.assertEqual(ago((now - timedelta(minutes=2)).isoformat(), now), "2 minutes ago")
        self.assertEqual(ago((now - timedelta(hours=5)).isoformat(), now), "5 hours ago")
        self.assertEqual(ago((now - timedelta(days=3)).isoformat(), now), "3 days ago")
        self.assertEqual(ago(None, now), "")
        self.assertEqual(ago("broken", now), "")


class TestNaturalChatMemoryAndBubbles(unittest.TestCase):
    def test_history_keeps_up_to_sixteen_turns(self):
        from agent.operator_channel import OperatorChannel
        with tempfile.TemporaryDirectory() as tmp:
            ch = OperatorChannel(Path(tmp) / "op.json", persist=lambda: None)
            for i in range(20):
                ch.update(str(i), inbound=f"in-{i}", reply=f"out-{i}", ack_sent=True)
            hist = ch.history()
        self.assertEqual(len(hist), 16)
        self.assertEqual(hist[0]["inbound"], "in-4")
        self.assertEqual(hist[-1]["inbound"], "in-19")

    def test_send_telegram_bubbles_single_and_split(self):
        from agent.notifier import OperatorNotifier
        n = OperatorNotifier()
        sent = []
        n.action_identity = "op:99"
        with patch.object(n, "send_telegram_message", side_effect=lambda txt, **kw: sent.append((txt, n.action_identity)) or True):
            self.assertTrue(n.send_telegram_bubbles("just one text", dry_run=True))
            self.assertEqual(sent, [("just one text", "op:99")])
            sent.clear()
            self.assertTrue(n.send_telegram_bubbles("wait\n||\nlook at this\n||\nhaha\n||\nand more", dry_run=True))
        self.assertEqual(sent, [("wait", "op:99:b1"), ("look at this", "op:99:b2"), ("haha", "op:99:b3"), ("and more", "op:99:b4")])
        self.assertEqual(n.action_identity, "op:99")

    def test_send_telegram_bubbles_pauses_and_shows_typing_only_when_live(self):
        from agent.notifier import OperatorNotifier
        from agent.runtime import execution_mode
        n = OperatorNotifier()
        pauses, typed = [], []
        with patch.object(n, "send_telegram_message", return_value=True), \
             patch.object(n, "_send_typing_action", side_effect=lambda *a: typed.append(a)):
            n.send_telegram_bubbles("one\n||\ntwo\n||\nthree", dry_run=True, sleep=pauses.append)
            self.assertEqual(pauses, [])
            self.assertEqual(typed, [])
            with execution_mode("live"), patch.object(config, "dry_run", False), \
                 patch.object(config, "telegram_bot_token", "tok"), patch.object(config, "telegram_chat_id", "123"):
                n.send_telegram_bubbles("one\n||\ntwo\n||\nthree", dry_run=False, sleep=pauses.append)
        # She types every bubble, the first one too: the sign shows only once there is something to send.
        self.assertEqual(len(pauses), 3)
        self.assertEqual(len(typed), 3)
        self.assertTrue(all(1.0 <= d <= 4.0 for d in pauses))

    def test_a_single_message_is_typed_before_it_arrives_when_live(self):
        from agent.notifier import OperatorNotifier
        from agent.runtime import execution_mode
        n = OperatorNotifier()
        events = []
        with patch.object(n, "send_telegram_message", side_effect=lambda *a, **k: events.append("sent") or True), \
             patch.object(n, "_send_typing_action", side_effect=lambda *a: events.append("typing")):
            n.send_telegram_bubbles("just one text", dry_run=True, sleep=lambda s: events.append("pause"))
            self.assertEqual(events, ["sent"])
            events.clear()
            with execution_mode("live"), patch.object(config, "dry_run", False), \
                 patch.object(config, "telegram_bot_token", "tok"), patch.object(config, "telegram_chat_id", "123"):
                n.send_telegram_bubbles("just one text", dry_run=False, sleep=lambda s: events.append("pause"))
        self.assertEqual(events, ["typing", "pause", "sent"])
