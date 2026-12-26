"""Regression tests for Phase 3.2, 4, and 5 audit fixes (TDD: failing first)."""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import pathlib
import tempfile
import unittest
import urllib.error
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image


def _make_png(size=(400, 533), color=(180, 170, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class TestPhase32ImageAndVisionFixes(unittest.TestCase):
    def test_private_earlier_today_selfie_uses_raw_turns_and_home_tz(self):
        from agent.generator import generator
        from agent.context_engine import build_environment_context
        from agent import context_engine as ce

        ctx = build_environment_context()
        ctx.date_display = "2026-12-26"
        # 2026-12-25T16:00:00Z is 2026-12-26 01:00 in Asia/Seoul (+09:00)
        raw_turns = {
            "turns": {
                "1": {
                    "ack_sent": True,
                    "created_at": "2026-12-25T16:00:00+00:00",
                    "result": {"photo_shows": "kitchen counter selfie in grey sweater"},
                },
                "2": {
                    "ack_sent": True,
                    "forgotten": True,
                    "created_at": "2026-12-26T01:00:00+00:00",
                    "result": {"photo_shows": "should not appear"},
                },
            }
        }
        fake_channel = SimpleNamespace(history=lambda: [], load=lambda: raw_turns)
        with patch("agent.operator_channel.OperatorChannel", return_value=fake_channel), \
             patch.object(ce, "home_timezone", return_value=dt.timezone(dt.timedelta(hours=9))), \
             patch.object(generator, "_call_operator_llm", return_value=("{}", "m")) as call:
            generator.determine_image_scene("another selfie", ctx, image_kind="selfie", private_only=True)
        payload = json.loads(call.call_args.args[1])
        self.assertEqual(payload.get("earlier_today_selfie"), "kitchen counter selfie in grey sweater")

    def test_describe_operator_photo_uses_vision_model_and_fails_closed_if_blind(self):
        from agent.generator import generator
        from agent.config import config
        from agent.model_catalog import catalog

        with patch.object(config, "primary_text_model", "text-only/model"), \
             patch.object(config, "vision_model", "vision/model"), \
             patch.object(catalog, "get", return_value={"sees": True}), \
             patch.object(generator, "_call_llm", return_value=('{"description":"a mug"}', "m")) as call:
            self.assertEqual(generator.describe_operator_photo(_make_png((20, 20))), "a mug")
        self.assertEqual(call.call_args.kwargs["model_override"], "vision/model")

        # Fail closed when vision_model has sees=False (never call LLM to hallucinate)
        with patch.object(config, "vision_model", "blind/model"), \
             patch.object(catalog, "get", return_value={"sees": False}), \
             patch.object(generator, "_call_llm") as call:
            self.assertEqual(generator.describe_operator_photo(_make_png((20, 20))), "")
            self.assertEqual(generator.review_image(_make_png((20, 20)), "cap", "scene"), (False, ""))
        call.assert_not_called()

    def test_get_or_upload_reference_and_review_image_handle_seal_error(self):
        from agent import image_engine, sealed
        from agent.generator import generator

        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "front.png"
            p.write_bytes(b"corrupt")
            with patch.object(sealed, "read", side_effect=sealed.SealError("bad")):
                self.assertIsNone(image_engine.get_or_upload_reference(p, "k"))
                generator.last_scene = {"is_selfie": True, "face_in_photo": True}
                with patch.object(image_engine, "FRONT_PATH", p), patch.object(image_engine, "BODY_PATH", p):
                    self.assertEqual(generator.review_image(_make_png((20, 20)), "c", "s"), (False, ""))

    def test_mind_describe_feed_images_hydrates_from_current_not_missing_post_key(self):
        from agent import mind
        from agent.bsky_client import bsky_client

        notif = {"uri": "at://did:plc:abc/app.bsky.feed.post/1", "record": {"embed": {"$type": "app.bsky.embed.images"}}}
        cand = SimpleNamespace(target_data={"notification": notif})
        cards = {"n1": {"image_urls_available": True, "media_alt_texts": []}}
        refs = {"n1": [cand]}
        hydrated = {
            "current": {"media_urls": ["https://cdn.bsky.app/img/feed.jpg"]},
            "thread": {"post": {}},
        }
        from agent.runtime import execution_mode
        with execution_mode("live"), \
             patch.object(bsky_client, "extract_image_urls", return_value=[]), \
             patch.object(bsky_client, "get_thread_context", return_value=hydrated), \
             patch.object(bsky_client, "fetch_post_images", return_value=["data:image/jpeg;base64,AA=="]) as fetch, \
             patch("agent.generator.generator._call_llm", return_value=('{"n1":"a cat"}', "m")):
            mind._describe_feed_images(cards, refs)
        fetch.assert_called_once_with(["https://cdn.bsky.app/img/feed.jpg"], max_images=1)
        self.assertEqual(cards["n1"].get("image_summary"), "a cat")

    def test_bluesky_upload_respects_may_publish_downscales_and_sets_aspect_ratio(self):
        from agent.bsky_client import BlueskyClient
        from agent.runtime import execution_mode

        client = BlueskyClient(handle="a.example", app_password="pw", dry_run=False)
        with execution_mode("offline"), patch.object(client, "ensure_session") as sess:
            blob = client.upload_image_blob(_make_png((50, 50)))
        sess.assert_not_called()
        self.assertEqual(blob["ref"]["$link"], "simulated-blob-cid")

        # High-resolution noisy image gets downscaled below 950KB
        big_im = Image.frombytes("RGB", (1800, 2400), os.urandom(1800 * 2400 * 3))
        big_buf = io.BytesIO()
        big_im.save(big_buf, format="PNG")
        prepared, w, h = client._prepare_jpeg_for_bluesky(big_buf.getvalue())
        self.assertLessEqual(len(prepared), 950_000)
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)

        # Invalid bytes fail closed to None in live mode
        client.dry_run = False
        with execution_mode("live"):
            self.assertIsNone(client.upload_image_blob(b"not-an-image"))

        # publish_image_post attaches aspectRatio
        with execution_mode("offline"):
            client.dry_run = True
            client.publish_image_post("hello", _make_png((300, 400)), alt_text="test")
        embed_img = client.last_dry_run_record["embed"]["images"][0]
        self.assertEqual(embed_img["aspectRatio"], {"width": 300, "height": 400})

    def test_telegram_send_photo_converts_png_to_jpeg(self):
        from agent.telegram_transport import TelegramTransport
        from agent.config import config
        from agent.runtime import execution_mode

        tp = TelegramTransport()
        sent = {}

        def fake_post(url, data=None, files=None, timeout=25):
            sent["file"] = files["photo"]
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"ok": True, "result": {"message_id": 1}}
            return resp

        fake_outbox = MagicMock()
        fake_outbox.send.side_effect = lambda k, ep, body, transport: transport(ep, body)
        with execution_mode("live"), \
             patch.object(config, "telegram_bot_token", "tok"), \
             patch.object(config, "telegram_chat_id", "12345"), \
             patch("agent.delivery.Outbox", return_value=fake_outbox), \
             patch("requests.post", side_effect=fake_post):
            self.assertTrue(tp.send_telegram_photo(_make_png((64, 64)), dry_run=False))
        filename, payload, mime = sent["file"]
        self.assertEqual((filename, mime), ("photo.jpg", "image/jpeg"))
        self.assertEqual(payload[:2], b"\xff\xd8")

    def test_config_kie_fields_treat_blank_env_as_default(self):
        from agent.config import AgentConfig

        with patch.dict(os.environ, {
            "KIE_IMAGE_MODEL": " ",
            "KIE_POV_MODEL": "",
            "KIE_RESOLUTION": "",
            "KIE_QUALITY": " ",
        }):
            cfg = AgentConfig()
        self.assertEqual(cfg.kie_image_model, "gpt-image-2-6/sunburst-image-to-image")
        self.assertEqual(cfg.kie_pov_model, "gpt-image-2-6/sunburst-text-to-image")
        self.assertEqual(cfg.kie_resolution, "1K")
        self.assertEqual(cfg.kie_quality, "medium")

    def test_budget_counts_zero_cost_comfy_completion_and_no_double_fallback_count(self):
        from agent.budget_manager import BudgetManager

        with tempfile.TemporaryDirectory() as tmp:
            mgr = BudgetManager(pathlib.Path(tmp) / "ledger.json")
            rid = mgr.reserve(0.045, action_type="image_generation", provider="kie.ai")
            mgr.reconcile(rid, 0.0, model="comfyui:wf", action_type="image_generation", details="local comfyui completion; no API cost")
            self.assertEqual(mgr._load_ledger()["daily_images_count"], 1)

    def test_studio_delete_picture_removes_url_sidecar(self):
        from studio.store import Store

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            st = Store(root / "persona", root / ".env", root / "data")
            st.save_picture("portrait", "front", _make_png((20, 20)))
            sidecar = root / "persona/pictures/portraits/front.png.url"
            sidecar.write_text("abc https://example.com/front.png\n", encoding="utf-8")
            st.delete_picture("portrait", "front")
            self.assertFalse(sidecar.exists())


class TestPhase4PrivacySafetyAndProtocols(unittest.TestCase):
    def test_privacy_guard_handles_underscore_handle_unicode_names_korean_and_photo_shows(self):
        from agent import privacy_guard

        self.assertIn("jürgen", privacy_guard._names("I spoke with Jürgen yesterday."))
        self.assertIn("rené", privacy_guard._names("Called René back."))
        self.assertIn("Flint", privacy_guard.his_names("call me Flint"))
        self.assertIn("김민수", privacy_guard._his_name("제 이름은 김민수입니다."))

        r = privacy_guard.Records(
            public=[],
            texts=["secret photo"],
            handles={"john_doe"},
            names=set(),
        )
        self.assertEqual(privacy_guard._compare("say hi to @john_doe", r), "name")

        # telegram_chat_id under 7 digits still caught by exact digit boundary
        r2 = privacy_guard.Records(public=[], texts=[], chat_ids={"54321"})
        self.assertEqual(privacy_guard._compare("id is 54321", r2), "number")
        self.assertEqual(privacy_guard._compare("id is 9543219", r2), "")

        # photo_shows from operator turns included in _collect
        fake_channel = SimpleNamespace(load=lambda: {
            "turns": {"1": {"inbound": "", "reply": "", "result": {"photo_shows": "rust velvet cushion beside brass lamp"}}},
            "outreach": {}, "notes": {}, "his_names": [],
        })
        with patch("agent.operator_channel.OperatorChannel", return_value=fake_channel), \
             patch("agent.life.journal") as j, \
             patch("agent.mind_state.mind_store") as m, \
             patch("agent.continuity.ContinuityStore") as c, \
             patch("agent.private_prompts._load", return_value={}), \
             patch("agent.memory_store.memory_store.get_recent_context", return_value={}), \
             patch("agent.memory_store.memory_store.get_identity", return_value={}), \
             patch("agent.state_manager.state_manager.get_state", return_value=SimpleNamespace(emotions=[])):
            j.return_value.load.return_value = {}
            j.return_value._load_private.return_value = {"details": {}, "changes": {}}
            m.return_value.load.return_value = {
                "public_chapters": {}, "happened": {}, "people": {}, "old_people": {},
                "operator_chapters": {}, "right_now": {}, "recent_stream": {}, "wearing": {}, "active_plans": {},
            }
            c.return_value.load.return_value = {"memories": {}, "commitments": {}}
            rec = privacy_guard._collect(False, False)
        self.assertIn("rust velvet cushion beside brass lamp", rec.texts)

    def test_privacy_guard_cross_dm_isolation(self):
        from agent import privacy_guard

        with tempfile.TemporaryDirectory() as tmp:
            vdir = pathlib.Path(tmp)
            dm_file = vdir / "private_dms.jsonl"
            dm_file.write_text(json.dumps({"convo_id": "c1", "handle": "alice.bsky.social", "incoming": "my secret dog biscuit", "outgoing": "ok"}) + "\n", encoding="utf-8")
            with patch("agent.vault.vault.vault_dir", vdir), \
                 patch("agent.operator_channel.OperatorChannel") as oc, \
                 patch("agent.life.journal") as j, \
                 patch("agent.mind_state.mind_store") as m, \
                 patch("agent.continuity.ContinuityStore") as c, \
                 patch("agent.private_prompts._load", return_value={}), \
                 patch("agent.memory_store.memory_store.get_recent_context", return_value={}), \
                 patch("agent.memory_store.memory_store.get_identity", return_value={}), \
                 patch("agent.state_manager.state_manager.get_state", return_value=SimpleNamespace(emotions=[])):
                oc.return_value.load.return_value = {"turns": {}, "outreach": {}, "notes": {}, "his_names": []}
                j.return_value.load.return_value = {}
                j.return_value._load_private.return_value = {"details": {}, "changes": {}}
                m.return_value.load.return_value = {
                    "public_chapters": {}, "happened": {}, "people": {}, "old_people": {},
                    "operator_chapters": {}, "right_now": {}, "recent_stream": {}, "wearing": {}, "active_plans": {},
                }
                c.return_value.load.return_value = {"memories": {}, "commitments": {}}
                rec_bob = privacy_guard._collect(True, False, counterpart="bob.bsky.social")
                rec_alice = privacy_guard._collect(True, False, counterpart="alice.bsky.social")
            self.assertIn("my secret dog biscuit", rec_bob.texts)
            self.assertNotIn("my secret dog biscuit", rec_alice.texts)

    def test_execute_dm_fails_closed_when_messages_unavailable(self):
        from agent import social_actions
        from agent.bsky_client import bsky_client
        from agent.generator import generator
        from agent.memory_store import memory_store

        outcome = SimpleNamespace(target_data={"convo_id": "c1", "handle": "alice.bsky.social", "last_message_id": "m1"})
        ctx = SimpleNamespace(local_time_display="12:00")
        with patch.object(memory_store, "has_replied_to_dm", return_value=False), \
             patch.object(bsky_client, "get_convo_messages", return_value=[]), \
             patch.object(generator, "generate_dm_reply", return_value=("", "failed")) as gen, \
             patch.object(bsky_client, "send_dm") as send, \
             patch.object(social_actions, "_log_abort") as log_abort:
            social_actions._execute_dm(outcome, ctx, False)
        gen.assert_not_called()
        send.assert_not_called()
        self.assertNotIn("alice.bsky.social", json.dumps(log_abort.call_args.args[2:]))

    def test_image_engine_blocks_minor_scene_universally(self):
        from agent.image_engine import ImageEngine

        engine = ImageEngine(api_key="k")
        img, _, err = engine.generate_image("in a school uniform", is_selfie=True, dry_run=True)
        self.assertIsNone(img)
        self.assertEqual(engine.last_outcome, "rejected")
        self.assertIn("safety", err.lower())

    def test_operator_channel_forget_scrubs_result_text_fields(self):
        from agent.operator_channel import OperatorChannel

        with tempfile.TemporaryDirectory() as tmp:
            ch = OperatorChannel(pathlib.Path(tmp) / "op.json", persist=lambda: None)
            ch.update("1", stage="done", ack_sent=True, inbound="hi", reply="hey",
                      result={"success": True, "action_type": "LOOK_UP", "told": "secret answer", "did": ["searched x"], "photo_shows": "secret room"})
            ch.forget_conversation()
            row = ch.load()["turns"]["1"]
            self.assertEqual(row["result"], {"success": True, "action_type": "LOOK_UP"})

    def test_validator_operator_allows_promo_words_dm_cap_1000_and_keeps_kaomoji(self):
        from agent.validator import ContentValidator

        ok, cleaned, _ = ContentValidator.validate_outgoing_text("saw a promo on patreon <3 2 < 3", content_type="operator")
        self.assertTrue(ok)
        self.assertIn("promo", cleaned)
        self.assertIn("<3", cleaned)
        self.assertIn("2 < 3", cleaned)

        ok_dm, _, reason = ContentValidator.validate_outgoing_text("a" * 1001, content_type="dm")
        self.assertFalse(ok_dm)
        self.assertIn("1000", reason)

        ok_q, cleaned_q, _ = ContentValidator.validate_outgoing_text('"a" and "b"', content_type="post")
        self.assertTrue(ok_q)
        self.assertEqual(cleaned_q, '"a" and "b"')

    def test_pronoun_double_worded_and_possessive_hers_and_allcaps(self):
        from agent.persona import worded
        from agent.telegram_transport import _reply_context

        msg = {"reply_to_message": {"text": "hey there", "from": {"is_bot": False}}}
        out = _reply_context(msg)
        with patch("agent.persona.PERSONA", {"pronouns": "they/them", "given_name": "Alex", "operator": {"pronouns": "she/her"}}):
            out_she = _reply_context(msg)
        self.assertIn("her earlier message", out_she)
        self.assertNotIn("Alex's earlier message", out_she)
        self.assertEqual(worded("his did not.", pronouns="he/him", operator="she/her", name="Alex"), "hers did not.")
        self.assertEqual(worded("WITH HIM", pronouns="she/her", operator="he/him", name="M"), "WITH HIM")
        self.assertEqual(worded("WITH HIM", pronouns="she/her", operator="she/her", name="M"), "WITH HER")

    def test_memory_store_fails_closed_on_corrupt_files(self):
        from agent.memory_store import MemoryStore, UserProfile

        with tempfile.TemporaryDirectory() as tmp:
            ms = MemoryStore(pathlib.Path(tmp))
            ms.recent_context_file.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ValueError):
                ms.get_recent_context()
            self.assertEqual(ms.recent_context_file.read_text(encoding="utf-8"), "{corrupt")

            ms.users_file.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ValueError):
                ms.save_user_profile(UserProfile(handle="a.bsky.social"))
            self.assertEqual(ms.users_file.read_text(encoding="utf-8"), "{corrupt")

    def test_bsky_transport_returns_not_sent_on_4xx_and_doseq(self):
        from agent.bsky_transport import BskyTransport
        from agent.delivery import NOT_SENT

        c = BskyTransport(handle="a.example", app_password="pw", dry_run=False)
        c.jwt, c.did = "jwt", "did:plc:me"
        c._jwt_exp = 9999999999
        err = urllib.error.HTTPError("https://x", 400, "Bad Request", {}, io.BytesIO(b'{"error":"InvalidRequest"}'))
        with patch("agent.bsky_transport.urllib.request.urlopen", side_effect=err):
            res = c._xrpc_post_raw("com.atproto.repo.createRecord", {})
        self.assertEqual(res, NOT_SENT)

        seen_urls = []
        mock_resp = MagicMock()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False
        mock_resp.read.return_value = b'{"posts":[]}'
        def cap(req, timeout=15):
            seen_urls.append(req.full_url)
            return mock_resp
        with patch("agent.bsky_transport.urllib.request.urlopen", side_effect=cap):
            c.xrpc_get("app.bsky.feed.getPosts", {"uris": ["at://1", "at://2"]})
        self.assertIn("uris=at%3A%2F%2F1&uris=at%3A%2F%2F2", seen_urls[0])

    def test_bsky_can_reply_fails_closed_live_and_checks_reply_disabled(self):
        from agent.bsky_client import BlueskyClient

        c = BlueskyClient(handle="me.example", app_password="pw", dry_run=False)
        c.did = "did:plc:me"
        self.assertFalse(c.can_reply_to_thread("at://x", {})[0])
        gated = {"thread": {"$type": "app.bsky.feed.defs#threadViewPost", "post": {"author": {"did": "did:plc:other"}, "viewer": {"replyDisabled": True}}, "replies": []}}
        self.assertFalse(c.can_reply_to_thread("at://x", gated)[0])
        c.dry_run = True
        self.assertTrue(c.can_reply_to_thread("at://x", {})[0])

    def test_bsky_facets_strip_quotes_and_respect_tag_limit(self):
        from agent.bsky_content import BskyContent

        facets = BskyContent.parse_facets('Check "https://en.wikipedia.org/wiki/Python_(programming_language)" and #' + "a" * 70)
        links = [f["features"][0]["uri"] for f in facets if f["features"][0]["$type"].endswith("#link")]
        tags = [f["features"][0]["tag"] for f in facets if f["features"][0]["$type"].endswith("#tag")]
        self.assertEqual(links, ["https://en.wikipedia.org/wiki/Python_(programming_language)"])
        self.assertEqual(tags, [])

    def test_candidates_waits_for_answer_rejects_deleted_and_respects_allow_follows(self):
        from agent import candidates
        from agent.config import config

        convo = {"unreadCount": 1, "lastMessage": {"$type": "chat.bsky.convo.defs#deletedMessageView", "sender": {"did": "did:plc:o"}}}
        self.assertFalse(candidates.waits_for_answer(convo, "did:plc:me", False))
        feed = [{"post": {"uri": "at://1", "author": {"did": "did:plc:o", "handle": "o.example", "viewer": {}}, "record": {"text": "hello world today"}}}]
        ctx = SimpleNamespace(replies_today=0, posts_today=0)
        with patch.object(config, "allow_follows", False), patch.object(config, "allow_replies", False), patch.object(config, "allow_likes", False):
            found, _ = candidates._from_feed(ctx, feed)
        self.assertFalse(any(c.action == candidates.ActionType.FOLLOW for c in found))

    def test_telegram_bubbles_returns_false_on_partial_failure_and_outreach_floor(self):
        from agent.telegram_transport import TelegramTransport
        from agent.telegram_outreach import _usual_wait

        tp = TelegramTransport()
        with patch.object(tp, "send_telegram_message", side_effect=[True, False]):
            self.assertFalse(tp.send_telegram_bubbles("first\n\nsecond", dry_run=True))

        now = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.timezone.utc)
        state = {
            "turns": {"1": {"created_at": (now - dt.timedelta(minutes=59)).isoformat()}},
            "outreach": {"o1": {"sent": True, "sent_at": (now - dt.timedelta(minutes=60)).isoformat()}},
        }
        self.assertGreaterEqual(_usual_wait(state), dt.timedelta(hours=1))

    def test_openrouter_inline_error_rejected_and_model_catalog_ranks_efforts(self):
        from agent.llm_transport import LLMTransport
        from agent.model_catalog import ModelCatalog

        cat = ModelCatalog()
        with patch.object(cat, "get", return_value={"thinks": True, "levels": ["low", "medium", "high"], "default_level": "high"}):
            self.assertEqual(cat.thinking("m", "unsupported"), "low")

        lt = LLMTransport()
        lt.openrouter_key = "k"
        mock_resp = MagicMock()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False
        mock_resp.read.return_value = json.dumps({"error": {"message": "bad model"}}).encode("utf-8")
        with patch("agent.runtime.MODE") as mode, patch("urllib.request.urlopen", return_value=mock_resp):
            mode.get.return_value = "live"
            self.assertIsNone(lt._query_openrouter("m", "sys", "usr", 100))
        self.assertEqual(lt.last_attempt_status, "rejected")

    def test_habits_trailing_emoji_question_and_unprompted_uses_now(self):
        from agent.habits import cadence_habits
        from agent import emotions, unprompted

        self.assertIn("ending most messages with a question", cadence_habits(["a? ❤️", "b? ❤️", "c? ❤️", "d? ❤️"]))

        now = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.timezone.utc)
        st = SimpleNamespace(
            emotions={"calm": {"strength": 0.5, "since": (now - dt.timedelta(hours=50)).isoformat(), "lasts_hours": 1.0}},
            unprompted={"at": (now - dt.timedelta(hours=1)).isoformat(), "before": []},
        )
        sm = SimpleNamespace(get_state=lambda: st, save_state=lambda s: None, record_feelings=MagicMock())
        gen = SimpleNamespace(
            _call_operator_llm=lambda *a, **k: ('{"feeling":"calm","lasts_hours":2}', "m"),
            _build_private_system_prompt=lambda ctx: "S",
        )
        with patch("agent.unprompted.chance", return_value=0.8), \
             patch("agent.emotions.faded", wraps=emotions.faded) as fade_mock:
            unprompted.come_over_her(SimpleNamespace(), sm, gen, now=now)
        self.assertEqual(fade_mock.call_args.kwargs.get("now"), now)
        sm.record_feelings.assert_called_once()


class TestPhase5RuntimeDaemonAndStudioFixes(unittest.TestCase):
    def test_cli_help_never_locks_or_opens_vault(self):
        from agent import cli

        with patch("sys.argv", ["agent_runner.py", "--help"]), \
             patch("agent.storage.file_lock") as lock, \
             patch("agent.runner.main", side_effect=SystemExit(0)):
            with self.assertRaises(SystemExit) as cm:
                cli.main()
        self.assertEqual(cm.exception.code, 0)
        lock.assert_not_called()

    def test_studio_settings_validates_string_settings(self):
        from studio.store import Store

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            st = Store(root / "persona", root / ".env", root / "data")
            wrong = st.save_settings({
                "CHAT_EFFORT": "turbo",
                "COMFYUI_URL": "ftp://bad",
                "COMFYUI_LORA_STRENGTH": "nan",
            })
            self.assertEqual(set(wrong), {"CHAT_EFFORT", "COMFYUI_URL", "COMFYUI_LORA_STRENGTH"})

    def test_daemon_sync_skips_git_when_backup_disabled_and_never_backed_up(self):
        from agent.daemon import Daemon

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp) / "data"
            data_dir.mkdir()
            (data_dir / ".state_base").write_text("", encoding="utf-8")
            d = Daemon(pathlib.Path(tmp), backup_minutes=0, now=lambda: dt.datetime(2026, 12, 26, tzinfo=dt.timezone.utc), sleep=lambda _: None)
            with patch("agent.daemon.state_moved") as sm:
                d.sync()
            sm.assert_not_called()

    def test_studio_accounts_honors_env_bsky_base_and_trailing_slash(self):
        from studio import accounts
        from studio.store import Store

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            st = Store(root / "persona", root / ".env", root / "data")
            (root / ".env").write_text("OPENROUTER_BASE_URL=https://eu.openrouter.ai/api/v1/\nBSKY_XRPC_BASE=https://pds.example/xrpc/\nBSKY_HANDLE=alt.example\n", encoding="utf-8")
            st.save_keys({"OPENROUTER_API_KEY": "r", "BSKY_APP_PASSWORD": "b"})
            seen = []
            def fake_ask(url, body=None, headers=None):
                seen.append(url)
                return {"ok": True}
            with patch.object(accounts, "ask", side_effect=fake_ask):
                accounts.check(st)
            self.assertIn("https://eu.openrouter.ai/api/v1/key", seen)
            self.assertIn("https://pds.example/xrpc/com.atproto.server.createSession", seen)


if __name__ == "__main__":
    unittest.main()
