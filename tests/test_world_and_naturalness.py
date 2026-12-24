"""Tests for inter-NPC links, recurring places, delayed consequence ripples, structural cadence habits,
optional local voice-note transcription, and synthetic Arize AX evaluation fixtures/export."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent import forget, her_people, mind, privacy_guard
from agent.config import AgentConfig, config
from agent.context_engine import build_environment_context
from agent.mind_state import MindStateStore

NOW = dt.datetime(2026, 12, 23, 12, 0, tzinfo=dt.timezone.utc)
ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestWorldAndNaturalness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MindStateStore(pathlib.Path(self.tmp.name) / "mind_state.json")

    def _context(self):
        return MagicMock(
            date_display="2026-12-23",
            day_of_week="Wednesday",
            local_time_display="21:00 KST",
            season="winter",
            holiday_note=None,
        )

    def test_inter_npc_knows_links_persist_resolve_names_and_stay_public_safe(self):
        self.store.change_people([
            {"id": None, "name": "Mirae", "who": "old school friend"},
            {"id": None, "name": "Seojun", "who": "neighbor"},
        ])
        people = {p["name"]: p for p in self.store.people()}
        mirae, seojun = people["Mirae"], people["Seojun"]

        # Link by name, plus self-link, unknown link, duplicate link
        self.store.change_people([
            {"id": mirae["id"], "knows": ["Seojun", mirae["id"], "seojun", "GhostPerson"]},
        ])
        updated_mirae = next(p for p in self.store.people() if p["id"] == mirae["id"])
        self.assertEqual(updated_mirae["knows"], [seojun["id"]])

        # Link by ID and cap at 8
        extras = [{"id": None, "name": f"Friend{i}", "who": "friend"} for i in range(10)]
        self.store.change_people(extras)
        extra_ids = [p["id"] for p in self.store.people() if p["name"].startswith("Friend")]
        self.store.change_people([{"id": mirae["id"], "knows": [seojun["id"], *extra_ids]}])
        updated_mirae = next(p for p in self.store.people() if p["id"] == mirae["id"])
        self.assertEqual(len(updated_mirae["knows"]), 8)

        # Resolve names in shown(), omit gone/unknown
        self.store.change_people([{"id": mirae["id"], "knows": [seojun["id"], "person_missing"]}])
        shown_mirae = next(p for p in her_people.shown(self.store, NOW) if p["id"] == mirae["id"])
        self.assertEqual(shown_mirae["knows"], ["Seojun"])

        # meanwhile() passes knows in data["people"] and accepts knows updates in news
        gen = MagicMock()
        gen.is_public_safe.return_value = True
        gen._call_llm.return_value = (json.dumps({
            "news": [{"id": seojun["id"], "knows": [mirae["id"]]}]
        }), "m")
        with contextlib.redirect_stdout(io.StringIO()), patch.object(her_people, "chance", return_value=None):
            her_people.meanwhile(self._context(), self.store, gen, NOW)
        sent = json.loads(gen._call_llm.call_args.args[1])
        sent_mirae = next(p for p in sent["people"] if p["id"] == mirae["id"])
        self.assertEqual(sent_mirae["knows"], ["Seojun"])
        updated_seojun = next(p for p in self.store.people() if p["id"] == seojun["id"])
        self.assertEqual(updated_seojun["knows"], [mirae["id"]])

    def test_recurring_places_lifecycle_meanwhile_and_privacy_guard(self):
        self.assertEqual(self.store.places(), [])
        gen = MagicMock()
        gen.is_public_safe.side_effect = lambda d: "SECRET" not in str(d)

        with patch.object(her_people, "_his_names", return_value={"raffaele"}), contextlib.redirect_stdout(io.StringIO()):
            her_people.keep_places([
                {"id": None, "name": "Corner Bakery", "kind": "bakery", "lately": "new rye loaf"},
                {"id": None, "name": "Bad Place", "kind": "cafe", "lately": "SECRET"},
                {"id": None, "name": "@someone.bsky.social", "kind": "account"},
                {"id": None, "name": "Raffaele Cafe", "kind": "cafe"},
            ], self.store, gen)

        places = self.store.places()
        self.assertEqual(len(places), 1)
        place = places[0]
        self.assertEqual((place["name"], place["kind"], place["lately"]), ("Corner Bakery", "bakery", "new rye loaf"))

        # meanwhile() runs when only places exist (0 people, roll=None)
        gen._call_llm.return_value = (json.dumps({
            "news": [],
            "place_news": [{"id": place["id"], "lately": "closed for repainting"}],
        }), "m")
        with contextlib.redirect_stdout(io.StringIO()), patch.object(her_people, "chance", return_value=None):
            her_people.meanwhile(self._context(), self.store, gen, NOW)
        gen._call_llm.assert_called_once()
        sent = json.loads(gen._call_llm.call_args.args[1])
        self.assertEqual(sent["places"][0]["name"], "Corner Bakery")
        self.assertEqual(self.store.places()[0]["lately"], "closed for repainting")

        # mind.build_picture includes her_places; mind.live saves decision["places"]
        with patch("agent.mind_state.mind_store", return_value=self.store):
            picture, _ = mind.build_picture(build_environment_context(), self.store.load(), [], {}, {})
        self.assertEqual(picture["her_places"][0]["name"], "Corner Bakery")

        with patch("agent.mind_state.mind_store", return_value=self.store), \
             patch.object(gen, "is_public_safe", return_value=True), \
             patch("agent.generator.generator", gen), \
             patch("agent.life.journal"), \
             patch("agent.state_manager.state_manager"), \
             patch.object(her_people, "_his_names", return_value=set()):
            mind.live({
                "right_now": {"location": "home", "activity": "reading"},
                "places": [{"id": None, "name": "River Park", "kind": "park", "lately": "quiet path"}],
            }, build_environment_context())
        self.assertIn("River Park", [p["name"] for p in self.store.places()])

        # privacy_guard includes active and archived places as public
        self.store.change_places([{"id": place["id"], "gone": True}])
        self.assertEqual([p["name"] for p in self.store.load()["old_places"]], ["Corner Bakery"])
        with patch("agent.mind_state.mind_store", return_value=self.store):
            pub = privacy_guard._collect(False, False).public
        joined = "\n".join(pub)
        self.assertIn("Corner Bakery", joined)
        self.assertIn("closed for repainting", joined)
        self.assertIn("River Park", joined)

    def test_delayed_consequence_ripples_schedule_surface_resolve_and_forget(self):
        gen = MagicMock()
        gen.is_public_safe.side_effect = lambda d: "SECRET" not in str(d)
        gen._call_llm.return_value = (json.dumps({
            "news": [],
            "happened": "applied for pottery workshop",
            "ripples": [
                {"seed": "workshop acceptance email arrives", "in_days": 3},
                {"seed": "SECRET follow up", "in_days": 2},
            ],
        }), "m")

        with contextlib.redirect_stdout(io.StringIO()), patch.object(her_people, "chance", return_value={"luck": 0.4, "size": 0.3}):
            her_people.meanwhile(self._context(), self.store, gen, NOW)

        ripples = self.store.pending_ripples()
        self.assertEqual(len(ripples), 1)
        ripple = ripples[0]
        self.assertEqual(ripple["seed"], "workshop acceptance email arrives")
        self.assertEqual(self.store.due_ripples(NOW + dt.timedelta(days=1)), [])

        # privacy_guard includes ripple seeds as public
        with patch("agent.mind_state.mind_store", return_value=self.store):
            self.assertIn("workshop acceptance email arrives", "\n".join(privacy_guard._collect(False, False).public))

        # At NOW + 4 days, ripple is due and triggers meanwhile() even with 0 people/places/roll
        later = NOW + dt.timedelta(days=4)
        self.assertEqual(len(self.store.due_ripples(later)), 1)
        self.store.set_people_moved(later - dt.timedelta(hours=2))
        gen._call_llm.reset_mock()
        gen._call_llm.return_value = (json.dumps({
            "news": [],
            "happened": "the workshop confirmed a spot for next week",
            "resolved_ripples": [ripple["id"]],
        }), "m")
        with contextlib.redirect_stdout(io.StringIO()), patch.object(her_people, "chance", return_value=None):
            her_people.meanwhile(self._context(), self.store, gen, later)

        gen._call_llm.assert_called_once()
        sent = json.loads(gen._call_llm.call_args.args[1])
        self.assertEqual(sent["due_follow_ups"][0]["seed"], "workshop acceptance email arrives")
        self.assertEqual(self.store.pending_ripples(), [])

        # forget.moments removes ripples created at or after cutoff while preserving older ones
        self.store.take_news(
            [],
            NOW - dt.timedelta(days=5),
            new_ripples=[{"seed": "old parcel", "due_at": (NOW + dt.timedelta(days=2)).isoformat(), "from_event": "old"}],
        )
        self.store.take_news(
            [],
            NOW,
            new_ripples=[{"seed": "new parcel", "due_at": (NOW + dt.timedelta(days=3)).isoformat(), "from_event": "new"}],
        )
        forget.moments(self.store, NOW - dt.timedelta(days=1))
        self.assertEqual([r["seed"] for r in self.store.pending_ripples()], ["old parcel"])

    def test_cadence_habits_detects_structural_ruts_and_flows_to_private_and_public_prompts(self):
        from agent.habits import cadence_habits, worn_phrases
        from agent.private_writing import _her_habits

        self.assertIn(
            "ending most messages with a question",
            cadence_habits(["how was it?", "did you eat?", "what happened next?", "are you tired?"]),
        )
        self.assertIn(
            "starting most messages with agreement",
            cadence_habits(["Yeah, makes sense.", "Totally, I get that.", "Right, that's fair.", "Yes, I agree."]),
        )
        self.assertIn(
            "opening messages with 'honestly'",
            cadence_habits(["Honestly I forgot", "Honestly it rained", "Honestly too tired", "Honestly maybe tomorrow"]),
        )
        self.assertEqual(cadence_habits(["short.", "ok", "rain"]), [])
        self.assertEqual(cadence_habits(["tea was cold.", "missed the tram", "book was weird.", "walked home anyway"]), [])

        history = [
            {"inbound": "a", "reply": "how was it?"},
            {"inbound": "b", "reply": "did you eat?"},
            {"inbound": "c", "reply": "what happened next?"},
            {"inbound": "d", "reply": "are you tired?"},
        ]
        worn, _ = _her_habits(history, "ok")
        self.assertIn("ending most messages with a question", worn)
        self.assertEqual(worn_phrases([h["reply"] for h in history]), [])

    def test_local_voice_stt_disabled_by_default_graceful_fallback_and_transcription(self):
        from agent import voice_stt
        from agent.generator import generator
        from agent.notifier import OperatorNotifier
        from agent.operator_channel import OperatorChannel
        from agent.runtime import execution_mode

        with patch.dict(os.environ, {"VOICE_STT": "", "VOICE_STT_MODEL": "", "VOICE_STT_DEVICE": "", "VOICE_STT_COMPUTE_TYPE": ""}):
            cfg = AgentConfig()
        self.assertFalse(cfg.voice_stt)
        with patch.dict(os.environ, {"VOICE_STT": "true", "VOICE_STT_MODEL": "base", "VOICE_STT_DEVICE": "cuda", "VOICE_STT_COMPUTE_TYPE": "float16"}):
            cfg2 = AgentConfig()
        self.assertTrue(cfg2.voice_stt)
        self.assertEqual((cfg2.voice_stt_model, cfg2.voice_stt_device, cfg2.voice_stt_compute_type), ("base", "cuda", "float16"))

        # Disabled by default -> ""
        with patch.object(config, "voice_stt", False):
            self.assertEqual(voice_stt.transcribe_audio_bytes(b"ogg"), "")

        # Missing faster_whisper -> fail closed ""
        voice_stt._model = None
        voice_stt._model_key = None
        voice_stt._missing_logged = False
        real_import = __import__

        def block_fw(name, *args, **kwargs):
            if name == "faster_whisper":
                raise ImportError("missing")
            return real_import(name, *args, **kwargs)

        with patch.object(config, "voice_stt", True), patch("builtins.__import__", side_effect=block_fw), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(voice_stt.transcribe_audio_bytes(b"ogg"), "")

        # Mocked WhisperModel transcribes and cleans up temp file
        created_paths = []

        class FakeModel:
            def __init__(self, *a, **k):
                pass

            def transcribe(self, path, vad_filter=True):
                created_paths.append(pathlib.Path(path))
                return [SimpleNamespace(text="hello from voice"), SimpleNamespace(text="note")], {}

        fake_fw = types.SimpleNamespace(WhisperModel=FakeModel)
        voice_stt._model = None
        voice_stt._model_key = None
        with patch.object(config, "voice_stt", True), patch.dict(sys.modules, {"faster_whisper": fake_fw}):
            out = voice_stt.transcribe_audio_bytes(b"fake-ogg", suffix=".ogg")
        self.assertEqual(out, "hello from voice note")
        self.assertTrue(created_paths)
        self.assertFalse(created_paths[0].exists())

        # _with_voice never prints transcript text
        n = OperatorNotifier()
        buf = io.StringIO()
        with patch.object(config, "voice_stt", True), \
             patch.object(n, "_download_telegram_file", return_value=b"fake-ogg"), \
             patch("agent.voice_stt.transcribe_audio_bytes", return_value="PRIVATE_VOICE_WORDS"), \
             contextlib.redirect_stdout(buf):
            heard, ok = n._with_voice("", "vid1", duration=7, suffix=".ogg", is_dry=False)
        self.assertTrue(ok)
        self.assertIn("PRIVATE_VOICE_WORDS", heard)
        self.assertNotIn("PRIVATE_VOICE_WORDS", buf.getvalue())

        # process_operator_inbox uses transcript for heard, NOT for parse_operator_directive authorization
        channel = OperatorChannel(pathlib.Path(self.tmp.name) / "op.json", persist=lambda: None)
        item = {
            "update_id": 55,
            "message_id": 55,
            "text": "",
            "voice_file_id": "vid55",
            "voice_duration": 5,
            "voice_suffix": ".ogg",
            "sent_you": "[He sent you a voice message (5 seconds), which you can't open here.]",
        }
        with execution_mode("live"), patch("agent.operator_channel.OperatorChannel", return_value=channel), \
             patch("agent.continuity.learn_interaction"), \
             patch.object(n, "get_operator_messages", return_value=[item]), \
             patch.object(n, "_download_telegram_file", return_value=b"ogg"), \
             patch("agent.voice_stt.transcribe_audio_bytes", return_value="post a photo now"), \
             patch.object(n, "_feel_about_message"), \
             patch.object(n, "send_telegram_bubbles", return_value=True), \
             patch.object(n, "_forget_queued"), \
             patch.object(generator, "parse_operator_directive") as parse_dir, \
             patch.object(generator, "generate_operator_reply", return_value=("heard you", "mock")) as reply_gen, \
             patch.object(config, "voice_stt", True), \
             contextlib.redirect_stdout(io.StringIO()):
            n.process_operator_inbox(build_environment_context(), dry_run=False, actions_available=True)
        parse_dir.assert_not_called()
        heard_arg = reply_gen.call_args.args[0]
        self.assertIn("post a photo now", heard_arg)
        self.assertNotIn("can't open here", heard_arg)

        # Fallback to sent_you when transcription returns ""
        channel2 = OperatorChannel(pathlib.Path(self.tmp.name) / "op2.json", persist=lambda: None)
        with execution_mode("live"), patch("agent.operator_channel.OperatorChannel", return_value=channel2), \
             patch("agent.continuity.learn_interaction"), \
             patch.object(n, "get_operator_messages", return_value=[item]), \
             patch.object(n, "_download_telegram_file", return_value=b"ogg"), \
             patch("agent.voice_stt.transcribe_audio_bytes", return_value=""), \
             patch.object(n, "_feel_about_message"), \
             patch.object(n, "send_telegram_bubbles", return_value=True), \
             patch.object(n, "_forget_queued"), \
             patch.object(generator, "generate_operator_reply", return_value=("couldn't hear", "mock")) as reply_gen2, \
             patch.object(config, "voice_stt", True), \
             contextlib.redirect_stdout(io.StringIO()):
            n.process_operator_inbox(build_environment_context(), dry_run=False, actions_available=True)
        self.assertIn("can't open here", reply_gen2.call_args.args[0])

    def test_eval_fixtures_and_arize_export_are_strictly_synthetic(self):
        fixtures_path = ROOT / "scripts" / "eval_fixtures.json"
        self.assertTrue(fixtures_path.exists())
        examples = json.loads(fixtures_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(examples), 10)
        for ex in examples:
            for forbidden in ("id", "created_at", "updated_at"):
                self.assertNotIn(forbidden, ex)
            for req in ("case_id", "category", "input", "expected_behavior"):
                self.assertIn(req, ex)

        import scripts.eval_live as eval_live
        out_file = pathlib.Path(self.tmp.name) / "arize_runs.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = eval_live.main(["--suite", "cadence", "--export-arize", str(out_file)])
        self.assertEqual(rc, 0)
        runs = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertTrue(runs)
        for row in runs:
            for key in ("example_id", "output", "eval.pass.label", "eval.pass.score", "latency_ms"):
                self.assertIn(key, row)

    def test_world_building_memory_recall_and_compaction(self):
        from agent import memory_index
        from agent.consolidator import MemoryConsolidator
        from agent.life import LifeJournal
        from agent.operator_channel import OperatorChannel

        journal = LifeJournal(pathlib.Path(self.tmp.name) / "life.json")
        channel = OperatorChannel(pathlib.Path(self.tmp.name) / "op.json", persist=lambda: None)
        self.store.change_people([
            {"id": None, "name": "Hana", "who": "pottery teacher", "lately": "moved her kiln"},
            {"id": None, "name": "Minho", "who": "barista", "lately": "left town"},
        ])
        people = {p["name"]: p for p in self.store.people()}
        # toward_her must never be indexed
        self.store.take_news([{"id": people["Hana"]["id"], "toward_her": "SECRET_TOWARD_HER_FEELING"}], NOW)
        self.store.change_people([{"id": people["Minho"]["id"], "gone": True}])

        self.store.change_places([
            {"id": None, "name": "Maple Bakery", "kind": "bakery", "lately": "sells chestnut brioche"},
            {"id": None, "name": "Old Arcade", "kind": "arcade", "lately": "closed permanently"},
        ])
        old_arcade = next(p for p in self.store.places() if p["name"] == "Old Arcade")
        self.store.change_places([{"id": old_arcade["id"], "gone": True}])

        # One pending future ripple (must NOT be indexed) and one resolved ripple (MUST be indexed)
        self.store.take_news(
            [],
            NOW,
            happened="dropped off ceramic bowl",
            new_ripples=[
                {"seed": "UNRESOLVED_FUTURE_RIPPLE pottery glaze ready", "due_at": (NOW + dt.timedelta(days=5)).isoformat()},
                {"seed": "RESOLVED_PAST_RIPPLE kiln pickup completed", "due_at": (NOW + dt.timedelta(days=1)).isoformat()},
            ],
        )
        ripples = self.store.pending_ripples()
        resolved_id = next(r["id"] for r in ripples if "RESOLVED_PAST_RIPPLE" in r["seed"])
        self.store.take_news([], NOW + dt.timedelta(days=2), resolved_ripples=[resolved_id])

        with patch("agent.life.journal", return_value=journal), \
             patch("agent.mind_state.mind_store", return_value=self.store), \
             patch("agent.operator_channel.OperatorChannel", return_value=channel), \
             patch("agent.vault.vault.vault_dir", pathlib.Path(self.tmp.name)):
            pub_text = json.dumps(
                memory_index.recall_public("kiln brioche arcade barista pottery", limit=30, max_chars=20000),
                ensure_ascii=False,
            )
            self.assertIn("Hana", pub_text)
            self.assertIn("Minho", pub_text)
            self.assertIn("Maple Bakery", pub_text)
            self.assertIn("Old Arcade", pub_text)
            self.assertIn("RESOLVED_PAST_RIPPLE", pub_text)
            self.assertNotIn("UNRESOLVED_FUTURE_RIPPLE", pub_text)
            self.assertNotIn("SECRET_TOWARD_HER_FEELING", pub_text)

            priv_text = json.dumps(
                memory_index.recall_private("kiln brioche pottery", limit=30, max_chars=20000),
                ensure_ascii=False,
            )
            self.assertIn("Maple Bakery", priv_text)
            self.assertIn("RESOLVED_PAST_RIPPLE", priv_text)
            self.assertNotIn("SECRET_TOWARD_HER_FEELING", priv_text)

        # Public compaction payload includes places_in_her_world, recent_happenings, resolved_follow_ups
        gen = MagicMock()
        gen._call_llm.return_value = ("A full week of quiet baking and pottery notes.", "m")
        gen._build_private_system_prompt.return_value = "priv"
        gen._call_operator_llm.return_value = ("", "m")
        cons = MemoryConsolidator()
        with patch("agent.mind_state.mind_store", return_value=self.store), \
             patch("agent.life.journal", return_value=journal), \
             patch("agent.operator_channel.OperatorChannel", return_value=channel), \
             patch("agent.generator.generator", gen), \
             patch("agent.continuity.ContinuityStore") as cstore_cls:
            cstore_cls.return_value.context.return_value = ""
            cons.compact_memories(self._context(), "2026-12-23")
        sent_pub = json.loads(gen._call_llm.call_args.args[1])
        self.assertEqual(sent_pub["places_in_her_world"][0]["name"], "Maple Bakery")
        self.assertIn("dropped off ceramic bowl", str(sent_pub["recent_happenings"]))
        self.assertIn("RESOLVED_PAST_RIPPLE", str(sent_pub["resolved_follow_ups"]))

    def test_telegram_reply_to_message_context_never_authorizes_orders(self):
        from agent import telegram_transport
        from agent.generator import generator
        from agent.notifier import OperatorNotifier
        from agent.operator_channel import OperatorChannel
        from agent.runtime import execution_mode

        # Bot message quote
        bot_reply = telegram_transport._reply_context({
            "reply_to_message": {"from": {"is_bot": True}, "text": "  left my umbrella   on the train  "}
        })
        self.assertIn("Replying to your earlier message:", bot_reply)
        self.assertIn("left my umbrella on the train", bot_reply)

        # Operator message quote truncated to 240 chars
        long_text = "word " * 80
        op_reply = telegram_transport._reply_context({
            "reply_to_message": {"from": {"is_bot": False}, "text": long_text}
        })
        self.assertIn("Replying to his earlier message:", op_reply)
        self.assertLess(len(op_reply), 300)

        # Photo quote fallback
        photo_reply = telegram_transport._reply_context({
            "reply_to_message": {"from": {"is_bot": True}, "photo": [{"file_id": "p1", "width": 100, "height": 100}]}
        })
        self.assertIn("a photo", photo_reply)

        # Empty when no reply_to_message
        self.assertEqual(telegram_transport._reply_context({}), "")

        # Inbox prepends reply_to to heard, NEVER to parse_operator_directive(text)
        n = OperatorNotifier()
        channel = OperatorChannel(pathlib.Path(self.tmp.name) / "op_reply.json", persist=lambda: None)
        item = {
            "update_id": 77,
            "message_id": 77,
            "text": "haha yeah",
            "reply_to": "[Replying to his earlier message: /post hello world]",
        }
        with execution_mode("live"), patch("agent.operator_channel.OperatorChannel", return_value=channel), \
             patch("agent.continuity.learn_interaction"), \
             patch.object(n, "get_operator_messages", return_value=[item]), \
             patch.object(n, "_feel_about_message") as feel_mock, \
             patch.object(n, "send_telegram_bubbles", return_value=True), \
             patch.object(n, "_forget_queued"), \
             patch.object(generator, "parse_operator_directive", return_value={"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}) as parse_dir, \
             patch.object(generator, "generate_operator_reply", return_value=("right?", "mock")) as reply_gen:
            n.process_operator_inbox(build_environment_context(), dry_run=False, actions_available=True)

        parse_dir.assert_called_once_with("haha yeah")
        self.assertIn("/post hello world", feel_mock.call_args.args[0])
        self.assertIn("/post hello world", reply_gen.call_args.args[0])
        self.assertIn("haha yeah", reply_gen.call_args.args[0])

        # Already cached item["heard"] does NOT duplicate reply_to
        channel2 = OperatorChannel(pathlib.Path(self.tmp.name) / "op_reply2.json", persist=lambda: None)
        cached_item = {**item, "update_id": 78, "heard": "[Replying to his earlier message: /post hello world]\nhaha yeah"}
        with execution_mode("live"), patch("agent.operator_channel.OperatorChannel", return_value=channel2), \
             patch("agent.continuity.learn_interaction"), \
             patch.object(n, "get_operator_messages", return_value=[cached_item]), \
             patch.object(n, "_feel_about_message"), \
             patch.object(n, "send_telegram_bubbles", return_value=True), \
             patch.object(n, "_forget_queued"), \
             patch.object(generator, "parse_operator_directive", return_value={"is_order": False, "action_type": None, "topic_hint": None, "needs_clarification": False}), \
             patch.object(generator, "generate_operator_reply", return_value=("right?", "mock")) as reply_gen2:
            n.process_operator_inbox(build_environment_context(), dry_run=False, actions_available=True)
        self.assertEqual(reply_gen2.call_args.args[0].count("/post hello world"), 1)

    def test_optional_local_hybrid_semantic_recall_and_scope_isolation(self):
        from agent import memory_index
        from agent.memory_index import MemoryIndex, Source

        with patch.dict(os.environ, {"SEMANTIC_MEMORY": "", "SEMANTIC_MEMORY_MODEL": ""}):
            cfg = AgentConfig()
        self.assertFalse(cfg.semantic_memory)
        self.assertEqual(cfg.semantic_memory_model, "intfloat/multilingual-e5-small")

        db_path = pathlib.Path(self.tmp.name) / "sem.db"
        idx = MemoryIndex(db_path)
        src_path = pathlib.Path(self.tmp.name) / "src.json"
        rows = [
            {"kind": "past_day", "scope": "public", "owner": "", "date": "2026-12-20", "text": "지난달 빵집", "key": "k1", "item": {"text": "지난달 빵집"}},
            {"kind": "diary", "scope": "private", "owner": "operator", "date": "2026-12-21", "text": "secret bakery diary", "key": "k2", "item": {"text": "secret bakery diary"}},
            {"kind": "past_day", "scope": "public", "owner": "", "date": "2026-12-19", "text": "went swimming", "key": "k3", "item": {"text": "went swimming"}},
        ]
        src_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        src = Source("test", src_path, lambda: rows)

        def fake_embed(texts, *, model_name="", is_query=False):
            out = []
            for t in texts:
                if "bakery" in t.lower() or "빵집" in t:
                    out.append([1.0, 0.0, 0.0])
                else:
                    out.append([0.0, 1.0, 0.0])
            return out

        with patch.object(config, "semantic_memory", True), \
             patch.object(memory_index, "_embed_texts", side_effect=fake_embed):
            pub = idx.search_public([src], "that bakery", limit=5, now=NOW)
            self.assertEqual([r["item"]["text"] for r in pub], ["지난달 빵집"])
            priv = idx.search_private("operator", [src], "that bakery", limit=5, now=NOW)
            self.assertEqual({r["item"]["text"] for r in priv}, {"지난달 빵집", "secret bakery diary"})

        # Graceful fallback to FTS5 when embedder returns None
        with patch.object(config, "semantic_memory", True), \
             patch.object(memory_index, "_embed_texts", return_value=None):
            fallback = idx.search_public([src], "swimming", limit=5, now=NOW)
            self.assertEqual([r["item"]["text"] for r in fallback], ["went swimming"])

    def test_multi_turn_eval_suite_and_expanded_fixtures(self):
        fixtures_path = ROOT / "scripts" / "eval_fixtures.json"
        examples = json.loads(fixtures_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(examples), 15)
        cats = {ex["category"] for ex in examples}
        self.assertIn("multi_turn", cats)
        self.assertIn("refusal_guard", cats)

        import scripts.eval_live as eval_live
        with contextlib.redirect_stdout(io.StringIO()):
            rc = eval_live.main(["--suite", "multi_turn"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
