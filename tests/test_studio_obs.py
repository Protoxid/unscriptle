"""Tests for Milestone 4: Studio diagnostics/trace view and curated model presets."""
import contextlib
import http.client
import io
import json
import os
import pathlib
import socket
import tempfile
import threading
import unittest
import urllib.error
from unittest.mock import patch

from agent import diagnostics, local_llm
from studio import server
from studio.characters import Characters
from studio.store import KEYS, MEMORY_KEY, Store

SENTINEL_CHAT = "SUPER_PRIVATE_CHAT_SENTINEL_99123"
SENTINEL_SECRET = "sk-or-v1-SECRET_TOKEN_SENTINEL_88421"
SENTINEL_PROMPT = "RAW_SYSTEM_PROMPT_SENTINEL_77319"
SENTINEL_DIARY = "PRIVATE_DIARY_LINE_SENTINEL_66210"


class ObsBase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        base_store = Store(self.root / "persona", self.root / ".env", self.root / "data")
        shelf = patch.dict(os.environ, {"UNSCRIPTLE_FOLDER": str(self.root / "people")})
        shelf.start()
        self.addCleanup(shelf.stop)
        self.people = Characters(base_store)
        self.store = self.people.open(self.people.create("Noa"))
        self.http = server.make(self.people, port=0)
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def ask(self, method, path, body=None, host=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        with patch.object(socket.socket, "connect", socket._socket.socket.connect):
            conn.connect()
        conn.putrequest(method, path, skip_host=True)
        conn.putheader("Host", host or f"127.0.0.1:{self.port}")
        for name, value in headers.items():
            conn.putheader(name.replace("_", "-"), value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp, data

    def good(self, **more):
        return {"X_Studio_Token": self.http.token, "X_Studio_Character": "noa", **more}


class TestDiagnosticsAuthAndDegradation(ObsBase):
    def test_endpoints_require_studio_token_and_localhost_host(self):
        for path in ("/api/diagnostics", "/api/presets", "/api/presets?validate=1"):
            self.assertEqual(self.ask("GET", path)[0].status, 403, path)
            self.assertEqual(self.ask("GET", path, X_Studio_Token="wrong", X_Studio_Character="noa")[0].status, 403, path)
            self.assertEqual(self.ask("GET", path, host="evil.example", **self.good())[0].status, 403, path)
            self.assertEqual(self.ask("GET", path, Origin="https://evil.example", **self.good())[0].status, 403, path)

    def test_missing_files_degrade_cleanly(self):
        resp, raw = self.ask("GET", "/api/diagnostics", **self.good())
        self.assertEqual(resp.status, 200)
        data = json.loads(raw)
        self.assertEqual(data["sources"], {
            "diagnostics": "missing",
            "budget_ledger": "missing",
            "tick_history": "missing",
        })
        self.assertEqual(data["tokens_and_cost"]["by_role"], [])
        self.assertEqual(data["tokens_and_cost"]["daily_spend_usd"], 0.0)
        self.assertEqual(data["hold_backs"]["total"], 0)
        self.assertEqual(data["fallbacks_and_refusals"]["total"], 0)
        self.assertEqual(data["ticks"]["recent"], [])
        self.assertIsNone(data["latency"]["llm"])
        self.assertIsNone(data["latency"]["telegram_reply"])
        self.assertIsNone(data["latency"]["ticks"])

    def test_corrupt_files_degrade_cleanly_without_printing_private_text(self):
        vault_dir = self.store.data / ".vault"
        logs_dir = self.store.data / "logs"
        vault_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        (vault_dir / "diagnostics.json").write_text("{bad json " + SENTINEL_CHAT, encoding="utf-8")
        (self.store.data / "budget_ledger.json").write_text("not-json " + SENTINEL_SECRET, encoding="utf-8")
        (logs_dir / "tick_history.jsonl").write_text(
            f"{{corrupt {SENTINEL_DIARY}\n"
            + json.dumps({"ts": "2027-01-02T12:00:00+00:00", "action": "NO_ACTION", "executed": False, "dry_run": False, "latency_ms": 420})
            + "\n",
            encoding="utf-8",
        )
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            resp, raw = self.ask("GET", "/api/diagnostics", **self.good())
        self.assertEqual(resp.status, 200)
        text = raw.decode("utf-8")
        data = json.loads(text)
        self.assertEqual(data["sources"]["diagnostics"], "corrupt")
        self.assertEqual(data["sources"]["budget_ledger"], "corrupt")
        self.assertEqual(data["sources"]["tick_history"], "partial")
        self.assertEqual(data["ticks"]["skipped_lines"], 1)
        self.assertEqual(data["ticks"]["count"], 1)
        for sentinel in (SENTINEL_CHAT, SENTINEL_SECRET, SENTINEL_DIARY):
            self.assertNotIn(sentinel, text)
            self.assertNotIn(sentinel, out.getvalue())
            self.assertNotIn(sentinel, err.getvalue())

    def test_zero_private_text_leaks_and_metrics_accurate(self):
        import datetime as dt

        today = dt.date(2027, 1, 2)
        vault_dir = self.store.data / ".vault"
        logs_dir = self.store.data / "logs"
        vault_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        (vault_dir / "diagnostics.json").write_text(json.dumps({
            "days": {
                today.isoformat(): {
                    "held_name": 2,
                    "held_address": 1,
                    "life_bad_private": 1,
                    "canon_name": 1,
                    "llm_429": 3,
                    "llm_5xx": 1,
                    "image_refusal": 2,
                    "image_fallback": 1,
                    "image_review_rejected": 1,
                    "hidden_memory": 1,
                    SENTINEL_CHAT: 99,
                    "raw_note": SENTINEL_PROMPT,
                    "latency_ms": {
                        "llm": [100, 200, 300, 400, 500],
                        "telegram_reply": [800, 1200, 1600],
                    },
                },
                "2026-11-01": {
                    "held_name": 50,
                    "llm_429": 50,
                },
            }
        }), encoding="utf-8")
        (self.store.data / "budget_ledger.json").write_text(json.dumps({
            "daily_spend_usd": 0.42,
            "monthly_spend_usd": 3.14,
            "daily_tokens": 12000,
            "monthly_tokens": 90000,
            "daily_cached_tokens": 4000,
            "monthly_cached_tokens": 25000,
            "daily_images_count": 2,
            "active_reservations": {"r1": {"amount_usd": 0.01, "details": SENTINEL_CHAT}},
            "month_by_purpose": {
                "operator private image generation": 0.50,
                SENTINEL_PROMPT: 0.25,
            },
            "history": [
                {
                    "ts": "2027-01-02T10:00:00+00:00",
                    "action_type": "llm_generation",
                    "purpose": "operator chat " + SENTINEL_CHAT,
                    "details": SENTINEL_SECRET,
                    "model": "moonshotai/kimi-k3.1-pro",
                    "prompt_tokens": 1000,
                    "completion_tokens": 250,
                    "cost_usd": 0.025,
                },
                {
                    "ts": "2027-01-02T10:05:00+00:00",
                    "action_type": "image_generation",
                    "purpose": "operator image generation",
                    "details": SENTINEL_DIARY,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.04,
                },
            ],
        }), encoding="utf-8")
        (logs_dir / "tick_history.jsonl").write_text("\n".join([
            json.dumps({
                "ts": "2027-01-02T10:00:00+00:00",
                "local_time": SENTINEL_CHAT,
                "event": "discussion_selection",
                "dry_run": False,
                "latency_ms": 1500,
                "observed": {"notifications": 2, "feed": 8},
                "diagnostics": {"selection": "model_unavailable", "note": SENTINEL_PROMPT},
                "reason": SENTINEL_DIARY,
            }),
            json.dumps({
                "ts": "2027-01-02T10:30:00+00:00",
                "local_time": SENTINEL_SECRET,
                "action": "PUBLISH_TEXT_POST",
                "executed": True,
                "dry_run": False,
                "duration_ms": 2300,
                "discussion_status": "ok",
                "reason": SENTINEL_CHAT,
                "details": {"text": SENTINEL_DIARY, "reply_text": SENTINEL_PROMPT, "file": "secret.png"},
            }),
        ]) + "\n", encoding="utf-8")

        out, err = io.StringIO(), io.StringIO()
        with patch.object(diagnostics, "_today", return_value=today), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            resp, raw = self.ask("GET", "/api/diagnostics?days=7&limit=10", **self.good())
        self.assertEqual(resp.status, 200)
        raw_text = raw.decode("utf-8")
        data = json.loads(raw_text)

        for sentinel in (SENTINEL_CHAT, SENTINEL_SECRET, SENTINEL_PROMPT, SENTINEL_DIARY, "secret.png"):
            self.assertNotIn(sentinel, raw_text)
            self.assertNotIn(sentinel, out.getvalue())
            self.assertNotIn(sentinel, err.getvalue())

        self.assertEqual(data["sources"], {
            "diagnostics": "ok",
            "budget_ledger": "ok",
            "tick_history": "ok",
        })
        self.assertEqual(data["hold_backs"]["counts"], {
            "held_name": 2,
            "held_address": 1,
            "life_bad_private": 1,
            "canon_name": 1,
        })
        self.assertEqual(data["hold_backs"]["total"], 5)
        self.assertEqual(data["fallbacks_and_refusals"]["counts"], {
            "llm_429": 3,
            "llm_5xx": 1,
            "image_refusal": 2,
            "image_fallback": 1,
            "image_review_rejected": 1,
            "hidden_memory": 1,
        })
        self.assertEqual(data["fallbacks_and_refusals"]["total"], 9)
        self.assertEqual(data["fallbacks_and_refusals"]["model_unavailable_ticks"], 1)
        self.assertEqual(data["latency"]["llm"], {"count": 5, "p50_ms": 300, "p95_ms": 500})
        self.assertEqual(data["latency"]["telegram_reply"], {"count": 3, "p50_ms": 1200, "p95_ms": 1600})
        self.assertEqual(data["latency"]["ticks"], {"count": 2, "p50_ms": 1500, "p95_ms": 2300})
        self.assertEqual(data["tokens_and_cost"]["active_reservations_count"], 1)
        roles = {row["role"]: row for row in data["tokens_and_cost"]["by_role"]}
        self.assertIn("operator_chat", roles)
        self.assertEqual(roles["operator_chat"]["prompt_tokens"], 1000)
        self.assertEqual(roles["operator_chat"]["completion_tokens"], 250)
        self.assertIn("image_generation", roles)
        self.assertEqual(data["ticks"]["count"], 2)
        self.assertEqual(data["ticks"]["recent"][0]["action"], "PUBLISH_TEXT_POST")
        self.assertEqual(data["ticks"]["recent"][0]["latency_ms"], 2300)
        self.assertEqual(data["ticks"]["recent"][1]["selection"], "model_unavailable")
        self.assertEqual(data["ticks"]["recent"][1]["latency_ms"], 1500)


class TestModelPresets(ObsBase):
    def test_presets_endpoint_returns_all_four_valid_tiers_with_no_secrets(self):
        from studio import presets

        resp, raw = self.ask("GET", "/api/presets", **self.good())
        self.assertEqual(resp.status, 200)
        payload = json.loads(raw)
        items = payload["presets"]
        self.assertEqual([p["id"] for p in items], ["budget", "balanced", "best_quality", "local"])
        self.assertEqual([p["label"] for p in items], ["Budget", "Balanced", "Best Quality", "100% Local"])
        self.assertIsNone(payload["validation"])

        bundled = json.loads(
            (pathlib.Path(__file__).resolve().parents[1] / "agent" / "model_catalog.json").read_text(encoding="utf-8")
        )["models"]
        forbidden_keys = set(KEYS) | {MEMORY_KEY}

        for preset in items:
            self.assertTrue(preset["summary"])
            settings = preset["settings"]
            self.assertFalse(forbidden_keys & set(settings.keys()))
            self.assertEqual(self.store.save_settings(settings), {}, preset["id"])
            if preset["id"] == "local":
                self.assertTrue(preset["local_only"])
                self.assertTrue(settings.get("LOCAL_LLM_URL"))
                self.assertTrue(settings.get("LOCAL_LLM_MODEL"))
                self.assertFalse(local_llm.needs_openrouter(settings))
            else:
                self.assertFalse(preset["local_only"])
                self.assertEqual(settings.get("LOCAL_LLM_MODEL"), "")
                for key, val in settings.items():
                    if key.endswith("_MODEL") and val:
                        self.assertIn(val, bundled, f"{preset['id']} {key}={val}")
                vision = settings.get("VISION_MODEL") or settings.get("PRIMARY_TEXT_MODEL")
                self.assertTrue(bundled[vision]["sees"], f"{preset['id']} vision model {vision} lacks vision")

        self.assertEqual(len(presets.all_presets()), 4)

    def test_validate_openrouter_offline_degrades_gracefully(self):
        with patch("studio.accounts.ask", side_effect=urllib.error.URLError("offline " + SENTINEL_SECRET)):
            resp, raw = self.ask("GET", "/api/presets?validate=1", **self.good())
        self.assertEqual(resp.status, 200)
        text = raw.decode("utf-8")
        self.assertNotIn(SENTINEL_SECRET, text)
        payload = json.loads(text)
        self.assertEqual(payload["validation"]["status"], "offline")
        self.assertFalse(payload["validation"]["ok"])
        self.assertEqual(len(payload["presets"]), 4)

    def test_validate_openrouter_online_marks_missing_and_present_models(self):
        from studio import presets

        present_ids = {
            "anthropic/claude-haiku-5.5",
            "deepseek/deepseek-v4.1-flash",
        }
        fake_catalog = {"data": [{"id": mid} for mid in present_ids]}
        with patch("studio.accounts.ask", return_value=fake_catalog) as mocked:
            resp, raw = self.ask("GET", "/api/presets?validate=1", **self.good())
        self.assertEqual(resp.status, 200)
        # Public /models endpoint must never receive an Authorization header / API key
        self.assertNotIn("Authorization", str(mocked.call_args))
        payload = json.loads(raw)
        self.assertEqual(payload["validation"]["status"], "ok")
        self.assertTrue(payload["validation"]["ok"])
        by_id = {p["id"]: p for p in payload["presets"]}
        self.assertTrue(by_id["budget"]["validation"]["all_available"])
        self.assertEqual(by_id["budget"]["validation"]["missing"], [])
        self.assertFalse(by_id["best_quality"]["validation"]["all_available"])
        self.assertTrue(by_id["best_quality"]["validation"]["missing"])
        self.assertEqual(by_id["local"]["validation"]["status"], "local")
        self.assertEqual(len(presets.all_presets()), 4)

    def test_ui_exposes_diagnostics_and_preset_selector_without_autosaving(self):
        js = self.ask("GET", "/app.js")[1].decode("utf-8")
        css = self.ask("GET", "/style.css")[1].decode("utf-8")
        self.assertIn("ask(`diagnostics?", js)
        self.assertIn('"presets"', js)
        self.assertIn("Model presets", js)
        self.assertIn("Diagnostics", js)
        self.assertIn("changed();", js)
        self.assertNotIn("innerHTML", js)
        for claim in ("clothed", "explicit", "everyday photos"):
            self.assertNotIn(claim, js)
        self.assertIn(".presets", css)
        self.assertIn(".diag-grid", css)


if __name__ == "__main__":
    unittest.main()
