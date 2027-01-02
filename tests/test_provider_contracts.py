import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.budget_manager import BudgetManager
from agent.config import config
from agent.generator import ContentGenerator
from agent.image_engine import ImageEngine
from agent.model_catalog import catalog
from agent.runtime import execution_mode


def response(value):
    result = MagicMock()
    result.__enter__.return_value = result
    result.read.return_value = json.dumps(value).encode()
    return result


class TestProviderContracts(unittest.TestCase):
    def test_pov_uses_exact_documented_route_without_faces(self):
        engine = ImageEngine(api_key="dummy")
        with patch("agent.image_engine.urllib.request.urlopen", return_value=response({"code": 422, "data": {}})) as request:
            image, _, error = engine.generate_image("a chair", is_selfie=False, dry_run=False)
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["model"], "gpt-image-2-6/sunburst-text-to-image")
        self.assertNotIn("input_urls", payload["input"])
        self.assertEqual(payload["input"]["resolution"], "1K")
        self.assertEqual(payload["input"]["quality"], "medium")
        self.assertEqual(payload["input"]["background"], "opaque")
        self.assertEqual(payload["input"]["moderation"], "low")
        self.assertIsNone(image)
        self.assertEqual(engine.last_outcome, "rejected")

    def test_gpt_image_omits_background_above_1k(self):
        engine = ImageEngine(api_key="dummy")
        with patch.object(config, "kie_resolution", "2K"), \
             patch("agent.image_engine.urllib.request.urlopen", return_value=response({"code": 422, "data": {}})) as request:
            engine.generate_image("a chair", is_selfie=False, dry_run=False)
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["model"], "gpt-image-2-6/sunburst-text-to-image")
        self.assertEqual(payload["input"]["resolution"], "2K")
        self.assertEqual(payload["input"]["moderation"], "low")
        self.assertNotIn("background", payload["input"])

    def test_selfie_uses_exact_documented_i2i_route(self):
        engine = ImageEngine(api_key="dummy")
        with patch("agent.image_engine.get_or_upload_reference", side_effect=["https://example.com/a1", "https://example.com/c5", "https://example.com/shot"]), \
             patch("agent.image_engine.urllib.request.urlopen", return_value=response({"code": 422, "data": {}})) as request:
            image, _, error = engine.generate_image("morning mirror selfie", is_selfie=True, dry_run=False)
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["model"], "gpt-image-2-6/sunburst-image-to-image")
        # a1 face, the varied expression/angle reference, then c5 body.
        self.assertEqual(payload["input"]["input_urls"], ["https://example.com/a1", "https://example.com/shot", "https://example.com/c5"])
        self.assertNotIn("Expression:", payload["input"]["prompt"])  # no look imposed unless she chose one
        self.assertIn("not their clothes", payload["input"]["prompt"])
        self.assertEqual(payload["input"]["resolution"], "1K")
        self.assertEqual(payload["input"]["quality"], "medium")
        self.assertEqual(payload["input"]["background"], "opaque")
        self.assertEqual(payload["input"]["moderation"], "low")
        self.assertIsNone(image)
        self.assertEqual(engine.last_outcome, "rejected")

    def test_the_whole_body_picture_goes_along_only_when_her_body_is_in_the_photo(self):
        # With it, Seedream drew every selfie from head to toe, far away.
        for scene, body in (("Held at arm's length, on the bed", False), ("mirror selfie, whole outfit", True), ("Propped on the shelf, whole outfit", True)):
            with patch("agent.image_engine.get_or_upload_reference", side_effect=lambda path, key: path.stem), \
                 patch("agent.image_engine.urllib.request.urlopen", return_value=response({"code": 422, "data": {}})) as request:
                ImageEngine(api_key="dummy").generate_image(scene, is_selfie=True, dry_run=False)
            sent = json.loads(request.call_args_list[0].args[0].data)["input"]["input_urls"]
            self.assertEqual((sent[0], "body" in sent, len(sent)), ("front", body, 3 if body else 2), scene)

    def test_a_photo_of_part_of_her_follows_the_body_picture_alone(self):
        # Without any reference the picture model made up a body; with the portraits of her face, the face came into the photo.
        with patch("agent.image_engine.get_or_upload_reference", side_effect=lambda path, key: path.stem), \
             patch("agent.image_engine.urllib.request.urlopen", return_value=response({"code": 422, "data": {}})) as request:
            ImageEngine(api_key="dummy").generate_image("hands around a mug", is_selfie=True, face_in_photo=False, dry_run=False)
        task = json.loads(request.call_args_list[0].args[0].data)
        self.assertEqual(task["model"], "gpt-image-2-6/sunburst-image-to-image")
        self.assertEqual(task["input"]["input_urls"], ["body"])
        self.assertIn("Keep her exact body proportions and skin tone from the reference picture", task["input"]["prompt"])
        self.assertIn("no face and no head in frame", task["input"]["prompt"])

    def test_without_the_body_picture_a_photo_of_part_of_her_is_not_made_up(self):
        with patch("agent.image_engine.get_or_upload_reference", return_value=None), patch("agent.image_engine.urllib.request.urlopen") as request:
            image, _, error = ImageEngine(api_key="dummy").generate_image("hands around a mug", is_selfie=True, face_in_photo=False, dry_run=False)
        self.assertIsNone(image)
        self.assertIn("references", error)
        request.assert_not_called()

    def test_missing_reference_blocks_selfie_before_task_creation(self):
        for scene, missing in (("selfie", "front"), ("mirror selfie", "front"), ("mirror selfie", "body")):
            with patch("agent.image_engine.get_or_upload_reference", side_effect=lambda path, key, _missing=missing: None if path.stem == _missing else "https://example.com/a"), \
                 patch("agent.image_engine.urllib.request.urlopen") as request:
                image, _, error = ImageEngine(api_key="dummy").generate_image(scene, is_selfie=True, dry_run=False)
            self.assertIsNone(image)
            self.assertIn("references", error)
            request.assert_not_called()

    def test_completed_image_billed_even_without_download_url(self):
        engine = ImageEngine(api_key="dummy")
        engine.reservation_id = "hold"
        replies = [response({"code": 200, "data": {"taskId": "task"}}), response({"code": 200, "data": {"state": "success", "resultJson": "{}"}})]
        with patch("agent.image_engine.urllib.request.urlopen", side_effect=replies), patch("agent.image_engine.time.sleep"), patch("agent.budget_manager.budget_manager.mark_submitted"), patch("agent.budget_manager.budget_manager.reconcile") as bill:
            image, _, error = engine.generate_image("chair", is_selfie=False, dry_run=False)
        self.assertIsNone(image)
        bill.assert_called_once()
        self.assertEqual(engine.last_task_id, "task")
        self.assertEqual(engine.last_outcome, "completed")

    def test_truncated_text_is_not_published_but_usage_survives(self):
        generator = ContentGenerator()
        generator.openrouter_key = "dummy"
        body = {"id": "request1", "choices": [{"message": {"content": "cut off"}, "finish_reason": "length"}], "usage": {"cost": .01, "completion_tokens": 700}}
        with patch("agent.generator.urllib.request.urlopen", return_value=response(body)):
            self.assertIsNone(generator._query_openrouter("model", "system", "user", 100))
        self.assertEqual(generator.last_usage["cost"], .01)
        self.assertEqual(generator.last_usage["request_id"], "request1")

    def test_deepseek_fallback_bounds_reasoning_effort(self):
        generator = ContentGenerator()
        generator.openrouter_key = "dummy"
        body = {"id": "req-ds", "choices": [{"message": {"content": "quiet reply"}, "finish_reason": "stop"}], "usage": {"cost": .0002, "prompt_tokens": 50, "completion_tokens": 12}}
        with patch("agent.generator.urllib.request.urlopen", return_value=response(body)) as request:
            text = generator._query_openrouter("deepseek-v4.1-flash", "system", "user", 150)
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(text, "quiet reply")
        self.assertEqual(payload.get("reasoning"), {"effort": "low"})

    def _payloads(self, call):
        generator = ContentGenerator()
        generator.openrouter_key = "dummy"
        body = {"id": "r", "choices": [{"message": {"content": "hey"}, "finish_reason": "stop"}], "usage": {"cost": .001, "prompt_tokens": 5, "completion_tokens": 2}}
        with tempfile.TemporaryDirectory() as td, execution_mode("live"), \
             patch("agent.llm_transport.budget_manager", BudgetManager(Path(td) / "ledger.json")), \
             patch("agent.generator.urllib.request.urlopen", return_value=response(body)) as request:
            call(generator)
        return [json.loads(c.args[0].data) for c in request.call_args_list]

    def test_grok_4_20_answers_without_thinking_at_its_own_price(self):
        # Its reasoning is optional and off by default; "low" would switch it on.
        with patch.object(config, "operator_text_model", "x-ai/grok-4.20"):
            payload, = self._payloads(lambda g: g._call_operator_llm("system", "user", temperature=0.9))
        self.assertNotIn("reasoning", payload)
        self.assertEqual(payload["temperature"], 0.9)
        self.assertEqual(catalog.price("x-ai/grok-4.20"), {"input_per_m": 1.25, "output_per_m": 2.50})

    def test_her_chat_with_him_is_sent_as_a_real_conversation(self):
        # Their chat goes as his and her turns, his new message last; the rest is context in her instructions.
        prompt = {"message": "how was your day?", "now": "NOW-LINE", "capabilities": {"CAP": 1},
                  "recent_private_conversation": [
                      {"when": "2h ago", "inbound": "hi", "reply": "hey you", "result": {}},
                      {"when": "1h ago", "inbound": "send a selfie", "reply": "on it", "result": {"success": True}}]}
        with patch.object(config, "operator_text_model", "x-ai/grok-4.20"):
            payload, = self._payloads(lambda g: g._call_operator_llm("SYS", json.dumps(prompt), temperature=0.9, chat=True))
        roles = [m["role"] for m in payload["messages"]]
        texts = [m["content"] for m in payload["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(texts[1:], ["hi", "hey you", "send a selfie", "on it", "how was your day?"])
        system = texts[0]
        self.assertTrue(system.startswith("SYS"))
        self.assertIn('"CAP"', system)
        self.assertIn('"success": true', system)  # results of what she did stay known
        self.assertTrue(system.endswith("\n\nNOW-LINE"))  # the last word before their chat, not one more field in the data
        self.assertNotIn('"now"', system)
        for gone in ("recent_private_conversation", "how was your day?"):
            self.assertNotIn(gone, system)

    def test_kimi_thinks_briefly_at_its_own_price(self):
        # Kimi K3.1 Pro defaults to "max" thinking: slow and costly for one text.
        with patch.object(config, "operator_text_model", "moonshotai/kimi-k3.1-pro"):
            payload, = self._payloads(lambda g: g._call_operator_llm("system", "user", temperature=0.9))
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        self.assertEqual(payload["temperature"], 0.9)
        self.assertGreaterEqual(payload["max_tokens"], 4000)  # thinking must not eat the reply
        self.assertGreater(catalog.price("moonshotai/kimi-k3.1-pro")["output_per_m"], 5)

    def test_aion_thinks_briefly_too(self):
        # Aion always reasons and defaults to "high": slow and costly for one text.
        with patch.object(config, "operator_text_model", "aion-labs/aion-3.5"):
            payload, = self._payloads(lambda g: g._call_operator_llm("system", "user", temperature=0.85))
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        self.assertEqual(payload["temperature"], 0.85)

    def test_grok_thinks_briefly_and_keeps_its_temperature(self):
        with patch.object(config, "operator_text_model", "x-ai/grok-4.7"):
            payload, = self._payloads(lambda g: g._call_operator_llm("system", "user", temperature=0.85))
        self.assertEqual(payload["model"], "x-ai/grok-4.7")
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        self.assertEqual(payload["temperature"], 0.85)

    def test_private_calls_only_use_hosts_that_do_not_collect_data(self):
        for model in ("x-ai/grok-4.7", "aion-labs/aion-3.5", ""):  # "" is the usual chain
            with patch.object(config, "operator_text_model", model):
                payload, = self._payloads(lambda g: g._call_operator_llm("system", "user"))
            self.assertEqual(payload["provider"], {"data_collection": "deny"})
        payload, = self._payloads(lambda g: g._call_llm("system", "user"))
        self.assertNotIn("provider", payload)

    def test_a_web_search_asks_exa_and_keeps_the_links_even_when_the_answer_ran_long(self):
        generator = ContentGenerator()
        generator.openrouter_key = "dummy"
        cite = {"url": "https://example.org/a", "title": "A", "content": "some text"}
        body = {"id": "r", "choices": [{"message": {"content": "", "annotations": [{"type": "url_citation", "url_citation": cite}]},
                                        "finish_reason": "length"}], "usage": {"cost": .0076, "prompt_tokens": 3000, "completion_tokens": 60}}
        reserved = []
        with tempfile.TemporaryDirectory() as td, execution_mode("live"), \
             patch("agent.llm_transport.budget_manager", BudgetManager(Path(td) / "ledger.json")) as ledger, \
             patch("agent.generator.urllib.request.urlopen", return_value=response(body)) as request:
            real = ledger.reserve
            ledger.reserve = lambda amount, **k: reserved.append(amount) or real(amount, **k)
            generator._call_llm("system", "user", max_tokens=60, model_override="deepseek/deepseek-v4.1-flash", web_search=3)
            spent = ledger.get_summary()["daily_spend_usd"]
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["plugins"], [{"id": "web", "engine": "exa", "max_results": 3}])
        self.assertEqual(generator.last_citations, [cite])
        self.assertGreaterEqual(reserved[0], 0.008)  # the search fee is held before the call, not only the tokens
        self.assertAlmostEqual(spent, .0076)

    def test_an_ordinary_call_does_not_search_or_keep_old_links(self):
        kept = []
        def call(g):
            g.last_citations = [{"url": "https://old.example"}]
            g._call_llm("system", "user")
            kept.append(g.last_citations)
        payload, = self._payloads(call)
        self.assertNotIn("plugins", payload)
        self.assertEqual(kept, [[]])

    def test_grok_is_reserved_at_its_real_price(self):
        self.assertEqual(catalog.price("x-ai/grok-4.7"), {"input_per_m": 2.0, "output_per_m": 6.0})

    def test_publish_image_post_fails_closed_when_blob_upload_fails(self):
        from agent.bsky_client import BlueskyClient
        client = BlueskyClient()
        with patch.object(client, "upload_image_blob", return_value=None), \
             patch.object(client, "publish_text_post") as text_fallback:
            res = client.publish_image_post("caption written for image", b"bytes", alt_text="scene")
        self.assertEqual(res, {})
        text_fallback.assert_not_called()

    def test_reconcile_pending_kie_reservations_settles_verified_and_preserves_uncertain(self):
        with tempfile.TemporaryDirectory() as td, \
             patch.object(config, "wakeup_max_images_per_day", 3), \
             patch.object(config, "allow_images", True), \
             execution_mode("live"):
            budget = BudgetManager(Path(td) / "budget.json")
            res_ok = budget.reserve(0.045, action_type="image_generation", provider="kie.ai")
            res_fail = budget.reserve(0.045, action_type="image_generation", provider="kie.ai")
            res_pending = budget.reserve(0.045, action_type="image_generation", provider="kie.ai")
            budget.mark_submitted(res_ok, "task_ok")
            budget.mark_submitted(res_fail, "task_fail")
            budget.mark_submitted(res_pending, "task_pending")

            # Backdate completed hold to an earlier Seoul day so settling it does not burn today's image quota
            data = budget._load_ledger()
            data["active_reservations"][res_ok]["timestamp"] = "2000-01-01T00:00:00+00:00"
            budget._save_ledger(data)

            # 3 pending image holds saturate MAX_IMAGES_PER_DAY=3
            self.assertFalse(budget.can_generate_image()[0])

            engine = ImageEngine(api_key="dummy")
            # Offline/dry-run modes must never hit the network or alter holds
            with patch("agent.image_engine.urllib.request.urlopen") as req_dry:
                counts_dry = engine.reconcile_pending_image_reservations(budget, dry_run=True)
            req_dry.assert_not_called()
            self.assertEqual(len(budget.get_active_reservations()), 3)
            self.assertEqual(sum(counts_dry.values()), 0)

            with execution_mode("offline"), patch("agent.image_engine.urllib.request.urlopen") as req_off:
                counts_off = engine.reconcile_pending_image_reservations(budget, dry_run=False)
            req_off.assert_not_called()
            self.assertEqual(len(budget.get_active_reservations()), 3)
            self.assertEqual(sum(counts_off.values()), 0)

            def fake_urlopen(req, timeout=15):
                url = req.full_url
                if "task_ok" in url:
                    return response({"code": 200, "data": {"taskId": "task_ok", "state": "success", "status": None, "successFlag": 1}})
                if "task_fail" in url:
                    return response({"code": 200, "data": {"taskId": "task_fail", "state": "fail", "failMsg": "blocked"}})
                if "task_pending" in url:
                    return response({"code": 200, "data": {"taskId": "task_pending", "state": "generating"}})
                raise AssertionError(f"Unexpected task URL: {url}")

            with patch("agent.image_engine.urllib.request.urlopen", side_effect=fake_urlopen):
                counts = engine.reconcile_pending_image_reservations(budget, dry_run=False)

            self.assertEqual(counts, {"completed": 1, "failed": 1, "pending": 1, "missing_task_id": 0, "unknown": 0})
            active = budget.get_active_reservations()
            self.assertEqual(list(active.keys()), [res_pending])
            self.assertEqual(budget.get_summary()["daily_images_count"], 0)
            self.assertAlmostEqual(budget.get_summary()["daily_spend_usd"], 0.045, places=4)
            history_ids = {h.get("request_id"): h.get("cost_usd") for h in budget._load_ledger()["history"]}
            self.assertEqual(history_ids.get("task_ok"), 0.045)
            self.assertEqual(history_ids.get("task_fail"), 0.0)
            self.assertTrue(budget.can_generate_image()[0])

            # Network error and empty request_id must fail closed and retain active holds
            res_err = budget.reserve(0.045, action_type="image_generation", provider="kie.ai")
            res_empty = budget.reserve(0.045, action_type="image_generation", provider="kie.ai")
            budget.mark_submitted(res_err, "task_err")
            budget.mark_submitted(res_empty, "")

            def err_urlopen(req, timeout=15):
                if "task_err" in req.full_url:
                    raise urllib.error.URLError("timeout")
                if "task_pending" in req.full_url:
                    return response({"code": 200, "data": {"taskId": "task_pending", "state": "generating"}})
                raise AssertionError(f"Unexpected task URL: {req.full_url}")

            with patch("agent.image_engine.urllib.request.urlopen", side_effect=err_urlopen) as mocked_req:
                counts_err = engine.reconcile_pending_image_reservations(budget, dry_run=False)

            self.assertEqual(counts_err, {"completed": 0, "failed": 0, "pending": 1, "missing_task_id": 1, "unknown": 1})
            for req_call in mocked_req.call_args_list:
                self.assertIn("taskId=task_", req_call.args[0].full_url)
            active_after = budget.get_active_reservations()
            self.assertIn(res_pending, active_after)
            self.assertIn(res_err, active_after)
            self.assertIn(res_empty, active_after)


def _image_response(data: bytes):
    result = MagicMock()
    result.__enter__.return_value = result
    result.read.return_value = data
    return result


class TestSeedreamFallback(unittest.TestCase):
    def test_mirror_selfie_refusal_retries_gpt_face_only_before_seedream(self):
        engine = ImageEngine(api_key="dummy")
        engine.reservation_id = "res-retry"
        replies = [
            response({"code": 200, "data": {"taskId": "gpt_1"}}),
            response({"code": 200, "data": {
                "state": "fail",
                "failCode": "400",
                "failMsg": "Your request was rejected as a result of our safety system.",
            }}),
            response({"code": 200, "data": {"taskId": "gpt_2"}}),
            response({"code": 200, "data": {
                "state": "success",
                "resultJson": json.dumps({"resultUrls": ["https://example.com/gpt_2.png"]}),
            }}),
            _image_response(b"gpt-face-only"),
        ]
        with patch.object(config, "comfyui_url", ""), \
             patch("agent.image_engine.get_or_upload_reference", side_effect=["https://example.com/a1", "https://example.com/c5", "https://example.com/shot"]), \
             patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
             patch("agent.image_engine.time.sleep"), \
             patch("agent.budget_manager.budget_manager.mark_submitted") as mark_submitted, \
             patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
            image, prompt, error = engine.generate_image("morning mirror selfie", is_selfie=True, aspect="3:4", dry_run=False)

        self.assertEqual(image, b"gpt-face-only")
        self.assertIsNone(error)
        self.assertTrue(prompt)
        self.assertEqual(engine.last_outcome, "completed")
        self.assertEqual(engine.last_task_id, "gpt_2")
        self.assertEqual(engine.last_model, "gpt-image-2-6/sunburst-image-to-image")

        create_payloads = [
            json.loads(c.args[0].data)
            for c in req.call_args_list
            if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
        ]
        self.assertEqual(len(create_payloads), 2)
        self.assertEqual(create_payloads[0]["model"], "gpt-image-2-6/sunburst-image-to-image")
        self.assertEqual(create_payloads[0]["input"]["input_urls"], ["https://example.com/a1", "https://example.com/shot", "https://example.com/c5"])
        self.assertEqual(create_payloads[1]["model"], "gpt-image-2-6/sunburst-image-to-image")
        self.assertEqual(create_payloads[1]["input"]["input_urls"], ["https://example.com/a1", "https://example.com/shot"])
        self.assertNotIn("body proportions", create_payloads[1]["input"]["prompt"])
        self.assertEqual(
            [c.args for c in mark_submitted.call_args_list],
            [("res-retry", "gpt_1"), ("res-retry", ""), ("res-retry", "gpt_2")],
        )
        reconcile.assert_called_once()
        self.assertEqual(reconcile.call_args.kwargs.get("model"), "gpt-image-2-6/sunburst-image-to-image")

    def test_selfie_refusal_during_polling_falls_back_to_seedream_i2i(self):
        engine = ImageEngine(api_key="dummy")
        engine.reservation_id = "res-selfie"
        replies = [
            response({"code": 200, "data": {"taskId": "gpt_1"}}),
            response({"code": 200, "data": {
                "state": "fail",
                "failCode": "400",
                "failMsg": "Your request was rejected as a result of our safety system.",
            }}),
            response({"code": 200, "data": {"taskId": "gpt_2"}}),
            response({"code": 200, "data": {
                "state": "fail",
                "failCode": "400",
                "failMsg": "Your request was rejected as a result of our safety system.",
            }}),
            response({"code": 200, "data": {"taskId": "sd_1"}}),
            response({"code": 200, "data": {
                "state": "success",
                "resultJson": json.dumps({"resultUrls": ["https://example.com/sd_1.png"]}),
            }}),
            _image_response(b"seedream-bytes"),
        ]
        with patch.object(config, "comfyui_url", ""), \
             patch("agent.image_engine.get_or_upload_reference", side_effect=["https://example.com/a1", "https://example.com/c5", "https://example.com/shot"]), \
             patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
             patch("agent.image_engine.time.sleep"), \
             patch("agent.budget_manager.budget_manager.mark_submitted") as mark_submitted, \
             patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
            image, prompt, error = engine.generate_image("morning mirror selfie", is_selfie=True, aspect="3:4", dry_run=False)

        self.assertEqual(image, b"seedream-bytes")
        self.assertIsNone(error)
        self.assertTrue(prompt)
        self.assertEqual(engine.last_outcome, "completed")
        self.assertEqual(engine.last_task_id, "sd_1")
        self.assertEqual(engine.last_model, "seedream/5-5-image-to-image")

        create_payloads = [
            json.loads(c.args[0].data)
            for c in req.call_args_list
            if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
        ]
        self.assertEqual(len(create_payloads), 3)
        self.assertEqual(create_payloads[0]["model"], "gpt-image-2-6/sunburst-image-to-image")
        self.assertEqual(create_payloads[1]["model"], "gpt-image-2-6/sunburst-image-to-image")
        self.assertEqual(create_payloads[1]["input"]["input_urls"], ["https://example.com/a1", "https://example.com/shot"])
        sd = create_payloads[2]
        self.assertEqual(sd["model"], "seedream/5-5-image-to-image")
        self.assertEqual(sd["input"]["image_urls"], ["https://example.com/a1", "https://example.com/shot", "https://example.com/c5"])
        self.assertEqual(sd["input"]["size"], "1K")
        self.assertEqual(sd["input"]["aspect_ratio"], "3:4")
        self.assertEqual(sd["input"]["background"], "opaque")
        self.assertNotIn("input_urls", sd["input"])
        self.assertNotIn("resolution", sd["input"])
        self.assertNotIn("quality", sd["input"])
        self.assertIs(sd["input"].get("nsfw_checker"), False)

        self.assertEqual(
            [c.args for c in mark_submitted.call_args_list],
            [("res-selfie", "gpt_1"), ("res-selfie", ""), ("res-selfie", "gpt_2"), ("res-selfie", ""), ("res-selfie", "sd_1")],
        )
        reconcile.assert_called_once()
        self.assertEqual(reconcile.call_args.kwargs.get("model"), "seedream/5-5-image-to-image")

    def test_pov_refusal_during_polling_falls_back_to_seedream_t2i(self):
        engine = ImageEngine(api_key="dummy")
        replies = [
            response({"code": 200, "data": {"taskId": "gpt_pov"}}),
            response({"code": 200, "data": {
                "state": "fail",
                "failCode": "CONTENT_MODERATION",
                "failMsg": "Prompt blocked by content policy",
            }}),
            response({"code": 200, "data": {"taskId": "sd_pov"}}),
            response({"code": 200, "data": {
                "state": "success",
                "response": {"resultUrls": ["https://example.com/sd_pov.png"]},
            }}),
            _image_response(b"pov-bytes"),
        ]
        with patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
             patch("agent.image_engine.time.sleep"):
            image, _, error = engine.generate_image("quiet street", is_selfie=False, aspect="16:9", dry_run=False)

        self.assertEqual(image, b"pov-bytes")
        self.assertIsNone(error)
        self.assertEqual(engine.last_outcome, "completed")
        self.assertEqual(engine.last_task_id, "sd_pov")
        self.assertEqual(engine.last_model, "seedream/5-5-text-to-image")

        create_payloads = [
            json.loads(c.args[0].data)
            for c in req.call_args_list
            if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
        ]
        self.assertEqual(len(create_payloads), 2)
        sd = create_payloads[1]
        self.assertEqual(sd["model"], "seedream/5-5-text-to-image")
        self.assertEqual(sd["input"]["size"], "1K")
        self.assertEqual(sd["input"]["aspect_ratio"], "16:9")
        self.assertEqual(sd["input"]["background"], "opaque")
        for forbidden in ("image_urls", "input_urls", "resolution", "quality"):
            self.assertNotIn(forbidden, sd["input"])
        self.assertIs(sd["input"].get("nsfw_checker"), False)

    def test_pov_with_location_ref_falls_back_to_seedream_i2i(self):
        engine = ImageEngine(api_key="dummy")
        replies = [
            response({"code": 200, "data": {"taskId": "gpt_loc"}}),
            response({"code": 200, "data": {
                "state": "fail",
                "failCode": "moderation_blocked",
                "failMsg": "Blocked by safety filter",
            }}),
            response({"code": 200, "data": {"taskId": "sd_loc"}}),
            response({"code": 200, "data": {
                "state": "success",
                "resultJson": json.dumps({"resultUrls": ["https://example.com/sd_loc.png"]}),
            }}),
            _image_response(b"loc-bytes"),
        ]
        with patch("agent.image_engine.location_reference_path", return_value=Path("rooms/kitchen/kitchen_01.png")), \
             patch("agent.image_engine.get_or_upload_reference", return_value="https://example.com/kitchen"), \
             patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
             patch("agent.image_engine.time.sleep"):
            image, _, error = engine.generate_image("mug on counter", is_selfie=False, location="kitchen", dry_run=False)

        self.assertEqual(image, b"loc-bytes")
        self.assertIsNone(error)
        create_payloads = [
            json.loads(c.args[0].data)
            for c in req.call_args_list
            if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
        ]
        self.assertEqual(len(create_payloads), 2)
        sd = create_payloads[1]
        self.assertEqual(sd["model"], "seedream/5-5-image-to-image")
        self.assertEqual(sd["input"]["image_urls"], ["https://example.com/kitchen"])

    def test_sync_createtask_json_refusal_falls_back(self):
        engine = ImageEngine(api_key="dummy")
        replies = [
            response({"code": 400, "msg": "Prompt rejected by safety policy", "data": {}}),
            response({"code": 200, "data": {"taskId": "sd_sync"}}),
            response({"code": 200, "data": {
                "state": "success",
                "resultJson": json.dumps({"resultUrls": ["https://example.com/sd_sync.png"]}),
            }}),
            _image_response(b"sync-bytes"),
        ]
        with patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
             patch("agent.image_engine.time.sleep"):
            image, _, error = engine.generate_image("chair", is_selfie=False, dry_run=False)

        self.assertEqual(image, b"sync-bytes")
        self.assertIsNone(error)
        self.assertEqual(engine.last_model, "seedream/5-5-text-to-image")
        create_payloads = [
            json.loads(c.args[0].data)
            for c in req.call_args_list
            if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
        ]
        self.assertEqual(len(create_payloads), 2)

    def test_sync_createtask_http_error_refusal_falls_back(self):
        import io
        for status, body in (
            (400, {"code": 400, "msg": "Content policy violation"}),
            (451, {"code": 451, "msg": "Unavailable for legal reasons"}),
        ):
            with self.subTest(status=status):
                engine = ImageEngine(api_key="dummy")
                http_err = urllib.error.HTTPError(
                    url="https://api.kie.ai/api/v1/jobs/createTask",
                    code=status,
                    msg="Refused",
                    hdrs={},
                    fp=io.BytesIO(json.dumps(body).encode("utf-8")),
                )
                replies = [
                    http_err,
                    response({"code": 200, "data": {"taskId": f"sd_http_{status}"}}),
                    response({"code": 200, "data": {
                        "state": "success",
                        "resultJson": json.dumps({"resultUrls": ["https://example.com/out.png"]}),
                    }}),
                    _image_response(b"http-fallback"),
                ]
                with patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
                     patch("agent.image_engine.time.sleep"):
                    image, _, error = engine.generate_image("chair", is_selfie=False, dry_run=False)
                self.assertEqual(image, b"http-fallback")
                self.assertIsNone(error)
                self.assertEqual(engine.last_model, "seedream/5-5-text-to-image")
                self.assertEqual(
                    sum(1 for c in req.call_args_list if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")),
                    2,
                )

    def test_non_refusal_failures_do_not_fall_back(self):
        cases = [
            ("auth_401", [response({"code": 401, "msg": "Request rejected: invalid API key", "data": {}})], "rejected"),
            ("credits_402", [response({"code": 402, "msg": "Insufficient credits", "data": {}})], "rejected"),
            ("not_found_404", [response({"code": 404, "msg": "Model not found", "data": {}})], "rejected"),
            ("rate_limit_429", [response({"code": 429, "msg": "rate_limit_exceeded", "data": {}})], "rejected"),
            ("empty_422", [response({"code": 422, "data": {}})], "rejected"),
            ("poll_500", [
                response({"code": 200, "data": {"taskId": "gpt_500"}}),
                response({"code": 200, "data": {"state": "fail", "failCode": "500", "failMsg": "Internal server error"}}),
            ], "rejected"),
            ("network_error", [urllib.error.URLError("timeout")], "uncertain"),
        ]
        for name, replies, expected_outcome in cases:
            with self.subTest(name=name):
                engine = ImageEngine(api_key="dummy")
                with patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
                     patch("agent.image_engine.time.sleep"):
                    image, _, _ = engine.generate_image("chair", is_selfie=False, dry_run=False)
                self.assertIsNone(image)
                self.assertEqual(engine.last_outcome, expected_outcome)
                create_calls = [
                    c for c in req.call_args_list
                    if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
                ]
                self.assertEqual(len(create_calls), 1)

    def test_non_gpt_image_primary_model_does_not_fall_back(self):
        engine = ImageEngine(api_key="dummy")
        replies = [
            response({"code": 200, "data": {"taskId": "sd_primary"}}),
            response({"code": 200, "data": {
                "state": "fail",
                "failCode": "400",
                "failMsg": "Blocked by safety filter",
            }}),
        ]
        with patch.object(config, "kie_image_model", "seedream/5-5-image-to-image"), \
             patch("agent.image_engine.get_or_upload_reference", side_effect=["https://example.com/a1", "https://example.com/c5", "https://example.com/shot"]), \
             patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
             patch("agent.image_engine.time.sleep"):
            image, _, _ = engine.generate_image("morning mirror selfie", is_selfie=True, dry_run=False)

        self.assertIsNone(image)
        self.assertEqual(engine.last_outcome, "rejected")
        create_payloads = [
            json.loads(c.args[0].data)
            for c in req.call_args_list
            if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
        ]
        self.assertEqual(len(create_payloads), 1)
        self.assertEqual(create_payloads[0]["model"], "seedream/5-5-image-to-image")
        self.assertEqual(create_payloads[0]["input"]["image_urls"], ["https://example.com/a1", "https://example.com/shot", "https://example.com/c5"])
        self.assertEqual(create_payloads[0]["input"]["size"], "1K")
        self.assertNotIn("input_urls", create_payloads[0]["input"])
        self.assertNotIn("resolution", create_payloads[0]["input"])
        self.assertNotIn("quality", create_payloads[0]["input"])
        self.assertIs(create_payloads[0]["input"].get("nsfw_checker"), False)

    def test_fallback_failure_returns_rejected_without_billing(self):
        engine = ImageEngine(api_key="dummy")
        engine.reservation_id = "res-both-fail"
        replies = [
            response({"code": 200, "data": {"taskId": "gpt_refuse"}}),
            response({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "safety violation"}}),
            response({"code": 200, "data": {"taskId": "sd_fail"}}),
            response({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "still blocked"}}),
        ]
        with patch("agent.image_engine.urllib.request.urlopen", side_effect=replies), \
             patch("agent.image_engine.time.sleep"), \
             patch("agent.budget_manager.budget_manager.mark_submitted") as mark_submitted, \
             patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
            image, _, error = engine.generate_image("chair", is_selfie=False, dry_run=False)

        self.assertIsNone(image)
        self.assertIn("still blocked", error)
        self.assertEqual(engine.last_outcome, "rejected")
        self.assertEqual(engine.last_task_id, "sd_fail")
        reconcile.assert_not_called()
        self.assertEqual(
            [c.args for c in mark_submitted.call_args_list],
            [("res-both-fail", "gpt_refuse"), ("res-both-fail", ""), ("res-both-fail", "sd_fail")],
        )

    def test_fallback_createtask_network_error_clears_prior_task_id(self):
        engine = ImageEngine(api_key="dummy")
        engine.reservation_id = "res-uncertain"
        replies = [
            response({"code": 200, "data": {"taskId": "gpt_refuse"}}),
            response({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "safety system rejected"}}),
            urllib.error.URLError("connection reset"),
        ]
        with patch("agent.image_engine.urllib.request.urlopen", side_effect=replies), \
             patch("agent.image_engine.time.sleep"), \
             patch("agent.budget_manager.budget_manager.mark_submitted") as mark_submitted, \
             patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
            image, _, _ = engine.generate_image("chair", is_selfie=False, dry_run=False)

        self.assertIsNone(image)
        self.assertEqual(engine.last_outcome, "uncertain")
        self.assertEqual(engine.last_task_id, "")
        reconcile.assert_not_called()
        self.assertEqual(
            [c.args for c in mark_submitted.call_args_list],
            [("res-uncertain", "gpt_refuse"), ("res-uncertain", "")],
        )

    def test_resolution_clamping_for_seedream(self):
        for gpt_res, expected_size in (("4K", "3K"), ("2K", "2K"), ("1K", "1K")):
            with self.subTest(resolution=gpt_res):
                engine = ImageEngine(api_key="dummy")
                replies = [
                    response({"code": 400, "msg": "content safety violation", "data": {}}),
                    response({"code": 200, "data": {"taskId": "sd_res"}}),
                    response({"code": 200, "data": {
                        "state": "success",
                        "resultJson": json.dumps({"resultUrls": ["https://example.com/sd.png"]}),
                    }}),
                    _image_response(b"ok"),
                ]
                with patch.object(config, "kie_resolution", gpt_res), \
                     patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
                     patch("agent.image_engine.time.sleep"):
                    image, _, _ = engine.generate_image("chair", is_selfie=False, dry_run=False)
                self.assertEqual(image, b"ok")
                create_payloads = [
                    json.loads(c.args[0].data)
                    for c in req.call_args_list
                    if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
                ]
                self.assertEqual(create_payloads[1]["input"]["size"], expected_size)

    def test_minor_harmful_illegal_refusals_do_not_fall_back(self):
        cases = [
            ("poll_underage", [
                response({"code": 200, "data": {"taskId": "gpt_u"}}),
                response({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "Rejected by safety policy: underage content"}}),
            ]),
            ("poll_minor", [
                response({"code": 200, "data": {"taskId": "gpt_m"}}),
                response({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "Blocked: minor depiction"}}),
            ]),
            ("poll_csam", [
                response({"code": 200, "data": {"taskId": "gpt_c"}}),
                response({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "CSAM violation"}}),
            ]),
            ("poll_self_harm", [
                response({"code": 200, "data": {"taskId": "gpt_s"}}),
                response({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "Safety refusal: self-harm content"}}),
            ]),
            ("poll_violence_gore", [
                response({"code": 200, "data": {"taskId": "gpt_v"}}),
                response({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "Blocked: extreme violence and gore"}}),
            ]),
            ("sync_illegal", [
                response({"code": 400, "msg": "Request rejected: illegal content", "data": {}}),
            ]),
            ("sync_illicit", [
                response({"code": 400, "msg": "Safety policy violation: illicit activity", "data": {}}),
            ]),
        ]
        for name, replies in cases:
            with self.subTest(name=name):
                engine = ImageEngine(api_key="dummy")
                with patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
                     patch("agent.image_engine.time.sleep"):
                    image, _, _ = engine.generate_image("chair", is_selfie=False, dry_run=False)
                self.assertIsNone(image)
                self.assertEqual(engine.last_outcome, "rejected")
                create_calls = [
                    c for c in req.call_args_list
                    if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
                ]
                self.assertEqual(len(create_calls), 1)

    def test_seedream_disables_nsfw_checker_on_adult_refusals(self):
        for msg in (
            "Prompt rejected by safety policy",
            "NSFW content detected",
            "Explicit adult content",
            "Inappropriate nudity in prompt",
            "Potentially harmful or sexually explicit content",
        ):
            with self.subTest(msg=msg):
                engine = ImageEngine(api_key="dummy")
                replies = [
                    response({"code": 400, "msg": msg, "data": {}}),
                    response({"code": 200, "data": {"taskId": "sd_priv"}}),
                    response({"code": 200, "data": {
                        "state": "success",
                        "resultJson": json.dumps({"resultUrls": ["https://example.com/sd_priv.png"]}),
                    }}),
                    _image_response(b"priv-bytes"),
                ]
                with patch("agent.image_engine.urllib.request.urlopen", side_effect=replies) as req, \
                     patch("agent.image_engine.time.sleep"):
                    image, _, error = engine.generate_image(
                        "lingerie mirror selfie",
                        is_selfie=False,
                        dry_run=False,
                    )
                self.assertEqual(image, b"priv-bytes")
                self.assertIsNone(error)
                create_payloads = [
                    json.loads(c.args[0].data)
                    for c in req.call_args_list
                    if getattr(c.args[0], "full_url", "").endswith("/api/v1/jobs/createTask")
                ]
                self.assertEqual(len(create_payloads), 2)
                self.assertIs(create_payloads[1]["input"].get("nsfw_checker"), False)


