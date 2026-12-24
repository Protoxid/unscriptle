"""Tests for optional local ComfyUI fallback between Kie GPT Image and Seedream 5.5."""

import io
import json
import pathlib
import tempfile
import unittest
import urllib.error
import urllib.parse
from unittest.mock import MagicMock, patch

from agent.config import config
from agent.image_engine import ImageEngine


def _mock_http(body, *, is_bytes: bool = False):
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    resp.read.return_value = body if is_bytes else json.dumps(body).encode("utf-8")
    return resp


def _sample_ui_workflow() -> dict:
    """Generic UI-format workflow matching the CheckpointLoaderSimple + LoraLoaderModelOnly + CLIPLoader + KSampler layout."""
    return {
        "last_node_id": 12,
        "last_link_id": 11,
        "nodes": [
            {
                "id": 1,
                "type": "CheckpointLoaderSimple",
                "mode": 0,
                "inputs": [],
                "outputs": [{"name": "MODEL", "type": "MODEL", "links": [1]}],
                "widgets_values": ["base_ckpt.safetensors"],
            },
            {
                "id": 2,
                "type": "LoraLoaderModelOnly",
                "mode": 0,
                "inputs": [{"name": "model", "type": "MODEL", "link": 1}],
                "outputs": [{"name": "MODEL", "type": "MODEL", "links": [4]}],
                "widgets_values": ["char_lora.safetensors", 1],
            },
            {
                "id": 4,
                "type": "CLIPLoader",
                "mode": 0,
                "inputs": [],
                "outputs": [{"name": "CLIP", "type": "CLIP", "links": [2]}],
                "widgets_values": ["qwen_clip.safetensors", "krea2", "default"],
            },
            {
                "id": 5,
                "type": "CLIPTextEncode",
                "mode": 0,
                "inputs": [{"name": "clip", "type": "CLIP", "link": 2}],
                "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": [3, 5]}],
                "widgets_values": ["tok99, sample portrait by window"],
            },
            {
                "id": 6,
                "type": "ConditioningZeroOut",
                "mode": 0,
                "inputs": [{"name": "conditioning", "type": "CONDITIONING", "link": 3}],
                "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": [6]}],
                "widgets_values": [],
            },
            {
                "id": 7,
                "type": "EmptySD3LatentImage",
                "mode": 0,
                "inputs": [],
                "outputs": [{"name": "LATENT", "type": "LATENT", "links": [7]}],
                "widgets_values": [896, 1152, 1],
            },
            {
                "id": 8,
                "type": "KSampler",
                "mode": 0,
                "inputs": [
                    {"name": "model", "type": "MODEL", "link": 4},
                    {"name": "positive", "type": "CONDITIONING", "link": 5},
                    {"name": "negative", "type": "CONDITIONING", "link": 6},
                    {"name": "latent_image", "type": "LATENT", "link": 7},
                ],
                "outputs": [{"name": "LATENT", "type": "LATENT", "links": [8]}],
                "widgets_values": [11, "fixed", 10, 1, "euler", "simple", 1],
            },
            {
                "id": 9,
                "type": "VAELoader",
                "mode": 0,
                "inputs": [],
                "outputs": [{"name": "VAE", "type": "VAE", "links": [9]}],
                "widgets_values": ["image_vae.safetensors"],
            },
            {
                "id": 10,
                "type": "VAEDecode",
                "mode": 0,
                "inputs": [
                    {"name": "samples", "type": "LATENT", "link": 8},
                    {"name": "vae", "type": "VAE", "link": 9},
                ],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [10]}],
                "widgets_values": [],
            },
            {
                "id": 11,
                "type": "SaveImage",
                "mode": 0,
                "inputs": [{"name": "images", "type": "IMAGE", "link": 10}],
                "outputs": [{"name": "images", "type": "IMAGE", "links": []}],
                "widgets_values": ["tok99"],
            },
        ],
        "links": [
            [1, 1, 0, 2, 0, "MODEL"],
            [2, 4, 0, 5, 0, "CLIP"],
            [3, 5, 0, 6, 0, "CONDITIONING"],
            [4, 2, 0, 8, 0, "MODEL"],
            [5, 5, 0, 8, 1, "CONDITIONING"],
            [6, 6, 0, 8, 2, "CONDITIONING"],
            [7, 7, 0, 8, 3, "LATENT"],
            [8, 8, 0, 10, 0, "LATENT"],
            [9, 9, 0, 10, 1, "VAE"],
            [10, 10, 0, 11, 0, "IMAGE"],
        ],
    }


class TestComfyWorkflowConversion(unittest.TestCase):
    def test_ui_to_api_prompt_wires_nodes_and_drops_control_after_generate(self):
        from agent.comfy_engine import ui_to_api_prompt

        api = ui_to_api_prompt(_sample_ui_workflow())
        self.assertEqual(api["1"]["class_type"], "CheckpointLoaderSimple")
        self.assertEqual(api["1"]["inputs"]["ckpt_name"], "base_ckpt.safetensors")

        self.assertEqual(api["2"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(api["2"]["inputs"]["model"], ["1", 0])
        self.assertEqual(api["2"]["inputs"]["lora_name"], "char_lora.safetensors")
        self.assertEqual(api["2"]["inputs"]["strength_model"], 1)

        self.assertEqual(api["4"]["inputs"], {
            "clip_name": "qwen_clip.safetensors",
            "type": "krea2",
            "device": "default",
        })
        self.assertEqual(api["5"]["inputs"]["clip"], ["4", 0])
        self.assertEqual(api["5"]["inputs"]["text"], "tok99, sample portrait by window")
        self.assertEqual(api["6"]["inputs"]["conditioning"], ["5", 0])
        self.assertEqual(api["7"]["inputs"], {"width": 896, "height": 1152, "batch_size": 1})

        ks = api["8"]["inputs"]
        self.assertEqual(ks["model"], ["2", 0])
        self.assertEqual(ks["positive"], ["5", 0])
        self.assertEqual(ks["negative"], ["6", 0])
        self.assertEqual(ks["latent_image"], ["7", 0])
        self.assertEqual(ks["seed"], 11)
        self.assertEqual(ks["steps"], 10)
        self.assertEqual(ks["cfg"], 1)
        self.assertEqual(ks["sampler_name"], "euler")
        self.assertEqual(ks["scheduler"], "simple")
        self.assertEqual(ks["denoise"], 1)

        self.assertEqual(api["9"]["inputs"]["vae_name"], "image_vae.safetensors")
        self.assertEqual(api["10"]["inputs"], {"samples": ["8", 0], "vae": ["9", 0]})
        self.assertEqual(api["11"]["inputs"]["images"], ["10", 0])

    def test_prepare_comfy_prompt_selfie_keeps_lora_and_trigger(self):
        from agent.comfy_engine import prepare_comfy_prompt, ui_to_api_prompt

        api = ui_to_api_prompt(_sample_ui_workflow())
        ready, prompt_used = prepare_comfy_prompt(
            api,
            "wearing a black coat on a rainy street",
            aspect="3:4",
            is_selfie=True,
            seed=4242,
        )
        self.assertIn("2", ready)
        self.assertEqual(ready["8"]["inputs"]["model"], ["2", 0])
        self.assertEqual(ready["8"]["inputs"]["seed"], 4242)
        self.assertEqual(ready["7"]["inputs"]["width"], 896)
        self.assertEqual(ready["7"]["inputs"]["height"], 1152)
        self.assertEqual(ready["11"]["inputs"]["filename_prefix"], "unscriptle")
        self.assertTrue(prompt_used.startswith("tok99, "))
        self.assertEqual(ready["5"]["inputs"]["text"], prompt_used)

    def test_prepare_comfy_prompt_pov_bypasses_lora_and_omits_trigger(self):
        from agent.comfy_engine import prepare_comfy_prompt, ui_to_api_prompt

        api = ui_to_api_prompt(_sample_ui_workflow())
        ready, prompt_used = prepare_comfy_prompt(
            api,
            "quiet rain on a cafe window, no people",
            aspect="16:9",
            is_selfie=False,
            seed=999,
        )
        self.assertNotIn("2", ready)
        self.assertEqual(ready["8"]["inputs"]["model"], ["1", 0])
        self.assertEqual(ready["7"]["inputs"]["width"], 1344)
        self.assertEqual(ready["7"]["inputs"]["height"], 768)
        self.assertNotIn("tok99", prompt_used)
        self.assertEqual(ready["5"]["inputs"]["text"], prompt_used)

    def test_prepare_comfy_prompt_applies_env_overrides_and_accepts_api_format(self):
        from agent.comfy_engine import prepare_comfy_prompt, ui_to_api_prompt

        api_input = ui_to_api_prompt(_sample_ui_workflow())
        passthrough = ui_to_api_prompt(api_input)
        self.assertEqual(passthrough, api_input)

        ready, prompt_used = prepare_comfy_prompt(
            passthrough,
            "mirror snapshot",
            aspect="1:1",
            is_selfie=True,
            lora_override="custom_lora.safetensors",
            lora_strength_override="0.85",
            trigger_override="mytrig",
            seed=7,
        )
        self.assertEqual(ready["2"]["inputs"]["lora_name"], "custom_lora.safetensors")
        self.assertEqual(ready["2"]["inputs"]["strength_model"], 0.85)
        self.assertEqual(ready["7"]["inputs"]["width"], 1024)
        self.assertEqual(ready["7"]["inputs"]["height"], 1024)
        self.assertTrue(prompt_used.startswith("mytrig, "))

    def test_prepare_comfy_prompt_body_closeup_bypasses_lora_and_omits_trigger(self):
        from agent.comfy_engine import prepare_comfy_prompt, ui_to_api_prompt

        api = ui_to_api_prompt(_sample_ui_workflow())
        ready, prompt_used = prepare_comfy_prompt(
            api,
            "tightly cropped close-up selfie of waist and hips",
            aspect="3:4",
            is_selfie=True,
            face_in_photo=False,
            seed=123,
        )
        self.assertNotIn("2", ready)
        self.assertEqual(ready["8"]["inputs"]["model"], ["1", 0])
        self.assertNotIn("tok99", prompt_used)
        self.assertNotIn("selfie", prompt_used.lower())
        self.assertEqual(ready["5"]["inputs"]["text"], prompt_used)

    def test_build_comfy_prompt_text_uses_genuine_selfie_framing(self):
        from agent.comfy_engine import build_comfy_prompt_text

        handheld = build_comfy_prompt_text(
            "photorealistic cinematic 8k bokeh raw photo wearing a hoodie on the sofa holding her phone",
            is_selfie=True,
            face_in_photo=True,
            light="cool grey window daylight",
            trigger="tok99",
        ).lower()
        for wanted in (
            "front-camera phone selfie at arm's length",
            "candid handheld camera-roll snapshot",
            "casual off-center framing",
            "deep focus with background sharp and in focus",
            "authentic ambient exposure",
            "lit by cool grey window daylight",
            "natural unretouched skin texture",
            "wearing a hoodie on the sofa",
        ):
            self.assertIn(wanted, handheld)
        self.assertNotIn("holding her phone", handheld)
        for bad in (
            "raw", "35mm", "beauty filter",
            "photorealistic", "cinematic", "8k", "bokeh", "one arm extending",
        ):
            self.assertNotIn(bad, handheld)

        mirror = build_comfy_prompt_text("mirror selfie in the hallway", is_selfie=True, face_in_photo=True, trigger="tok99").lower()
        self.assertIn("mirror selfie holding a phone in front of an ordinary mirror", mirror)

        timer = build_comfy_prompt_text("propped on a shelf, full outfit", is_selfie=True, face_in_photo=True, trigger="tok99").lower()
        self.assertIn("self-timer phone photo with the phone resting nearby", timer)

        closeup = build_comfy_prompt_text("waist and hips close-up", is_selfie=True, face_in_photo=False, trigger="tok99").lower()
        self.assertNotIn("selfie", closeup)
        self.assertIn("natural unretouched skin texture", closeup)

        pov = build_comfy_prompt_text("photorealistic 8k bokeh wet street", is_selfie=False, face_in_photo=False).lower()
        for wanted in ("casual phone photo", "candid handheld camera-roll snapshot", "deep focus with background sharp and in focus", "wet street"):
            self.assertIn(wanted, pov)
        for bad in ("photorealistic", "8k", "bokeh", "raw"):
            self.assertNotIn(bad, pov)


class TestComfyFallbackOrder(unittest.TestCase):
    def test_gpt_refusal_uses_comfyui_before_seedream_and_bills_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = pathlib.Path(tmp) / "char_wf.json"
            wf_path.write_text(json.dumps(_sample_ui_workflow()), encoding="utf-8")

            engine = ImageEngine(api_key="dummy")
            engine.reservation_id = "res-comfy-ok"
            kie_replies = iter([
                _mock_http({"code": 200, "data": {"taskId": "gpt_ref"}}),
                _mock_http({"code": 200, "data": {
                    "state": "fail",
                    "failCode": "400",
                    "failMsg": "Your request was rejected by our safety system.",
                }}),
            ])
            comfy_replies = iter([
                _mock_http({"prompt_id": "pid-123"}),
                _mock_http({
                    "pid-123": {
                        "status": {"status_str": "success"},
                        "outputs": {
                            "11": {
                                "images": [{"filename": "out_00001_.png", "subfolder": "", "type": "output"}],
                            }
                        },
                    }
                }),
                _mock_http(b"comfy-png", is_bytes=True),
            ])
            kie_calls = []
            comfy_calls = []

            def route_urlopen(req, timeout=30):
                if req.full_url.startswith("http://127.0.0.1:8188"):
                    comfy_calls.append(req)
                    return next(comfy_replies)
                kie_calls.append(req)
                return next(kie_replies)

            with patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", str(wf_path)), \
                 patch("agent.image_engine.get_or_upload_reference", side_effect=["https://example.com/a1", "https://example.com/c5", "https://example.com/shot"]), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen), \
                 patch("agent.image_engine.time.sleep"), \
                 patch("agent.comfy_engine.time.sleep"), \
                 patch("agent.budget_manager.budget_manager.mark_submitted"), \
                 patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
                img, _, err = engine.generate_image("late night mirror selfie", is_selfie=True, aspect="3:4", dry_run=False)

        self.assertEqual(img, b"comfy-png")
        self.assertIsNone(err)
        self.assertEqual(engine.last_outcome, "completed")
        self.assertEqual(engine.last_task_id, "pid-123")
        self.assertEqual(engine.last_model, "comfyui:char_wf")

        kie_creates = [r for r in kie_calls if r.full_url.endswith("/api/v1/jobs/createTask")]
        self.assertEqual(len(kie_creates), 1)

        sent_prompt = json.loads(comfy_calls[0].data)["prompt"]
        self.assertEqual(sent_prompt["2"]["inputs"]["lora_name"], "char_lora.safetensors")
        self.assertTrue(sent_prompt["5"]["inputs"]["text"].startswith("tok99, "))

        reconcile.assert_called_once()
        self.assertEqual(reconcile.call_args.args[1], 0.0)
        self.assertEqual(reconcile.call_args.kwargs["model"], "comfyui:char_wf")

    def test_comfyui_unreachable_falls_through_to_seedream(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = pathlib.Path(tmp) / "char_wf.json"
            wf_path.write_text(json.dumps(_sample_ui_workflow()), encoding="utf-8")

            engine = ImageEngine(api_key="dummy")
            engine.reservation_id = "res-comfy-down"
            kie_replies = iter([
                _mock_http({"code": 400, "msg": "NSFW content detected", "data": {}}),
                _mock_http({"code": 200, "data": {"taskId": "sd_after_comfy"}}),
                _mock_http({"code": 200, "data": {
                    "state": "success",
                    "resultJson": json.dumps({"resultUrls": ["https://example.com/sd.png"]}),
                }}),
                _mock_http(b"seedream-png", is_bytes=True),
            ])
            kie_calls = []

            def route_urlopen(req, timeout=30):
                if req.full_url.startswith("http://127.0.0.1:8188"):
                    raise urllib.error.URLError("connection refused")
                kie_calls.append(req)
                return next(kie_replies)

            with patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", str(wf_path)), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen), \
                 patch("agent.image_engine.time.sleep"), \
                 patch("agent.budget_manager.budget_manager.mark_submitted"), \
                 patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
                img, _, err = engine.generate_image("chair by window", is_selfie=False, dry_run=False)

        self.assertEqual(img, b"seedream-png")
        self.assertIsNone(err)
        self.assertEqual(engine.last_model, "seedream/5-5-text-to-image")
        kie_creates = [json.loads(r.data) for r in kie_calls if r.full_url.endswith("/api/v1/jobs/createTask")]
        self.assertEqual(len(kie_creates), 2)
        self.assertIs(kie_creates[1]["input"]["nsfw_checker"], False)
        reconcile.assert_called_once()
        self.assertEqual(reconcile.call_args.args[1], config.image_price_usd)

    def test_hard_refusal_skips_both_comfyui_and_seedream(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = pathlib.Path(tmp) / "char_wf.json"
            wf_path.write_text(json.dumps(_sample_ui_workflow()), encoding="utf-8")

            engine = ImageEngine(api_key="dummy")
            kie_replies = iter([
                _mock_http({"code": 400, "msg": "Rejected by safety policy: minor depiction", "data": {}}),
            ])
            kie_calls = []
            comfy_calls = []

            def route_urlopen(req, timeout=30):
                if req.full_url.startswith("http://127.0.0.1:8188"):
                    comfy_calls.append(req)
                    raise AssertionError("ComfyUI should not be called on hard refusal")
                kie_calls.append(req)
                return next(kie_replies)

            with patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", str(wf_path)), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen):
                img, _, _ = engine.generate_image("chair", is_selfie=False, dry_run=False)

        self.assertIsNone(img)
        self.assertEqual(engine.last_outcome, "rejected")
        self.assertEqual(comfy_calls, [])
        kie_creates = [r for r in kie_calls if r.full_url.endswith("/api/v1/jobs/createTask")]
        self.assertEqual(len(kie_creates), 1)

    def test_workflow_loaded_from_comfyui_library_by_name(self):
        from agent.comfy_engine import load_workflow

        with patch("agent.comfy_engine.urllib.request.urlopen", return_value=_mock_http(_sample_ui_workflow())) as req:
            data, label = load_workflow("http://127.0.0.1:8188", "my_workflow")

        self.assertIsNotNone(data)
        self.assertEqual(label, "my_workflow")
        expected_url = f"http://127.0.0.1:8188/api/userdata/{urllib.parse.quote('workflows/my_workflow.json', safe='')}"
        self.assertEqual(req.call_args.args[0].full_url, expected_url)

    def test_body_closeup_comfy_fallback_bypasses_lora_and_adds_no_face(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = pathlib.Path(tmp) / "char_wf.json"
            wf_path.write_text(json.dumps(_sample_ui_workflow()), encoding="utf-8")

            engine = ImageEngine(api_key="dummy")
            kie_replies = iter([
                _mock_http({"code": 400, "msg": "NSFW content detected", "data": {}}),
            ])
            comfy_replies = iter([
                _mock_http({"prompt_id": "pid-cu"}),
                _mock_http({
                    "pid-cu": {
                        "status": {"status_str": "success"},
                        "outputs": {"11": {"images": [{"filename": "cu.png", "subfolder": "", "type": "output"}]}},
                    }
                }),
                _mock_http(b"cu-png", is_bytes=True),
            ])
            comfy_calls = []

            def route_urlopen(req, timeout=30):
                if req.full_url.startswith("http://127.0.0.1:8188"):
                    comfy_calls.append(req)
                    return next(comfy_replies)
                return next(kie_replies)

            with patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", str(wf_path)), \
                 patch("agent.image_engine.get_or_upload_reference", return_value="https://example.com/body"), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen), \
                 patch("agent.comfy_engine.time.sleep"):
                img, _, err = engine.generate_image(
                    "close-up of her bare waist and hips",
                    is_selfie=True,
                    face_in_photo=False,
                    dry_run=False,
                )

        self.assertEqual(img, b"cu-png")
        self.assertIsNone(err)
        sent_prompt = json.loads(comfy_calls[0].data)["prompt"]
        self.assertNotIn("2", sent_prompt)
        self.assertEqual(sent_prompt["8"]["inputs"]["model"], ["1", 0])
        prompt_text = sent_prompt["5"]["inputs"]["text"].lower()
        self.assertNotIn("tok99", prompt_text)
        self.assertIn("no face", prompt_text)
        self.assertIn("no head", prompt_text)

    def test_comfy_fallback_forwards_scene_light(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = pathlib.Path(tmp) / "char_wf.json"
            wf_path.write_text(json.dumps(_sample_ui_workflow()), encoding="utf-8")

            engine = ImageEngine(api_key="dummy")
            kie_replies = iter([
                _mock_http({"code": 400, "msg": "NSFW content detected", "data": {}}),
            ])
            comfy_replies = iter([
                _mock_http({"prompt_id": "pid-lit"}),
                _mock_http({
                    "pid-lit": {
                        "status": {"status_str": "success"},
                        "outputs": {"11": {"images": [{"filename": "lit.png", "subfolder": "", "type": "output"}]}},
                    }
                }),
                _mock_http(b"lit-png", is_bytes=True),
            ])
            comfy_calls = []

            def route_urlopen(req, timeout=30):
                if req.full_url.startswith("http://127.0.0.1:8188"):
                    comfy_calls.append(req)
                    return next(comfy_replies)
                return next(kie_replies)

            with patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", str(wf_path)), \
                 patch("agent.image_engine.get_or_upload_reference", side_effect=["https://example.com/a1", "https://example.com/c5", "https://example.com/shot"]), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen), \
                 patch("agent.comfy_engine.time.sleep"):
                img, _, err = engine.generate_image(
                    "standing inside a corner store",
                    is_selfie=True,
                    light="warm fluorescent corner shop light",
                    dry_run=False,
                )

        self.assertEqual(img, b"lit-png")
        self.assertIsNone(err)
        sent_prompt = json.loads(comfy_calls[0].data)["prompt"]
        self.assertIn("lit by warm fluorescent corner shop light", sent_prompt["5"]["inputs"]["text"].lower())


if __name__ == "__main__":
    unittest.main()
