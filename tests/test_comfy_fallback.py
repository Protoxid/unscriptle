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

    def test_prepare_comfy_prompt_body_closeup_keeps_lora_and_trigger(self):
        from agent.comfy_engine import prepare_comfy_prompt, ui_to_api_prompt

        api = ui_to_api_prompt(_sample_ui_workflow())
        for scene in (
            "tightly cropped close-up selfie of waist and hips",
            "bust close-up in a white tank top",
            "hands resting on her bare waist",
        ):
            with self.subTest(scene=scene):
                ready, prompt_used = prepare_comfy_prompt(
                    api,
                    scene,
                    aspect="3:4",
                    is_selfie=True,
                    face_in_photo=False,
                    lora_strength_override="1.2",
                    seed=123,
                )
                self.assertIn("2", ready)
                self.assertEqual(ready["8"]["inputs"]["model"], ["2", 0])
                self.assertEqual(ready["2"]["inputs"]["strength_model"], 1.2)
                self.assertTrue(prompt_used.startswith("tok99, "), prompt_used)
                self.assertNotIn("selfie", prompt_used.lower())
                self.assertEqual(ready["5"]["inputs"]["text"], prompt_used)

    def test_prepare_comfy_prompt_extremity_closeup_bypasses_lora_and_omits_trigger(self):
        from agent.comfy_engine import prepare_comfy_prompt, ui_to_api_prompt

        api = ui_to_api_prompt(_sample_ui_workflow())
        for scene in (
            "hands around a warm ceramic mug",
            "feet in wool socks on the rug",
        ):
            with self.subTest(scene=scene):
                ready, prompt_used = prepare_comfy_prompt(
                    api,
                    scene,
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

    def test_prepare_comfy_prompt_respects_explicit_use_lora_override(self):
        from agent.comfy_engine import prepare_comfy_prompt, ui_to_api_prompt

        api = ui_to_api_prompt(_sample_ui_workflow())
        forced_off, off_prompt = prepare_comfy_prompt(
            api,
            "bare waist and hips",
            is_selfie=True,
            face_in_photo=False,
            use_lora=False,
            seed=12,
        )
        self.assertNotIn("2", forced_off)
        self.assertEqual(forced_off["8"]["inputs"]["model"], ["1", 0])
        self.assertNotIn("tok99", off_prompt)

        forced_on, on_prompt = prepare_comfy_prompt(
            api,
            "hands around a ceramic mug",
            is_selfie=True,
            face_in_photo=False,
            use_lora=True,
            seed=12,
        )
        self.assertIn("2", forced_on)
        self.assertEqual(forced_on["8"]["inputs"]["model"], ["2", 0])
        self.assertTrue(on_prompt.startswith("tok99, "), on_prompt)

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
            "candid handheld phone snapshot",
            "off-center framing",
            "sharp background",
            "natural ambient exposure",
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
        self.assertIn("candid self-timer photo at natural room height", timer)
        self.assertNotIn("phone resting nearby", timer)

        timer_prop = build_comfy_prompt_text("Self-timer propped on books on the bed, kneeling on white sheets", is_selfie=True, face_in_photo=True, trigger="tok99").lower()
        self.assertNotIn("phone resting nearby", timer_prop)
        self.assertNotIn("propped on books", timer_prop)
        self.assertIn("kneeling on white sheets", timer_prop)

        pov_legs = build_comfy_prompt_text("One-handed from chest height, tilted down along the legs, bare thighs in cream shorts", is_selfie=True, face_in_photo=False, trigger="tok99").lower()
        self.assertTrue(pov_legs.startswith("tok99, first-person top-down pov"), pov_legs)
        self.assertNotIn("cropped from the neck down", pov_legs)
        self.assertNotIn("zoomed in on", pov_legs)

        closeup = build_comfy_prompt_text("waist and hips close-up", is_selfie=True, face_in_photo=False, trigger="tok99").lower()
        self.assertNotIn("selfie", closeup)
        self.assertIn("natural unretouched skin texture", closeup)

        pov = build_comfy_prompt_text("photorealistic 8k bokeh wet street", is_selfie=False, face_in_photo=False).lower()
        for wanted in ("casual phone photo", "candid handheld", "sharp background", "wet street"):
            self.assertIn(wanted, pov)
        for bad in ("photorealistic", "8k", "bokeh", "raw"):
            self.assertNotIn(bad, pov)

    def test_multi_word_trigger_extraction_and_deduplication(self):
        from agent.comfy_engine import (
            _extract_template_trigger,
            build_comfy_prompt_text,
            prepare_comfy_prompt,
            ui_to_api_prompt,
        )

        self.assertEqual(_extract_template_trigger("sk99, Example woman, standing by a window"), "sk99, Example woman")
        self.assertEqual(_extract_template_trigger("tok99, portrait at night"), "tok99")
        self.assertEqual(_extract_template_trigger("Candid, standing by window"), "")

        api = ui_to_api_prompt(_sample_ui_workflow())
        api["5"]["inputs"]["text"] = "sk99, Example woman, sample shot"
        built = build_comfy_prompt_text(
            "sk99, Example woman, standing in a kitchen",
            is_selfie=True,
            face_in_photo=True,
            trigger="sk99, Example woman,",
        )
        ready, final = prepare_comfy_prompt(
            api,
            built,
            is_selfie=True,
            face_in_photo=True,
            trigger_override="sk99, Example woman,",
            seed=11,
        )
        self.assertTrue(final.startswith("sk99, Example woman, "))
        self.assertEqual(final.lower().count("sk99"), 1)
        self.assertNotIn(",,", final)
        self.assertEqual(ready["5"]["inputs"]["text"], final)

    def test_lora_loader_updates_both_model_and_clip_and_rejects_invalid_strength(self):
        from agent.comfy_engine import prepare_comfy_prompt

        graph = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
            "2": {"class_type": "LoraLoader", "inputs": {"model": ["1", 0], "clip": ["1", 1], "lora_name": "c.safetensors", "strength_model": 0.7, "strength_clip": 0.7}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": "tok99, portrait"}},
            "8": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["5", 0], "negative": ["5", 0], "seed": 1}},
        }
        ready, _ = prepare_comfy_prompt(graph, "standing indoors", is_selfie=True, lora_strength_override="1.2", seed=5)
        self.assertEqual(ready["2"]["inputs"]["strength_model"], 1.2)
        self.assertEqual(ready["2"]["inputs"]["strength_clip"], 1.2)

        for bad in ("nan", "inf", "-1", "9.5", "abc"):
            res, _ = prepare_comfy_prompt(graph, "standing indoors", is_selfie=True, lora_strength_override=bad, seed=5)
            self.assertEqual(res["2"]["inputs"]["strength_model"], 0.7, bad)
            self.assertEqual(res["2"]["inputs"]["strength_clip"], 0.7, bad)

    def test_multi_lora_preserves_utility_lora_and_handles_missing_upstream(self):
        from agent.comfy_engine import prepare_comfy_prompt

        graph = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
            "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "turbo_4step.safetensors", "strength_model": 1.0}},
            "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": "char_v2.safetensors", "strength_model": 0.9}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "tok99, portrait"}},
            "8": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "positive": ["5", 0], "seed": 1}},
        }
        # Selfie overrides only the character LoRA, keeping turbo untouched
        selfie_g, _ = prepare_comfy_prompt(graph, "at home", is_selfie=True, lora_strength_override="1.2", seed=2)
        self.assertEqual(selfie_g["2"]["inputs"]["strength_model"], 1.0)
        self.assertEqual(selfie_g["3"]["inputs"]["strength_model"], 1.2)
        # POV removes only the character LoRA, keeping turbo wired
        pov_g, _ = prepare_comfy_prompt(graph, "tea mug, no people", is_selfie=False, seed=2)
        self.assertIn("2", pov_g)
        self.assertNotIn("3", pov_g)
        self.assertEqual(pov_g["8"]["inputs"]["model"], ["2", 0])
        # Missing upstream link falls back to strength 0.0 instead of crashing or dangling
        broken = {
            "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "char_v2.safetensors", "strength_model": 0.9}},
            "8": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "seed": 1}},
        }
        broken_pov, _ = prepare_comfy_prompt(broken, "tea mug, no people", is_selfie=False, seed=2)
        self.assertIn("3", broken_pov)
        self.assertEqual(broken_pov["3"]["inputs"]["strength_model"], 0.0)

    def test_looks_formatted_naturally_before_optics_and_buzzwords_stripped_everywhere(self):
        from agent.comfy_engine import build_comfy_prompt_text
        from agent.visual_identity import LOOKS

        scene = "sitting on a sofa" + LOOKS + "clothes, as far as the frame shows them: faded olive hoodie; mug: cinematic chipped white ceramic"
        out = build_comfy_prompt_text(
            scene,
            is_selfie=True,
            face_in_photo=True,
            expression="bokeh tired smirk",
            place="8k Seongsu-dong, Seoul",
            light="photorealistic grey window light",
            trigger="tok99",
        )
        low = out.lower()
        self.assertNotIn("what things in the picture look like", low)
        self.assertNotIn("clothes, as far as the frame shows them", low)
        for bad in ("cinematic", "bokeh", "8k", "photorealistic"):
            self.assertNotIn(bad, low)
        self.assertIn("wearing faded olive hoodie", low)
        self.assertIn("mug, chipped white ceramic", low)
        self.assertLess(low.index("wearing faded olive hoodie"), low.index("seongsu-dong"))
        self.assertLess(low.index("seongsu-dong"), low.index("sharp background"))

        pov = build_comfy_prompt_text("coffee cup on a wooden table, no people", is_selfie=False, place="")
        self.assertEqual(pov.lower().count("no people"), 1)

    def test_comfy_home_place_fallback_when_place_empty(self):
        from agent.comfy_engine import build_comfy_prompt_text
        from agent.memory_store import memory_store

        with patch.object(memory_store, "home_place", return_value="Yeonnam-dong, Seoul"):
            out = build_comfy_prompt_text("a bowl of soup, no people", is_selfie=False, place="")
        self.assertIn("in Yeonnam-dong, Seoul", out)

    def test_modern_comfy_ui_graph_nodes_bypass_reroute_and_positive_tracing(self):
        from agent.comfy_engine import prepare_comfy_prompt, ui_to_api_prompt

        wf = {
            "nodes": [
                {"id": 1, "type": "Note", "mode": 0, "inputs": [], "outputs": [], "widgets_values": ["ignored"]},
                {"id": 2, "type": "UNETLoader", "mode": 0, "inputs": [], "outputs": [{"name": "MODEL", "links": [1]}], "widgets_values": ["flux.safetensors", "default"]},
                {"id": 3, "type": "DualCLIPLoader", "mode": 0, "inputs": [], "outputs": [{"name": "CLIP", "links": [2, 3]}], "widgets_values": ["clip_l.safetensors", "t5.safetensors", "flux", "default"]},
                {"id": 4, "type": "CLIPTextEncode", "mode": 0, "inputs": [{"name": "clip", "link": 2}], "outputs": [{"name": "CONDITIONING", "links": [4]}], "widgets_values": ["ugly, blurry"]},
                {"id": 5, "type": "CLIPTextEncode", "mode": 0, "inputs": [{"name": "clip", "link": 3}], "outputs": [{"name": "CONDITIONING", "links": [5]}], "widgets_values": ["tok99, Woman, portrait"]},
                {"id": 6, "type": "Reroute", "mode": 0, "inputs": [{"name": "", "link": 5}], "outputs": [{"name": "", "links": [6]}], "widgets_values": []},
                {"id": 7, "type": "FluxGuidance", "mode": 0, "inputs": [{"name": "conditioning", "link": 6}], "outputs": [{"name": "CONDITIONING", "links": [7]}], "widgets_values": [3.5]},
                {"id": 8, "type": "ModelSamplingAuraFlow", "mode": 4, "inputs": [{"name": "model", "link": 1}], "outputs": [{"name": "MODEL", "links": [8]}], "widgets_values": [3.0]},
                {"id": 9, "type": "CFGGuider", "mode": 0, "inputs": [{"name": "model", "link": 8}, {"name": "positive", "link": 7}, {"name": "negative", "link": 4}], "outputs": [{"name": "GUIDER", "links": [9]}], "widgets_values": [1.0]},
                {"id": 10, "type": "RandomNoise", "mode": 0, "inputs": [], "outputs": [{"name": "NOISE", "links": []}], "widgets_values": [42, "randomize"]},
                {"id": 11, "type": "MarkdownNote", "mode": 0, "inputs": [], "outputs": [], "widgets_values": {"text": "doc"}},
            ],
            "links": [
                [1, 2, 0, 8, 0, "MODEL"],
                [2, 3, 0, 4, 0, "CLIP"],
                [3, 3, 0, 5, 0, "CLIP"],
                [4, 4, 0, 9, 2, "CONDITIONING"],
                [5, 5, 0, 6, 0, "CONDITIONING"],
                [6, 6, 0, 7, 0, "CONDITIONING"],
                [7, 7, 0, 9, 1, "CONDITIONING"],
                [8, 8, 0, 9, 0, "MODEL"],
            ],
        }
        api = ui_to_api_prompt(wf)
        self.assertNotIn("1", api)
        self.assertNotIn("6", api)
        self.assertNotIn("8", api)
        self.assertNotIn("11", api)
        self.assertEqual(api["2"]["inputs"]["unet_name"], "flux.safetensors")
        self.assertEqual(api["3"]["inputs"]["clip_name1"], "clip_l.safetensors")
        self.assertEqual(api["7"]["inputs"]["conditioning"], ["5", 0])
        self.assertEqual(api["7"]["inputs"]["guidance"], 3.5)
        self.assertEqual(api["9"]["inputs"]["model"], ["2", 0])
        self.assertEqual(api["10"]["inputs"]["noise_seed"], 42)

        ready, _ = prepare_comfy_prompt(api, "morning coffee", is_selfie=True, seed=777)
        # Positive encoder is node 5 (traced through FluxGuidance), NOT negative node 4!
        self.assertEqual(ready["4"]["inputs"]["text"], "ugly, blurry")
        self.assertIn("morning coffee", ready["5"]["inputs"]["text"])
        self.assertEqual(ready["10"]["inputs"]["noise_seed"], 777)

    def test_polling_prefers_output_over_temp_and_aborts_on_connection_refused(self):
        from agent import comfy_engine

        with tempfile.TemporaryDirectory() as tmp:
            wf_path = pathlib.Path(tmp) / "wf.json"
            wf_path.write_text(json.dumps(_sample_ui_workflow()), encoding="utf-8")
            replies = iter([
                _mock_http({"prompt_id": "pid-out"}),
                _mock_http({
                    "pid-out": {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {
                            "99": {"images": [{"filename": "preview.png", "subfolder": "", "type": "temp"}]},
                            "11": {"images": [{"filename": "final.png", "subfolder": "", "type": "output"}]},
                        },
                    }
                }),
                _mock_http(b"final-bytes", is_bytes=True),
            ])
            seen_urls = []

            def fake_open(req, timeout=30):
                seen_urls.append(req.full_url)
                return next(replies)

            with patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", str(wf_path)), \
                 patch("agent.comfy_engine.urllib.request.urlopen", side_effect=fake_open), \
                 patch("agent.comfy_engine.time.sleep"):
                img, _, _, _ = comfy_engine.generate_via_comfyui("mug, no people", is_selfie=False)
            self.assertEqual(img, b"final-bytes")
            self.assertTrue(any("final.png" in u for u in seen_urls))
            self.assertFalse(any("preview.png" in u for u in seen_urls))

            # Connection refused mid-poll aborts promptly (<= 3 attempts, not 180s loop)
            poll_count = {"n": 0}

            def refuse_poll(req, timeout=30):
                if req.full_url.endswith("/prompt"):
                    return _mock_http({"prompt_id": "pid-dead"})
                poll_count["n"] += 1
                raise urllib.error.URLError(ConnectionRefusedError("refused"))

            with patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", str(wf_path)), \
                 patch.object(config, "comfyui_timeout", 180.0), \
                 patch("agent.comfy_engine.urllib.request.urlopen", side_effect=refuse_poll), \
                 patch("agent.comfy_engine.time.sleep"):
                img2, _, _, _ = comfy_engine.generate_via_comfyui("mug, no people", is_selfie=False)
            self.assertIsNone(img2)
            self.assertLessEqual(poll_count["n"], 3)

    def test_load_workflow_resolves_relative_path_against_places_home(self):
        from agent import places
        from agent.comfy_engine import load_workflow

        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp)
            wf = home / "local_wf.json"
            wf.write_text(json.dumps(_sample_ui_workflow()), encoding="utf-8")
            with patch.object(places, "home", return_value=home):
                data, label = load_workflow("http://127.0.0.1:8188", "local_wf.json")
            self.assertIsNotNone(data)
            self.assertEqual(label, "local_wf")

    def test_body_closeup_keeps_non_token_descriptor_and_avoids_duplicate_closeup_prefix(self):
        from agent.comfy_engine import build_comfy_prompt_text
        from agent.persona import worded

        hands = build_comfy_prompt_text(
            "close-up of hands holding a ceramic mug",
            is_selfie=True,
            face_in_photo=False,
            trigger="sk99, Example woman",
        )
        low_hands = hands.lower()
        self.assertNotIn("sk99", low_hands)
        self.assertIn("example woman", low_hands)
        self.assertNotIn("close-up of close-up", low_hands)
        self.assertNotIn("photo of close-up of", low_hands)
        self.assertIn("head and face completely out of frame", low_hands)
        self.assertNotIn("selfie", low_hands)

        waist = build_comfy_prompt_text(
            "her bare waist and hips",
            is_selfie=True,
            face_in_photo=False,
            expression="soft smile",
            trigger="sk99, Example woman",
        )
        self.assertTrue(waist.startswith("sk99, Example woman, "), waist)
        self.assertEqual(waist.lower().count("example woman"), 1)
        self.assertNotIn("a Example woman's", waist)
        self.assertIn("cropped from the neck down", waist.lower())
        self.assertNotIn("head", waist.lower())
        self.assertNotIn("face", waist.lower())
        self.assertNotIn("selfie", waist.lower())
        self.assertNotIn("soft smile", waist.lower())

        tok_only = build_comfy_prompt_text(
            "close-up of hands holding a mug",
            is_selfie=True,
            face_in_photo=False,
            trigger="tok99",
        )
        self.assertNotIn("tok99", tok_only.lower())
        self.assertIn(f"a {worded('woman')}'s hands holding a mug", tok_only)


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

    def test_body_closeup_comfy_fallback_keeps_lora_and_omits_face(self):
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
        self.assertIn("2", sent_prompt)
        self.assertEqual(sent_prompt["8"]["inputs"]["model"], ["2", 0])
        prompt_text = sent_prompt["5"]["inputs"]["text"].lower()
        self.assertTrue(prompt_text.startswith("tok99, "), prompt_text)
        self.assertIn("cropped from the neck down", prompt_text)
        self.assertNotIn("head", prompt_text)
        self.assertNotIn("face", prompt_text)
        self.assertNotIn("selfie", prompt_text)

    def test_hands_closeup_comfy_fallback_bypasses_lora_even_with_back_in_looks(self):
        from agent.visual_identity import LOOKS

        with tempfile.TemporaryDirectory() as tmp:
            wf_path = pathlib.Path(tmp) / "char_wf.json"
            wf_path.write_text(json.dumps(_sample_ui_workflow()), encoding="utf-8")

            engine = ImageEngine(api_key="dummy")
            kie_replies = iter([
                _mock_http({"code": 400, "msg": "NSFW content detected", "data": {}}),
            ])
            comfy_replies = iter([
                _mock_http({"prompt_id": "pid-hands"}),
                _mock_http({
                    "pid-hands": {
                        "status": {"status_str": "success"},
                        "outputs": {"11": {"images": [{"filename": "hands.png", "subfolder": "", "type": "output"}]}},
                    }
                }),
                _mock_http(b"hands-png", is_bytes=True),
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
                    "close-up of her hands holding a ceramic mug" + LOOKS + "room: table by the back wall",
                    is_selfie=True,
                    face_in_photo=False,
                    dry_run=False,
                )

        self.assertEqual(img, b"hands-png")
        self.assertIsNone(err)
        sent_prompt = json.loads(comfy_calls[0].data)["prompt"]
        self.assertNotIn("2", sent_prompt)
        self.assertEqual(sent_prompt["8"]["inputs"]["model"], ["1", 0])
        prompt_text = sent_prompt["5"]["inputs"]["text"].lower()
        self.assertNotIn("tok99", prompt_text)
        self.assertIn("head and face completely out of frame", prompt_text)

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

    def test_comfy_prompt_solo_pores_grain_asymmetrical_closeup_and_body_anchor(self):
        from agent.comfy_engine import build_comfy_prompt_text

        face_selfie = build_comfy_prompt_text(
            "sitting near a window",
            is_selfie=True,
            face_in_photo=True,
            trigger="tok99",
            body_anchor="athletic slender build",
        ).lower()
        for wanted in (
            "front-camera phone selfie at arm's length",
            "solo",
            "subtle smartphone grain",
            "visible pores",
            "athletic slender build",
        ):
            self.assertIn(wanted, face_selfie)

        # Deduplicate body_anchor when already in scene
        dedup = build_comfy_prompt_text(
            "athletic slender build standing by a window",
            is_selfie=True,
            face_in_photo=True,
            trigger="tok99",
            body_anchor="athletic slender build",
        ).lower()
        self.assertEqual(dedup.count("athletic slender build"), 1)

        mirror_cu = build_comfy_prompt_text(
            "mirror photo holding her phone, waist and hips in a ribbed tank and shorts",
            is_selfie=True,
            face_in_photo=False,
            trigger="tok99",
            body_anchor="athletic slender build",
        ).lower()
        for wanted in (
            "holding her phone",
            "crooked off-center",
            "asymmetrical",
            "cropped from the neck down",
            "solo",
            "athletic slender build",
        ):
            self.assertIn(wanted, mirror_cu)
        for bad in ("head", "face", "selfie"):
            self.assertNotIn(bad, mirror_cu)

        non_mirror_cu = build_comfy_prompt_text(
            "waist and hips in a grey tank and shorts",
            is_selfie=True,
            face_in_photo=False,
            trigger="tok99",
            body_anchor="athletic slender build",
        ).lower()
        for wanted in ("crooked off-center asymmetrical", "solo", "cropped from the neck down", "athletic slender build"):
            self.assertIn(wanted, non_mirror_cu)
        for bad in ("head", "face", "selfie"):
            self.assertNotIn(bad, non_mirror_cu)

        # Never inject body_anchor on POV or extremity-only shots
        pov = build_comfy_prompt_text(
            "rain on a cafe window, no people",
            is_selfie=False,
            face_in_photo=False,
            body_anchor="athletic slender build",
        ).lower()
        self.assertNotIn("athletic slender build", pov)

        hands = build_comfy_prompt_text(
            "close-up of hands holding a mug",
            is_selfie=True,
            face_in_photo=False,
            trigger="tok99",
            body_anchor="athletic slender build",
        ).lower()
        self.assertNotIn("athletic slender build", hands)

    def test_comfy_negative_prompt_reinforcement_and_deduplication(self):
        from agent.comfy_engine import build_comfy_negative_extra, prepare_comfy_prompt, ui_to_api_prompt

        neg_face = build_comfy_negative_extra(is_selfie=True, face_in_photo=True).lower()
        neg_cu = build_comfy_negative_extra(is_selfie=True, face_in_photo=False).lower()
        neg_pov = build_comfy_negative_extra(is_selfie=False, face_in_photo=False).lower()

        for base_term in ("watermark", "text", "logo", "signature", "username", "handle", "caption", "plastic skin", "waxy skin"):
            self.assertIn(base_term, neg_face)
            self.assertIn(base_term, neg_cu)
            self.assertIn(base_term, neg_pov)

        self.assertIn("duplicate person", neg_face)
        self.assertIn("multiple people", neg_face)
        self.assertIn("duplicate person", neg_cu)
        self.assertNotIn("duplicate person", neg_pov)

        for asym in (
            "symmetrical composition",
            "centered frontal pose",
            "standing square to camera",
            "level horizon",
            "studio catalog pose",
            "tripod photo",
            "external photographer",
            "mirrored symmetry",
            "dead-center framing",
        ):
            self.assertIn(asym, neg_cu)
            self.assertNotIn(asym, neg_face)
            self.assertNotIn(asym, neg_pov)

        # Distinct negative node gets merged & deduplicated
        graph = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "tok99, portrait"}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "blurry, watermark, Text"}},
            "4": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "seed": 1}},
        }
        ready, _ = prepare_comfy_prompt(graph, "window", is_selfie=True, negative_extra=neg_cu, seed=9)
        merged = ready["3"]["inputs"]["text"]
        parts = [p.strip().lower() for p in merged.split(",") if p.strip()]
        self.assertEqual(parts.count("watermark"), 1)
        self.assertEqual(parts.count("text"), 1)
        self.assertIn("blurry", parts)
        self.assertIn("symmetrical composition", parts)

        # Empty negative_extra leaves negative node untouched
        untouched, _ = prepare_comfy_prompt(graph, "window", is_selfie=True, negative_extra="", seed=9)
        self.assertEqual(untouched["3"]["inputs"]["text"], "blurry, watermark, Text")

        # Shared positive/negative node is NEVER mutated
        shared = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "tok99, portrait"}},
            "4": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["2", 0], "seed": 1}},
        }
        ready_shared, pos_text = prepare_comfy_prompt(shared, "window", is_selfie=True, negative_extra=neg_cu, seed=9)
        self.assertEqual(ready_shared["2"]["inputs"]["text"], pos_text)
        self.assertNotIn("watermark", ready_shared["2"]["inputs"]["text"].lower())

        # ConditioningZeroOut graph is left unchanged
        zero_graph = ui_to_api_prompt(_sample_ui_workflow())
        ready_zero, _ = prepare_comfy_prompt(zero_graph, "window", is_selfie=True, negative_extra=neg_cu, seed=9)
        self.assertEqual(ready_zero["6"]["class_type"], "ConditioningZeroOut")

    def test_moss_workflow_power_lora_resolution_selector_seed_and_preview_bridge(self):
        from agent import comfy_engine
        from agent.comfy_engine import build_comfy_negative_extra, prepare_comfy_prompt

        moss_graph = {
            "627": {"class_type": "CLIPTextEncode", "inputs": {"text": "prompt", "clip": ["755", 0]}},
            "859": {"class_type": "CLIPTextEncode", "inputs": {"text": "worst quality, watermark,", "clip": ["755", 0]}},
            "649": {"class_type": "Seed (rgthree)", "inputs": {"seed": -1}},
            "850": {"class_type": "ResolutionSelector", "inputs": {"aspect_ratio": "3:4 (Portrait Standard)", "megapixels": 1, "multiple": 32}},
            "698": {"class_type": "EmptyLatentImage", "inputs": {"width": ["850", 0], "height": ["850", 1], "batch_size": 1}},
            "735": {"class_type": "PreviewBridge", "inputs": {"image": "PreviewBridge/stale.png [temp]", "images": ["610", 0]}},
            "924": {
                "class_type": "Power Lora Loader (rgthree)",
                "inputs": {
                    "model": ["761", 0],
                    "lora_1": {"on": True, "lora": "moss_image_sft_4step_v2.0_rank1_bf16.safetensors", "strength": 0.5, "strengthTwo": None},
                    "lora_2": {"on": True, "lora": "char_moss_v1.safetensors", "strength": 1.0, "strengthTwo": None},
                    "lora_3": {"on": False, "lora": "disabled_slider.safetensors", "strength": -2, "strengthTwo": None},
                },
            },
            "599": {
                "class_type": "KSamplerAdvanced",
                "inputs": {
                    "noise_seed": ["649", 0],
                    "model": ["924", 0],
                    "positive": ["627", 0],
                    "negative": ["859", 0],
                    "latent_image": ["698", 0],
                },
            },
            "732": {"class_type": "SaveImage", "inputs": {"filename_prefix": "old", "images": ["735", 0]}},
        }

        neg = build_comfy_negative_extra(is_selfie=True, face_in_photo=False)
        ready, _ = prepare_comfy_prompt(
            moss_graph,
            "tok99, crooked off-center mirror photo",
            aspect="9:16",
            is_selfie=True,
            face_in_photo=False,
            lora_override="custom.safetensors",
            lora_strength_override="1.15",
            seed=777,
            negative_extra=neg,
        )
        self.assertTrue(ready["924"]["inputs"]["lora_1"]["on"])
        self.assertEqual(ready["924"]["inputs"]["lora_1"]["strength"], 0.5)
        self.assertTrue(ready["924"]["inputs"]["lora_2"]["on"])
        self.assertEqual(ready["924"]["inputs"]["lora_2"]["lora"], "custom.safetensors")
        self.assertEqual(ready["924"]["inputs"]["lora_2"]["strength"], 1.15)
        self.assertFalse(ready["924"]["inputs"]["lora_3"]["on"])
        self.assertEqual(ready["850"]["inputs"]["aspect_ratio"], "9:16 (Portrait Widescreen)")
        self.assertEqual(ready["698"]["inputs"]["width"], ["850", 0])
        self.assertEqual(ready["698"]["inputs"]["height"], ["850", 1])
        self.assertEqual(ready["649"]["inputs"]["seed"], 777)
        self.assertEqual(ready["599"]["inputs"]["noise_seed"], ["649", 0])
        self.assertEqual(ready["735"]["inputs"]["image"], "")
        self.assertIn("symmetrical composition", ready["859"]["inputs"]["text"].lower())
        self.assertEqual([p.strip().lower() for p in ready["859"]["inputs"]["text"].split(",") if p.strip()].count("watermark"), 1)

        pov_ready, _ = prepare_comfy_prompt(moss_graph, "coffee cup, no people", aspect="3:4", is_selfie=False, seed=888)
        self.assertTrue(pov_ready["924"]["inputs"]["lora_1"]["on"])
        self.assertFalse(pov_ready["924"]["inputs"]["lora_2"]["on"])

        # comfy_engine.check recognizes Power Lora Loader (rgthree) character LoRA
        about = comfy_engine._about_lora(moss_graph, "")
        self.assertTrue(about["ok"])
        self.assertIn("char_moss_v1.safetensors", about["says"])

    def test_generate_via_comfyui_forwards_body_anchor_and_negative_extra(self):
        from agent import comfy_engine

        graph = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
            "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "char.safetensors", "strength_model": 1.0}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "tok99, sample"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "blurry"}},
            "5": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["3", 0], "negative": ["4", 0], "seed": 1}},
            "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "x"}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = pathlib.Path(tmp) / "wf.json"
            wf_path.write_text(json.dumps(graph), encoding="utf-8")
            sent = []
            replies = iter([
                _mock_http({"prompt_id": "pid-ba"}),
                _mock_http({
                    "pid-ba": {
                        "status": {"status_str": "success"},
                        "outputs": {"6": {"images": [{"filename": "ok.png", "subfolder": "", "type": "output"}]}},
                    }
                }),
                _mock_http(b"ok-png", is_bytes=True),
            ])

            def fake_open(req, timeout=30):
                sent.append(req)
                return next(replies)

            with patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", str(wf_path)), \
                 patch.object(config, "comfyui_body_anchor", "tall slender proportions"), \
                 patch("agent.comfy_engine.urllib.request.urlopen", side_effect=fake_open), \
                 patch("agent.comfy_engine.time.sleep"):
                img, _, _, _ = comfy_engine.generate_via_comfyui(
                    "waist and hips close-up in shorts",
                    is_selfie=True,
                    face_in_photo=False,
                )
            self.assertEqual(img, b"ok-png")
            submitted = json.loads(sent[0].data)["prompt"]
            self.assertIn("tall slender proportions", submitted["3"]["inputs"]["text"].lower())
            self.assertIn("symmetrical composition", submitted["4"]["inputs"]["text"].lower())
            self.assertIn("duplicate person", submitted["4"]["inputs"]["text"].lower())

    def test_seed_rgthree_limit_and_resolution_selector_labels(self):
        from agent.comfy_engine import _RESOLUTION_SELECTOR_ASPECTS, prepare_comfy_prompt

        self.assertEqual(_RESOLUTION_SELECTOR_ASPECTS["4:3"], "4:3 (Standard)")
        self.assertEqual(_RESOLUTION_SELECTOR_ASPECTS["2:3"], "2:3 (Portrait Photo)")
        self.assertEqual(_RESOLUTION_SELECTOR_ASPECTS["3:2"], "3:2 (Photo)")
        self.assertEqual(_RESOLUTION_SELECTOR_ASPECTS["21:9"], "21:9 (Ultrawide)")

        graph = {
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "prompt", "clip": ["2", 0]}},
            "3": {"class_type": "Seed (rgthree)", "inputs": {"seed": -1}},
            "4": {"class_type": "KSampler", "inputs": {"seed": ["3", 0], "positive": ["1", 0]}},
        }
        ready_clamped, _ = prepare_comfy_prompt(graph, "test", seed=2**53 - 1)
        self.assertLessEqual(ready_clamped["3"]["inputs"]["seed"], 2**50)
        self.assertGreaterEqual(ready_clamped["3"]["inputs"]["seed"], 0)
        for _ in range(25):
            r, _ = prepare_comfy_prompt(graph, "test")
            self.assertLessEqual(r["3"]["inputs"]["seed"], 2**50)
            self.assertGreaterEqual(r["3"]["inputs"]["seed"], 1)

    def test_comfy_selfie_skin_is_matte_without_sheen(self):
        from agent.visual_identity import _COMFY_SELFIE_SKIN

        low = _COMFY_SELFIE_SKIN.lower()
        self.assertIn("natural unretouched skin texture", low)
        self.assertIn("visible pores", low)
        self.assertNotIn("sheen", low)

    def test_comfy_negative_extra_blocks_oily_skin_and_non_mirror_phone_in_hand(self):
        from agent.comfy_engine import build_comfy_negative_extra

        handheld = build_comfy_negative_extra(is_selfie=True, face_in_photo=True, taken_mode="in hand").lower()
        self.assertIn("oily skin", handheld)
        self.assertIn("glossy skin", handheld)
        self.assertIn("phone in hand", handheld)
        self.assertIn("holding phone", handheld)

        mirror = build_comfy_negative_extra(is_selfie=True, face_in_photo=True, taken_mode="mirror").lower()
        self.assertIn("oily skin", mirror)
        self.assertIn("glossy skin", mirror)
        self.assertNotIn("phone in hand", mirror)
        self.assertNotIn("holding phone", mirror)

        pov = build_comfy_negative_extra(is_selfie=False, face_in_photo=False).lower()
        self.assertIn("oily skin", pov)
        self.assertIn("glossy skin", pov)
        self.assertNotIn("phone in hand", pov)

    def test_without_phone_and_build_comfy_prompt_strip_held_in_one_hand_phrase(self):
        from agent.comfy_engine import build_comfy_prompt_text
        from agent.visual_identity import _without_phone

        cleaned = _without_phone("Arm's-length selfie held in one hand, slightly high angle, cream sweater on sofa")
        self.assertNotIn("held in one hand", cleaned.lower())
        self.assertIn("slightly high angle", cleaned.lower())
        self.assertIn("cream sweater on sofa", cleaned.lower())

        cleaned_out = _without_phone("Selfie held out at arm's length, slightly high angle, cream sweater on sofa")
        self.assertNotIn("held out at arm's length", cleaned_out.lower())
        self.assertIn("slightly high angle", cleaned_out.lower())
        self.assertIn("cream sweater on sofa", cleaned_out.lower())

        self.assertEqual(
            _without_phone("from the sofa, phone slightly high and tilted, cream sweater"),
            "from the sofa, slightly high and tilted, cream sweater",
        )
        self.assertEqual(
            _without_phone("from slightly above, phone tilted, duvet edge"),
            "from slightly above, tilted, duvet edge",
        )
        self.assertEqual(
            _without_phone("phone charger on the wooden floor"),
            "phone charger on the wooden floor",
        )
        self.assertEqual(
            _without_phone("Held out at arm's length in one hand, slightly high angle, cream sweater"),
            "slightly high angle, cream sweater",
        )

        no_bare_phone = build_comfy_prompt_text(
            "from the sofa, phone slightly high and tilted, cream sweater",
            is_selfie=True,
            face_in_photo=True,
            trigger="tok99",
        ).lower()
        self.assertNotIn("phone slightly high", no_bare_phone)

        no_phone_light = build_comfy_prompt_text(
            "curled up on sofa",
            is_selfie=True,
            face_in_photo=True,
            light="Dim blue-grey light from the phone screen with faint cold street glow",
            trigger="tok99",
        ).lower()
        self.assertNotIn("phone screen", no_phone_light)
        self.assertNotIn("from the phone", no_phone_light)
        self.assertIn("faint cold street glow", no_phone_light)

        mirror_light = build_comfy_prompt_text(
            "mirror selfie in bedroom",
            is_selfie=True,
            face_in_photo=True,
            light="warm lamp and phone screen glow",
            trigger="tok99",
        ).lower()
        self.assertIn("warm lamp and phone screen glow", mirror_light)

        out = build_comfy_prompt_text(
            "Arm's-length selfie held in one hand, tilted off-center, cream sweater on a grey sofa",
            is_selfie=True,
            face_in_photo=True,
            trigger="tok99",
        ).lower()
        self.assertIn("front-camera phone selfie at arm's length", out)
        self.assertNotIn("held in one hand", out)

    def test_body_anchor_kept_for_clothed_and_fitted_and_skipped_only_when_buried(self):
        from agent.comfy_engine import build_comfy_prompt_text
        from agent.visual_identity import LOOKS

        anchor = "curvy hourglass figure, large full bust"
        for scene in (
            "buried under a thick white duvet at night",
            "curled up under a white duvet at night",
            "wrapped in a blanket on the sofa",
            "buried under the covers",
            "wrapped in a cream-colored blanket",
            "tucked under the sheets",
        ):
            with self.subTest(buried=scene):
                out = build_comfy_prompt_text(
                    scene,
                    is_selfie=True,
                    face_in_photo=True,
                    trigger="tok99",
                    body_anchor=anchor,
                ).lower()
                self.assertNotIn(anchor, out)

        for scene in (
            "sitting on a sofa wearing an oversized cream chunky knit sweater",
            "walking outside in a hoodie",
            "standing on the street in a wool coat",
            "sitting on the bed edge in a grey cardigan over charcoal turtleneck, duvet half off behind",
            "sitting on a grey sofa" + LOOKS + "clothes: oversized cream chunky knit sweater; duvet: white duvet",
            "wearing a white lace bralette on bed",
            "wearing a fitted satin camisole in warm light",
            "wearing a cropped sweater over a lace bra",
            "silk robe open over lingerie by the window",
            "lounging in an ivory silk slip on a bed under a white duvet",
            "wearing a ribbed tank top on a sofa with a blanket",
            "wearing a satin nightgown with thin straps beside a duvet",
            "wearing a low-cut scoop-neck top in warm lamp light",
            "sitting near a window",
        ):
            with self.subTest(keep=scene):
                out = build_comfy_prompt_text(
                    scene,
                    is_selfie=True,
                    face_in_photo=True,
                    trigger="tok99",
                    body_anchor=anchor,
                ).lower()
                self.assertIn(anchor, out)

    def test_mirror_negative_extra_blocks_two_phones(self):
        from agent.comfy_engine import build_comfy_negative_extra

        neg = build_comfy_negative_extra(is_selfie=True, face_in_photo=True, taken_mode="mirror").lower()
        self.assertIn("two phones", neg)
        self.assertIn("multiple phones", neg)
        self.assertNotIn("holding phone", neg)

    def test_how_taken_distinguishes_body_propped_from_phone_set_down(self):
        from agent.visual_identity import how_taken

        self.assertEqual(how_taken("Propped on the shelf, whole outfit"), "set down")
        self.assertEqual(how_taken("propped on crumpled white pillows, arm-length front-camera selfie"), "in hand")
        self.assertEqual(how_taken("lounging on her side propped lightly on one elbow across satin sheets"), "in hand")
        self.assertEqual(how_taken("Handheld selfie at arm's length, propped against pillows"), "in hand")

    def test_closeup_omits_zoomed_in_on_for_camera_angle_lead(self):
        from agent.comfy_engine import build_comfy_prompt_text

        handheld_cu = build_comfy_prompt_text(
            "Handheld held down toward the lower body, crooked diagonal angle",
            is_selfie=True,
            face_in_photo=False,
            trigger="tok99",
        ).lower()
        self.assertNotIn("zoomed in on handheld", handheld_cu)

        topdown_cu = build_comfy_prompt_text(
            "Top-down view looking down from chest along thighs toward knees",
            is_selfie=True,
            face_in_photo=False,
            trigger="tok99",
        ).lower()
        self.assertNotIn("zoomed in on top-down", topdown_cu)

    def test_format_looks_natural_deduplicates_scene_head_and_redundant_labels(self):
        from agent.visual_identity import format_looks_natural

        scene_head = (
            "Cream chunky knit sweater and grey wool socks on a low grey fabric sofa under a white duvet, "
            "a mug of tea on the side table beside a warm yellow lamp, pale wood floor and cream walls behind, "
            "white electric heater against the wall"
        )
        looks_tail = (
            "clothes, as far as the frame shows them: oversized cream chunky knit wool-blend sweater, thick grey wool socks; "
            "living room: Small apartment living room with cream painted walls, pale wood floor, low grey fabric sofa, white electric heater against the wall, and a side table with a warm yellow lamp; "
            "oversized cream knit: Oversized cream chunky knit wool-blend sweater, loose dropped shoulders, long sleeves; "
            "cream knit shorts: Cream ribbed knit shorts, mid-thigh, elastic waist; "
            "mug: chipped white ceramic"
        )
        out = format_looks_natural(looks_tail, scene_head).lower()
        self.assertNotIn("small apartment living room with cream painted walls", out)
        self.assertNotIn("oversized cream knit, oversized cream chunky knit", out)
        self.assertIn("cream ribbed knit shorts, mid-thigh, elastic waist", out)
        self.assertIn("mug, chipped white ceramic", out)


class TestComfyPrimaryFalseFallbackChain(unittest.TestCase):
    def _write_workflow(self, tmp: str) -> str:
        wf_path = pathlib.Path(tmp) / "char_wf.json"
        wf_path.write_text(json.dumps(_sample_ui_workflow()), encoding="utf-8")
        return str(wf_path)

    def _comfy_success_replies(self, image_bytes: bytes = b"comfy-ok"):
        return iter([
            _mock_http({"prompt_id": "pid-fb"}),
            _mock_http({
                "pid-fb": {
                    "status": {"status_str": "success"},
                    "outputs": {"11": {"images": [{"filename": "fb.png", "subfolder": "", "type": "output"}]}},
                }
            }),
            _mock_http(image_bytes, is_bytes=True),
        ])

    def test_gpt_success_skips_comfyui_when_not_primary(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = self._write_workflow(tmp)
            engine = ImageEngine(api_key="dummy")
            engine.reservation_id = "res-gpt-ok"
            kie_replies = iter([
                _mock_http({"code": 200, "data": {"taskId": "gpt_ok"}}),
                _mock_http({"code": 200, "data": {
                    "state": "success",
                    "resultJson": json.dumps({"resultUrls": ["https://example.com/gpt_ok.png"]}),
                }}),
                _mock_http(b"gpt-png", is_bytes=True),
            ])
            comfy_calls = []

            def route_urlopen(req, timeout=30):
                if req.full_url.startswith("http://127.0.0.1:8188"):
                    comfy_calls.append(req)
                    raise AssertionError("ComfyUI must not be called when GPT succeeds")
                return next(kie_replies)

            with patch.object(config, "comfyui_primary", False), \
                 patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", wf_path), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen), \
                 patch("agent.image_engine.time.sleep"), \
                 patch("agent.budget_manager.budget_manager.mark_submitted"), \
                 patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
                img, _, err = engine.generate_image("quiet street corner", is_selfie=False, dry_run=False)

        self.assertEqual(img, b"gpt-png")
        self.assertIsNone(err)
        self.assertEqual(engine.last_outcome, "completed")
        self.assertEqual(engine.last_task_id, "gpt_ok")
        self.assertEqual(engine.last_model, config.kie_pov_model)
        self.assertEqual(comfy_calls, [])
        reconcile.assert_called_once()
        self.assertEqual(reconcile.call_args.args[1], config.image_price_usd)

    def test_kie_unavailable_triggers_comfyui_and_reconciles_zero(self):
        cases = [
            ("json_402", lambda: _mock_http({"code": 402, "msg": "Insufficient credits", "data": {}})),
            ("http_402", lambda: urllib.error.HTTPError("https://api.kie.ai/api/v1/jobs/createTask", 402, "Payment Required", {}, io.BytesIO(b'{"code":402,"msg":"Insufficient credits"}'))),
            ("http_401", lambda: urllib.error.HTTPError("https://api.kie.ai/api/v1/jobs/createTask", 401, "Unauthorized", {}, io.BytesIO(b'{"code":401,"msg":"Invalid API key"}'))),
            ("http_429", lambda: urllib.error.HTTPError("https://api.kie.ai/api/v1/jobs/createTask", 429, "Too Many Requests", {}, io.BytesIO(b'{"code":429,"msg":"rate limit"}'))),
            ("http_503", lambda: urllib.error.HTTPError("https://api.kie.ai/api/v1/jobs/createTask", 503, "Service Unavailable", {}, io.BytesIO(b'{"code":503,"msg":"Service unavailable"}'))),
            ("url_error", lambda: urllib.error.URLError("connection timed out")),
            ("timeout_error", lambda: TimeoutError("read timed out")),
        ]
        for name, make_kie_err in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                wf_path = self._write_workflow(tmp)
                engine = ImageEngine(api_key="dummy")
                engine.reservation_id = f"res-{name}"
                comfy_replies = self._comfy_success_replies(f"comfy-{name}".encode())

                def route_urlopen(req, timeout=30, _comfy=comfy_replies, _kie=make_kie_err):
                    if req.full_url.startswith("http://127.0.0.1:8188"):
                        return next(_comfy)
                    val = _kie()
                    if isinstance(val, BaseException):
                        raise val
                    return val

                with patch.object(config, "comfyui_primary", False), \
                     patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                     patch.object(config, "comfyui_workflow", wf_path), \
                     patch("urllib.request.urlopen", side_effect=route_urlopen), \
                     patch("agent.comfy_engine.time.sleep"), \
                     patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
                    img, _, err = engine.generate_image("cup on a table", is_selfie=False, dry_run=False)

                self.assertEqual(img, f"comfy-{name}".encode())
                self.assertIsNone(err)
                self.assertEqual(engine.last_outcome, "completed")
                self.assertEqual(engine.last_task_id, "pid-fb")
                self.assertEqual(engine.last_model, "comfyui:char_wf")
                reconcile.assert_called_once()
                self.assertEqual(reconcile.call_args.args[1], 0.0)
                self.assertEqual(reconcile.call_args.kwargs["model"], "comfyui:char_wf")

    def test_missing_kie_api_key_falls_back_to_comfyui_and_bills_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = self._write_workflow(tmp)
            engine = ImageEngine(api_key="")
            engine.api_key = ""
            engine.reservation_id = "res-no-key"
            comfy_replies = self._comfy_success_replies(b"comfy-no-key")

            def route_urlopen(req, timeout=30):
                self.assertTrue(req.full_url.startswith("http://127.0.0.1:8188"))
                return next(comfy_replies)

            with patch.object(config, "comfyui_primary", False), \
                 patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", wf_path), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen), \
                 patch("agent.comfy_engine.time.sleep"), \
                 patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
                img, _, err = engine.generate_image("quiet street", is_selfie=False, dry_run=False)

        self.assertEqual(img, b"comfy-no-key")
        self.assertIsNone(err)
        self.assertEqual(engine.last_outcome, "completed")
        self.assertEqual(engine.last_task_id, "pid-fb")
        self.assertEqual(engine.last_model, "comfyui:char_wf")
        reconcile.assert_called_once()
        self.assertEqual(reconcile.call_args.args[1], 0.0)

    def test_kie_unavailable_when_comfyui_offline_does_not_fall_back_to_seedream(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = self._write_workflow(tmp)
            engine = ImageEngine(api_key="dummy")
            kie_calls = []

            def route_urlopen(req, timeout=30):
                if req.full_url.startswith("http://127.0.0.1:8188"):
                    raise urllib.error.URLError("connection refused")
                kie_calls.append(req)
                return _mock_http({"code": 402, "msg": "Insufficient credits", "data": {}})

            with patch.object(config, "comfyui_primary", False), \
                 patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", wf_path), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen):
                img, _, _ = engine.generate_image("cup on a table", is_selfie=False, dry_run=False)

        self.assertIsNone(img)
        self.assertEqual(engine.last_outcome, "rejected")
        self.assertEqual(len(kie_calls), 1)

    def test_identity_ref_upload_failure_falls_back_to_comfyui(self):
        for face_in_photo in (True, False):
            with self.subTest(face_in_photo=face_in_photo), tempfile.TemporaryDirectory() as tmp:
                wf_path = self._write_workflow(tmp)
                engine = ImageEngine(api_key="dummy")
                engine.reservation_id = f"res-ref-{face_in_photo}"
                comfy_replies = self._comfy_success_replies(b"comfy-ref-fb")

                def route_urlopen(req, timeout=30, _comfy=comfy_replies):
                    self.assertTrue(req.full_url.startswith("http://127.0.0.1:8188"))
                    return next(_comfy)

                with patch.object(config, "comfyui_primary", False), \
                     patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                     patch.object(config, "comfyui_workflow", wf_path), \
                     patch("agent.image_engine.get_or_upload_reference", return_value=None), \
                     patch("urllib.request.urlopen", side_effect=route_urlopen), \
                     patch("agent.comfy_engine.time.sleep"), \
                     patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
                    img, _, err = engine.generate_image(
                        "mirror selfie in hallway" if face_in_photo else "bare waist close-up",
                        is_selfie=True,
                        face_in_photo=face_in_photo,
                        dry_run=False,
                    )

                self.assertEqual(img, b"comfy-ref-fb")
                self.assertIsNone(err)
                self.assertEqual(engine.last_outcome, "completed")
                self.assertEqual(engine.last_task_id, "pid-fb")
                self.assertEqual(engine.last_model, "comfyui:char_wf")
                reconcile.assert_called_once()
                self.assertEqual(reconcile.call_args.args[1], 0.0)

    def test_soft_refusal_comfyui_offline_keeps_face_only_then_seedream_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = self._write_workflow(tmp)
            engine = ImageEngine(api_key="dummy")
            engine.reservation_id = "res-chain"
            kie_replies = iter([
                _mock_http({"code": 200, "data": {"taskId": "gpt_full"}}),
                _mock_http({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "safety system rejected"}}),
                _mock_http({"code": 200, "data": {"taskId": "gpt_face"}}),
                _mock_http({"code": 200, "data": {"state": "fail", "failCode": "400", "failMsg": "safety system rejected"}}),
                _mock_http({"code": 200, "data": {"taskId": "sd_final"}}),
                _mock_http({"code": 200, "data": {
                    "state": "success",
                    "resultJson": json.dumps({"resultUrls": ["https://example.com/sd_final.png"]}),
                }}),
                _mock_http(b"sd-chain-ok", is_bytes=True),
            ])
            order = []

            def route_urlopen(req, timeout=30):
                if req.full_url.startswith("http://127.0.0.1:8188"):
                    order.append("comfy")
                    raise urllib.error.URLError("connection refused")
                if req.full_url.endswith("/api/v1/jobs/createTask"):
                    payload = json.loads(req.data)
                    order.append((payload["model"], len(payload["input"].get("input_urls") or payload["input"].get("image_urls") or [])))
                return next(kie_replies)

            with patch.object(config, "comfyui_primary", False), \
                 patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", wf_path), \
                 patch("agent.image_engine.get_or_upload_reference", side_effect=["https://example.com/a1", "https://example.com/c5", "https://example.com/shot"]), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen), \
                 patch("agent.image_engine.time.sleep"), \
                 patch("agent.budget_manager.budget_manager.mark_submitted"), \
                 patch("agent.budget_manager.budget_manager.reconcile"):
                img, _, err = engine.generate_image("morning mirror selfie", is_selfie=True, dry_run=False)

        self.assertEqual(img, b"sd-chain-ok")
        self.assertIsNone(err)
        self.assertEqual(
            order,
            [
                ("gpt-image-2-6/sunburst-image-to-image", 3),
                "comfy",
                ("gpt-image-2-6/sunburst-image-to-image", 2),
                ("seedream/5-5-image-to-image", 3),
            ],
        )

    def test_comfyui_primary_true_runs_comfy_first_and_skips_kie(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = self._write_workflow(tmp)
            engine = ImageEngine(api_key="dummy")
            engine.reservation_id = "res-primary"
            comfy_replies = self._comfy_success_replies(b"primary-comfy")

            def route_urlopen(req, timeout=30):
                self.assertTrue(req.full_url.startswith("http://127.0.0.1:8188"))
                return next(comfy_replies)

            with patch.object(config, "comfyui_primary", True), \
                 patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", wf_path), \
                 patch("urllib.request.urlopen", side_effect=route_urlopen), \
                 patch("agent.comfy_engine.time.sleep"), \
                 patch("agent.budget_manager.budget_manager.reconcile") as reconcile:
                img, _, err = engine.generate_image("rainy window", is_selfie=False, dry_run=False)

        self.assertEqual(img, b"primary-comfy")
        self.assertIsNone(err)
        self.assertEqual(engine.last_outcome, "completed")
        self.assertEqual(engine.last_model, "comfyui:char_wf")
        reconcile.assert_called_once()
        self.assertEqual(reconcile.call_args.args[1], 0.0)

    def test_image_prompt_request_dataclass_matches_keyword_args_and_is_frozen(self):
        from dataclasses import FrozenInstanceError

        from agent.visual_identity import ImagePromptRequest, build_image_prompt

        req = ImagePromptRequest(
            scene_description="sitting by the window",
            mood="quiet",
            is_selfie=True,
            location_ref=True,
            place="Seoul",
            face_in_photo=True,
            light="soft daylight",
            include_body_ref=False,
        )
        self.assertEqual(
            build_image_prompt(req),
            build_image_prompt(
                scene_description="sitting by the window",
                mood="quiet",
                is_selfie=True,
                location_ref=True,
                place="Seoul",
                face_in_photo=True,
                light="soft daylight",
                include_body_ref=False,
            ),
        )
        with self.assertRaises(FrozenInstanceError):
            req.mood = "loud"  # type: ignore[misc]

    def test_wants_intentional_blur_and_blur_aware_comfy_optics_and_negative(self):
        from agent import comfy_engine
        from agent.comfy_engine import build_comfy_prompt_text, prepare_comfy_prompt
        from agent.visual_identity import comfy_phone_optics, wants_intentional_blur

        for blur_scene in (
            "quick hallway selfie with slight motion blur",
            "late night snap with hand-shake blur",
            "walking home with camera shake",
            "soft focus bedroom snap in dim lamp light",
            "slightly blurry dark-room selfie",
            "out-of-focus background shot in kitchen",
        ):
            with self.subTest(blur_scene=blur_scene):
                self.assertTrue(wants_intentional_blur(blur_scene))
                out = build_comfy_prompt_text(blur_scene, is_selfie=True, face_in_photo=True, trigger="tok99").lower()
                self.assertNotIn("sharp background", out)
                self.assertNotIn(",,", out)

        for sharp_scene in (
            "sitting at a cafe table by the window",
            "front-camera selfie with no motion blur",
            "mirror selfie, not blurry, crisp light",
            "avoid blur in the kitchen",
        ):
            with self.subTest(sharp_scene=sharp_scene):
                self.assertFalse(wants_intentional_blur(sharp_scene))
                out = build_comfy_prompt_text(sharp_scene, is_selfie=True, face_in_photo=True, trigger="tok99").lower()
                self.assertIn("sharp background", out)

        self.assertIn("sharp background", comfy_phone_optics(allow_blur=False))
        self.assertNotIn("sharp background", comfy_phone_optics(allow_blur=True))

        graph = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
            "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "char.safetensors", "strength_model": 1.0}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "tok99, sample"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "worst quality, blurry, out of focus, watermark, Text"}},
            "5": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["3", 0], "negative": ["4", 0], "seed": 1}},
            "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "x"}},
        }
        ready_blur, _ = prepare_comfy_prompt(
            graph,
            "quick hallway selfie with motion blur",
            is_selfie=True,
            negative_extra="plastic skin, watermark",
            seed=9,
        )
        neg_blur = [t.strip().lower() for t in ready_blur["4"]["inputs"]["text"].split(",") if t.strip()]
        self.assertNotIn("blurry", neg_blur)
        self.assertNotIn("out of focus", neg_blur)
        self.assertIn("worst quality", neg_blur)
        self.assertIn("watermark", neg_blur)
        self.assertIn("plastic skin", neg_blur)

        ready_sharp, _ = prepare_comfy_prompt(
            graph,
            "sitting quietly by the window",
            is_selfie=True,
            negative_extra="plastic skin, watermark",
            seed=9,
        )
        neg_sharp = [t.strip().lower() for t in ready_sharp["4"]["inputs"]["text"].split(",") if t.strip()]
        self.assertIn("blurry", neg_sharp)
        self.assertIn("out of focus", neg_sharp)

        # End-to-end generate_via_comfyui omits "sharp background" and strips "blurry"/"out of focus"
        with tempfile.TemporaryDirectory() as tmp:
            wf_path = pathlib.Path(tmp) / "wf.json"
            wf_path.write_text(json.dumps(graph), encoding="utf-8")
            sent = []
            replies = iter([
                _mock_http({"prompt_id": "pid-blur"}),
                _mock_http({
                    "pid-blur": {
                        "status": {"status_str": "success"},
                        "outputs": {"6": {"images": [{"filename": "ok.png", "subfolder": "", "type": "output"}]}},
                    }
                }),
                _mock_http(b"blur-png", is_bytes=True),
            ])

            def fake_open(req, timeout=30):
                sent.append(req)
                return next(replies)

            with patch.object(config, "comfyui_url", "http://127.0.0.1:8188"), \
                 patch.object(config, "comfyui_workflow", str(wf_path)), \
                 patch("agent.comfy_engine.urllib.request.urlopen", side_effect=fake_open), \
                 patch("agent.comfy_engine.time.sleep"):
                img, _, _, _ = comfy_engine.generate_via_comfyui(
                    "goofy hallway selfie with hand-shake blur",
                    is_selfie=True,
                    face_in_photo=True,
                )
            self.assertEqual(img, b"blur-png")
            submitted = json.loads(sent[0].data)["prompt"]
            self.assertNotIn("sharp background", submitted["3"]["inputs"]["text"].lower())
            submitted_neg = [t.strip().lower() for t in submitted["4"]["inputs"]["text"].split(",") if t.strip()]
            self.assertNotIn("blurry", submitted_neg)
            self.assertNotIn("out of focus", submitted_neg)
            self.assertIn("watermark", submitted_neg)


if __name__ == "__main__":
    unittest.main()
