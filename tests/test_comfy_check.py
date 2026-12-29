"""Whether somebody else's ComfyUI fits: the test in Studio, and no picture from a workflow the app cannot put its prompt into."""

import io
import json
import pathlib
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from agent import comfy_engine
from agent.config import config

URL = "http://127.0.0.1:8188"
LINK = ["MODEL"]


def combo(*values):
    return [list(values)]


# What ComfyUI says about its nodes, cut down to what the test looks at. The last loader uses the newer way to write a list.
NODES = {
    "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": combo("base.safetensors")}}},
    "LoraLoaderModelOnly": {"input": {"required": {"model": LINK, "lora_name": ["COMBO", {"options": ["mira.safetensors", "turbo_8step.safetensors", "people\\mira2.safetensors"]}],
                                                   "strength_model": ["FLOAT", {}]}}},
    "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {}], "clip": ["CLIP"]}}},
    "CLIPTextEncodeFlux": {"input": {"required": {"clip_l": ["STRING", {}], "t5xxl": ["STRING", {}], "clip": ["CLIP"]}}},
    "KSampler": {"input": {"required": {"seed": ["INT", {}], "model": LINK, "positive": ["CONDITIONING"], "negative": ["CONDITIONING"]}}},
    "SaveImage": {"input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING", {}]}}, "output_node": True},
}


def workflow(lora="mira.safetensors", encoder="CLIPTextEncode") -> dict:
    words = {"clip": ["1", 1], **({"text": "OLD"} if encoder == "CLIPTextEncode" else {"clip_l": "OLD", "t5xxl": "OLD"})}
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
        "3": {"class_type": encoder, "inputs": words},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "blurry"}},
        "5": {"class_type": "KSampler", "inputs": {"seed": 1, "model": ["2", 0] if lora else ["1", 0], "positive": ["3", 0], "negative": ["4", 0]}},
        "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "x"}},
    }
    if lora:
        graph["2"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": lora, "strength_model": 1.0}}
    return graph


class TestCheck(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = pathlib.Path(folder.name)
        self.asked = []

    def look(self, graph, lora="", url=URL, up=True):
        (self.home / "mine.json").write_text(json.dumps(graph), encoding="utf-8")

        def get(address, timeout=5):
            self.asked.append(address)
            if not up:
                raise urllib.error.URLError("down")
            name = address.rsplit("/", 1)[1]
            return {"system": {}} if name == "system_stats" else {name: NODES[name]} if name in NODES else {}
        with patch.object(comfy_engine, "_get", side_effect=get):
            return comfy_engine.check(url, "mine.json", lora, home=self.home)

    def test_a_workflow_that_fits_passes_and_nothing_is_drawn(self):
        rows = self.look(workflow())
        self.assertEqual([r["ok"] for r in rows], [True, True, True], rows)
        self.assertIn("mira.safetensors", rows[2]["says"])
        self.assertTrue(all(a.startswith(URL + "/system_stats") or a.startswith(URL + "/object_info/") for a in self.asked), self.asked)

    def test_comfyui_that_is_off_or_missing_is_said_first(self):
        rows = self.look(workflow(), up=False)
        self.assertEqual([r["ok"] for r in rows], [False])
        self.assertIn(URL, rows[0]["says"])
        self.assertEqual([r["ok"] for r in comfy_engine.check("", "mine.json", home=self.home)], [False])
        self.assertEqual([r["ok"] for r in comfy_engine.check("ftp://x", "mine.json", home=self.home)], [False])

    def test_a_workflow_that_is_not_there(self):
        with patch.object(comfy_engine, "_get", return_value={}), patch.object(comfy_engine, "load_workflow", return_value=(None, "")):
            rows = comfy_engine.check(URL, "gone", home=self.home)
            self.assertEqual([r["ok"] for r in rows], [True, False])
            self.assertIn("gone", rows[1]["says"])
            self.assertEqual(comfy_engine.check(URL, "", home=self.home)[1]["ok"], False)

    def test_no_place_for_the_prompt(self):
        rows = self.look(workflow(encoder="CLIPTextEncodeFlux"))
        self.assertFalse(rows[1]["ok"])
        self.assertIn("CLIP Text Encode", rows[1]["says"])

    def test_missing_nodes_files_and_settings_are_named(self):
        odd, lost, nothing = workflow(), workflow(), workflow()
        odd["7"] = {"class_type": "FancyLoader", "inputs": {}}
        self.assertIn("FancyLoader", self.look(odd)[1]["says"])
        odd = workflow()
        odd["1"]["inputs"]["ckpt_name"] = "other.safetensors"
        self.assertIn("other.safetensors", self.look(odd)[1]["says"])
        del lost["2"]["inputs"]["strength_model"]
        self.assertIn("Export (API)", self.look(lost)[1]["says"])
        del nothing["6"]
        self.assertIn("saves no picture", self.look(nothing)[1]["says"])
        for graph in (odd, lost, nothing):
            self.assertFalse(self.look(graph)[1]["ok"])

    def test_without_a_lora_of_the_character_there_is_a_warning(self):
        for graph in (workflow(lora=""), workflow(lora="turbo_8step.safetensors")):
            row = self.look(graph)[2]
            self.assertIsNone(row["ok"])
            self.assertIn("different face", row["says"])

    def test_the_lora_typed_in_studio_counts(self):
        self.assertTrue(self.look(workflow(), lora="people/mira2.safetensors")[2]["ok"])
        gone = self.look(workflow(), lora="gone.safetensors")
        self.assertIn("gone.safetensors", gone[1]["says"])
        self.assertFalse(gone[1]["ok"])
        self.assertEqual(len(gone), 2, "it cannot be missing and in use")
        nowhere = self.look(workflow(lora=""), lora="mira.safetensors")[2]
        self.assertIsNone(nowhere["ok"])
        self.assertIn("no LoRA node", nowhere["says"])


    def test_a_lora_given_as_a_whole_path_is_found(self):
        for path, name in (("C:\\Comfy\\models\\loras\\mira.safetensors", "mira.safetensors"), ('"C:\\Comfy\\models\\loras\\people\\mira2.safetensors"', "people\\mira2.safetensors"),
                           ("/home/x/loras/mira.safetensors", "mira.safetensors")):
            rows = self.look(workflow(), lora=path)
            self.assertEqual([r["ok"] for r in rows], [True, True, True], rows)
            self.assertIn(f"The LoRA {name} ", rows[2]["says"])
        self.assertIn("gone.safetensors", self.look(workflow(), lora="C:\\x\\gone.safetensors")[1]["says"])

    def test_a_workflow_path_copied_with_quotes_is_read(self):
        path = self.home / "copied.json"
        path.write_text("{}", encoding="utf-8")
        self.assertEqual(comfy_engine.load_workflow("", f'"{path}"'), ({}, "copied"))


class TestNoForeignPicture(unittest.TestCase):
    def test_comfyui_gets_the_name_it_knows_and_not_the_path(self):
        sent = []

        def answer(request, timeout=30):
            sent.append(request)
            if request.full_url.endswith("/prompt"):
                raise urllib.error.URLError("enough")
            name = request.full_url.rsplit("/", 1)[1]
            return io.BytesIO(json.dumps({name: NODES.get(name)}).encode())
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "w.json"
            path.write_text(json.dumps(workflow()), encoding="utf-8")
            with patch.object(config, "comfyui_url", URL), patch.object(config, "comfyui_workflow", str(path)), \
                 patch.object(config, "comfyui_lora", "D:\\loras\\people\\mira2.safetensors"), patch("agent.comfy_engine.urllib.request.urlopen", side_effect=answer):
                comfy_engine.generate_via_comfyui("reading in a cafe", place="Oslo")
        graph = json.loads(sent[-1].data)["prompt"]
        self.assertEqual(graph["2"]["inputs"]["lora_name"], "people\\mira2.safetensors")

    def test_the_prompt_never_lands_in_the_negative_box_or_nowhere(self):
        self.assertIsNone(comfy_engine._positive_encode_id(workflow(encoder="CLIPTextEncodeFlux")))
        self.assertEqual(comfy_engine._positive_encode_id(workflow()), "3")

    def test_joined_prompts_and_unknown_samplers_still_work(self):
        joined = workflow()
        joined["8"] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": ["3", 0], "conditioning_2": ["4", 0]}}
        joined["5"]["inputs"]["positive"] = ["8", 0]
        self.assertEqual(comfy_engine._positive_encode_id(joined), "3")
        custom = workflow()
        custom["5"]["class_type"] = "FancySampler"
        self.assertEqual(comfy_engine._positive_encode_id(custom), "3")

    def test_such_a_workflow_is_not_sent_to_comfyui(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "w.json"
            path.write_text(json.dumps(workflow(encoder="CLIPTextEncodeFlux")), encoding="utf-8")
            with patch.object(config, "comfyui_url", URL), patch.object(config, "comfyui_workflow", str(path)), \
                 patch("agent.comfy_engine.urllib.request.urlopen") as sent:
                self.assertEqual(comfy_engine.generate_via_comfyui("reading in a cafe", place="Oslo"), (None, "", "", ""))
            sent.assert_not_called()


if __name__ == "__main__":
    unittest.main()
