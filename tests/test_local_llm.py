"""Models on the owner's own computer (LM Studio, llama.cpp, Ollama): they cost nothing, need no key, and nothing they are asked goes elsewhere."""
import contextlib
import io
import json
import os
import pathlib
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from agent import local_llm
from agent.budget_manager import budget_manager
from agent.config import AgentConfig, config
from agent.generator import generator
from agent.model_catalog import catalog
from agent.runtime import execution_mode
from studio import accounts
from studio.store import Refused, Store

HOME = "http://127.0.0.1:1234/v1"
LM_STUDIO = {"/api/v0/models": {"data": [
    {"id": "qwen-vl", "type": "vlm", "state": "loaded", "max_context_length": 262144, "loaded_context_length": 32768},
    {"id": "gemma", "type": "llm", "state": "not-loaded", "max_context_length": 262144}, {"id": "nomic", "type": "embeddings"}]}}
LLAMA = {"/props": {"default_generation_settings": {"n_ctx": 16384}, "modalities": {"vision": True}},
         "/v1/models": {"data": [{"id": "C:/models/some.gguf"}]}}
OLLAMA = {"/api/tags": {"models": [{"name": "gemma4:12b"}, {"name": "qwen3:8b"}]}, "/api/ps": {"models": [{"name": "gemma4:12b", "context_length": 4096}]},
          "/api/show": {"capabilities": ["completion", "vision"]}, "/v1/models": {"data": [{"id": "gemma4:12b"}]}}


def said(text, finish="stop", **usage):
    return {"id": "x", "choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": usage or {"prompt_tokens": 10, "completion_tokens": 3}}


class Net:
    """The network: only what is listed answers, and everything asked is kept."""

    def __init__(self, pages=None, chat=()):
        self.pages, self.chat, self.asked, self.sent = pages or {}, list(chat), [], []

    def __call__(self, request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        self.asked.append(url)
        if url.endswith("/chat/completions"):
            self.sent.append((url, json.loads(request.data), dict(request.headers), timeout))
            answer = self.chat.pop(0) if self.chat else said("hey")
            if isinstance(answer, Exception):
                raise answer
        else:
            path = "/" + url.split("/", 3)[3]
            if path not in self.pages:
                raise urllib.error.HTTPError(url, 404, "no", {}, None)
            answer = self.pages[path]
        found = io.BytesIO(json.dumps(answer).encode())
        return contextlib.closing(found)


class WithLocal(unittest.TestCase):
    def setUp(self):
        self.use(local_llm_url=HOME)
        local_llm.forget()
        self.addCleanup(local_llm.forget)
        live = execution_mode("live")
        live.__enter__()
        self.addCleanup(live.__exit__, None, None, None)
        for p in (patch.object(generator, "openrouter_key", "secret-key"), patch("time.sleep"), patch("sys.stdout", io.StringIO())):
            p.start()
            self.addCleanup(p.stop)

    def use(self, **settings):
        for name, value in settings.items():
            p = patch.object(config, name, value)
            p.start()
            self.addCleanup(p.stop)

    def net(self, pages=None, chat=()):
        net = Net(LM_STUDIO if pages is None else pages, chat)
        p = patch("urllib.request.urlopen", net)
        p.start()
        self.addCleanup(p.stop)
        return net


class TestAsking(WithLocal):
    def test_it_is_asked_at_home_without_a_key_and_costs_nothing(self):
        net = self.net()
        with patch.object(budget_manager, "reserve") as reserve, patch.object(budget_manager, "reconcile") as booked:
            text, model = generator._call_llm("SYS", "hi", max_tokens=100, model_override="local/gemma", private=True, keep="operator")
        self.assertEqual((text, model), ("hey", "local/gemma"))
        (url, body, headers, timeout), = net.sent
        self.assertEqual((url, body["model"]), (HOME + "/chat/completions", "gemma"))
        self.assertNotIn("secret-key", json.dumps(headers))
        self.assertFalse({"provider", "session_id", "plugins", "reasoning"} & set(body))
        self.assertEqual(timeout, config.local_llm_timeout)
        reserve.assert_not_called()
        booked.assert_not_called()
        self.assertEqual(generator.last_call_cost, 0.0)
        self.assertFalse([u for u in net.asked if "openrouter" in u])

    def test_it_still_answers_when_the_money_is_used_up(self):
        self.use(primary_text_model="anthropic/claude-haiku-5.5", fallback_text_model="local/gemma", daily_ai_budget=0.0)
        self.net()
        self.assertEqual(generator._call_llm("SYS", "hi"), ("hey", "local/gemma"))

    def test_what_a_local_model_cannot_answer_does_not_go_to_the_cloud(self):
        self.use(primary_text_model="anthropic/claude-haiku-5.5", fallback_text_model="deepseek/deepseek-v4.1-flash", operator_text_model="local/gemma",
                 orchestrator_model="local/gemma", post_text_model="anthropic/claude-sonnet-5.6")
        down = urllib.error.URLError(ConnectionRefusedError())
        net = self.net(chat=[down] * 12)
        self.assertIsNone(generator._call_operator_llm("SYS", "secret")[0])
        self.assertIsNone(generator.call_orchestrator_llm("SYS", "secret")[0])
        self.assertTrue(net.sent)
        self.assertFalse([u for u in net.asked if "openrouter" in u])

    def test_thinking_is_off_unless_wanted_and_a_server_that_refuses_the_switch_is_asked_without_it(self):
        net = self.net(chat=[urllib.error.HTTPError("u", 400, "unknown field", {}, None), said("ok")])
        self.assertEqual(generator._call_llm("S", "hi", model_override="local/gemma", reasoning_effort="low")[0], "ok")
        self.assertEqual((net.sent[0][1]["reasoning_effort"], net.sent[0][1]["chat_template_kwargs"]), ("none", {"enable_thinking": False}))
        self.assertFalse({"reasoning_effort", "chat_template_kwargs"} & set(net.sent[1][1]))
        self.use(local_llm_thinking=True)
        generator._call_llm("S", "hi", model_override="local/gemma", reasoning_effort="low")
        self.assertEqual(net.sent[2][1]["reasoning_effort"], "low")

    def test_thoughts_written_into_the_answer_are_cut_off(self):
        self.net(chat=[said("<think>he seems\nsad</think>\n\nhey"), said("<think>never done")])
        self.assertEqual(generator._call_llm("S", "hi", model_override="local/gemma")[0], "hey")
        self.assertIsNone(generator._call_llm("S", "hi", model_override="local/gemma")[0])

    def test_thoughts_whose_beginning_the_server_kept_to_itself_are_cut_off_too(self):
        """Many templates open the thinking in the prompt, so only its end is in the answer."""
        self.net(chat=[said("He seems tired, I should be kind.\n</think>\n\nhey you"), said("still at it</think>"), said("hey <think> is a funny word")])
        self.assertEqual(generator._call_llm("S", "hi", model_override="local/gemma")[0], "hey you")
        self.assertIsNone(generator._call_llm("S", "hi", model_override="local/gemma")[0])
        self.assertEqual(generator._call_llm("S", "hi", model_override="local/gemma")[0], "hey <think> is a funny word")

    def test_a_waiting_time_of_zero_is_no_limit(self):
        """0 as it stands would end every question before the answer can come."""
        self.use(local_llm_timeout=0)
        net = self.net()
        self.assertEqual(generator._call_llm("S", "hi", model_override="local/gemma")[0], "hey")
        self.assertIsNone(net.sent[0][3])

    def test_ollama_is_understood_without_the_tag_it_adds_itself(self):
        pages = {**OLLAMA, "/api/tags": {"models": [{"name": "llama3:latest"}, {"name": "qwen3:8b"}]}, "/api/ps": {"models": [{"name": "llama3:latest", "context_length": 4096}]}}
        self.net(pages)
        self.assertEqual(local_llm.about("local/llama3")["context"], 4096)
        self.assertEqual(local_llm.about("local/qwen3"), {})  # another tag than the usual one has to be named

    def test_an_answer_to_half_a_prompt_is_not_used(self):
        """Ollama cuts a long prompt without a word, and her instructions are in it."""
        self.net(OLLAMA)
        self.assertEqual(generator._call_llm("S", "hi", model_override="local/gemma4:12b")[0], "hey")
        self.assertIsNone(generator._call_llm("word " * 8000, "hi", model_override="local/gemma4:12b")[0])

    def test_two_messages_in_a_row_become_one(self):
        """Many chat templates only accept turns that alternate."""
        net = self.net()
        generator._call_llm("S", "there?", model_override="local/gemma", turns=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey"}, {"role": "user", "content": "so"}])
        self.assertEqual([(m["role"], m["content"]) for m in net.sent[0][1]["messages"]],
                         [("system", "S"), ("user", "hi"), ("assistant", "hey"), ("user", "so\n\nthere?")])

    def test_pictures_go_only_to_a_model_that_sees(self):
        net = self.net()
        picture = [{"type": "text", "text": "what is it"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA"}}]
        for model in ("local/gemma", "local/qwen-vl"):
            generator._call_llm("S", picture, model_override=model)
        self.assertEqual(net.sent[0][1]["messages"][-1]["content"], "what is it")
        self.assertEqual(net.sent[1][1]["messages"][-1]["content"], picture)
        self.use(vision_model="local/gemma")
        self.assertEqual(generator.describe_operator_photo(b"x"), "")
        self.assertEqual(len(net.sent), 2)

    def test_offline_nothing_is_asked(self):
        net = self.net()
        with execution_mode("offline"):
            self.assertEqual(generator._call_llm("S", "hi", model_override="local/gemma"), (None, "offline"))
            self.assertEqual(catalog.price("local/gemma"), {"input_per_m": 0.0, "output_per_m": 0.0})
        self.assertEqual(net.asked, [])

    def test_a_web_search_goes_through_openrouter_whatever_else_is_local(self):
        from agent import reading
        self.use(web_search=True, primary_text_model="local/gemma", fallback_text_model="local/gemma")
        with patch.object(generator, "_call_llm", return_value=(None, "failed")) as call:
            reading.search("rain")
        self.assertFalse(local_llm.is_local(call.call_args.kwargs["model_override"]))


class TestSettings(unittest.TestCase):
    def test_one_local_model_does_everything_that_is_not_set_otherwise(self):
        with patch.dict(os.environ, {"LOCAL_LLM_MODEL": "gemma", "LOCAL_LLM_URL": "127.0.0.1:1234", "POST_TEXT_MODEL": "anthropic/claude-sonnet-5.6"}):
            mine = AgentConfig()
        self.assertEqual((mine.operator_text_model, mine.orchestrator_model, mine.fallback_text_model, mine.vision_model), ("local/gemma",) * 4)
        self.assertEqual((mine.post_text_model, mine.local_llm_url), ("anthropic/claude-sonnet-5.6", HOME))

    def test_only_an_address_at_home_is_a_local_one(self):
        for given, kept in (("http://localhost:11434", "http://localhost:11434/v1"), ("http://192.168.1.20:8080/v1/", "http://192.168.1.20:8080/v1"),
                            ("127.0.0.1:1234", HOME), ("http://gaming-pc:1234", "http://gaming-pc:1234/v1"), ("http://[::1]:8080", "http://[::1]:8080/v1")):
            self.assertEqual(local_llm.address(given), kept)
        for wrong in ("https://api.example.com/v1", "http://8.8.8.8:1234", "ftp://127.0.0.1", "http://", "http://u:p@127.0.0.1:1", "http://127.0.0.1:99999", "", None):
            self.assertEqual(local_llm.address(wrong), "", wrong)

    def test_a_local_model_without_an_address_does_not_start(self):
        with patch.dict(os.environ, {"LOCAL_LLM_MODEL": "gemma", "LOCAL_LLM_URL": "https://api.example.com", "ENV": "", "TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "1"}):
            ok, why = AgentConfig().is_operational()
        self.assertFalse(ok)
        self.assertIn("LOCAL_LLM_URL", why)

    def test_a_key_is_needed_only_while_something_runs_there(self):
        self.assertTrue(local_llm.needs_openrouter({}))
        self.assertTrue(local_llm.needs_openrouter({"OPERATOR_TEXT_MODEL": "local/gemma"}))
        self.assertFalse(local_llm.needs_openrouter({"LOCAL_LLM_MODEL": "gemma"}))
        self.assertTrue(local_llm.needs_openrouter({"LOCAL_LLM_MODEL": "gemma", "VISION_MODEL": "anthropic/claude-haiku-5.5"}))


class TestFinding(WithLocal):
    def test_each_program_says_what_it_has(self):
        for pages, app, models in (
                (LM_STUDIO, "LM Studio", [("qwen-vl", True, 32768), ("gemma", False, None)]), (LLAMA, "llama.cpp", [("C:/models/some.gguf", True, 16384)]),
                (OLLAMA, "Ollama", [("gemma4:12b", True, 4096), ("qwen3:8b", True, None)]), ({"/v1/models": {"data": [{"id": "m"}]}}, "", [("m", None, None)])):
            with patch("urllib.request.urlopen", Net(pages)):
                found = local_llm.look(HOME)
            self.assertEqual((found["app"], [(m["id"], m["sees"], m["context"]) for m in found["models"]]), (app, models))

    def test_the_usual_places_are_tried_and_silence_is_no_error(self):
        net = self.net({})
        self.assertEqual(local_llm.find(), [])
        self.assertTrue(all(any(f":{port}/" in u for u in net.asked) for port in (1234, 8080, 11434)))


class TestStudio(WithLocal):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = pathlib.Path(folder.name)
        self.store = Store(root / "persona", root / ".env", root / "data")

    def row(self):
        return next(r for r in self.store.state()["ready"] if r["id"] == "openrouter")

    def test_a_character_that_lives_on_a_local_model_needs_no_openrouter_key(self):
        self.assertTrue(self.row()["needed"])
        self.assertEqual(self.store.save_settings({"LOCAL_LLM_URL": "localhost:1234", "LOCAL_LLM_MODEL": "gemma"}), {})
        self.assertFalse(self.row()["needed"])
        self.assertEqual(self.store.env()["LOCAL_LLM_URL"], "http://localhost:1234/v1")
        shown = {s["name"]: s for s in self.store.state()["settings"]}
        self.assertEqual((shown["VISION_MODEL"]["placeholder"], "placeholder" in shown["CHAT_EFFORT"]), ("local/gemma", False))

    def test_what_cannot_work_is_not_saved(self):
        self.assertIn("LOCAL_LLM_URL", self.store.save_settings({"LOCAL_LLM_URL": "https://api.example.com/v1"}))
        self.assertIn("LOCAL_LLM_URL", self.store.save_settings({"LOCAL_LLM_MODEL": "gemma", "LOCAL_LLM_URL": ""}))
        self.assertIn("LOCAL_LLM_URL", self.store.save_settings({"OPERATOR_TEXT_MODEL": "local/gemma"}))
        self.assertEqual(self.store.env(), {})

    def test_the_account_test_looks_at_the_local_model_too(self):
        self.net({**LM_STUDIO})
        self.assertNotIn("local", accounts.check(self.store))
        self.store.save_settings({"LOCAL_LLM_URL": "127.0.0.1:1234", "LOCAL_LLM_MODEL": "qwen-vl"})
        found = accounts.check(self.store)
        self.assertEqual((found["local"]["ok"], found["openrouter"]["ok"]), (True, None))
        self.store.save_settings({"LOCAL_LLM_MODEL": "gone"})
        self.assertFalse(accounts.check(self.store)["local"]["ok"])

    def test_the_account_test_knows_an_ollama_model_without_its_tag(self):
        self.net({**OLLAMA, "/api/tags": {"models": [{"name": "llama3:latest"}, {"name": "qwen3:8b"}]}, "/api/ps": {"models": []}})
        self.store.save_settings({"LOCAL_LLM_URL": "127.0.0.1:11434", "LOCAL_LLM_MODEL": "llama3"})
        self.assertTrue(accounts.check(self.store)["local"]["ok"])


if __name__ == "__main__":
    unittest.main()
