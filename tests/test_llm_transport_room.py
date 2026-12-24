"""Models that reason before answering get room to finish, wherever they are used."""
import json
import unittest
from unittest.mock import patch

from agent.generator import generator
from agent.llm_transport import OPERATOR_MODEL_MIN_TOKENS


class TestReasoningRoom(unittest.TestCase):
    def test_a_reasoning_model_writing_a_post_has_room_to_finish(self):
        sent = {}

        def fake_urlopen(request, timeout=None):
            sent.update(json.loads(request.data))
            raise OSError("stop here")
        with patch.object(generator, "openrouter_key", "k"), patch("agent.runtime.MODE") as mode, \
             patch("urllib.request.urlopen", side_effect=fake_urlopen):
            mode.get.return_value = "live"
            generator._query_openrouter("moonshotai/kimi-k3.1-pro", "SYS", "post", 300, 0.85)
        self.assertGreaterEqual(sent["max_tokens"], OPERATOR_MODEL_MIN_TOKENS)
        self.assertEqual(sent["reasoning"], {"effort": "low"})

    def test_the_thinking_level_is_the_setting_whoever_made_the_model(self):
        from agent.config import config
        sent = {}

        def fake_urlopen(request, timeout=None):
            sent.update(json.loads(request.data))
            raise OSError("stop here")
        with patch.object(generator, "openrouter_key", "k"), patch("agent.runtime.MODE") as mode, \
             patch.object(config, "text_effort", "high"), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            mode.get.return_value = "live"
            generator._query_openrouter("moonshotai/kimi-k3.1-pro", "SYS", "post", 300, 0.85)
        self.assertEqual(sent["reasoning"], {"effort": "high"})


if __name__ == "__main__":
    unittest.main()
