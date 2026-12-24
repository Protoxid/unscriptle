"""The repository as it is handed over: everything imports, nothing private is in it, the settings match the code."""
import importlib
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestRepositoryIntegrity(unittest.TestCase):
    def test_all_agent_modules_import_cleanly(self):
        for path in sorted((ROOT / "agent").glob("*.py")):
            if path.stem != "__main__":
                with self.subTest(module=path.stem):
                    importlib.import_module(f"agent.{path.stem}")

    def test_text_goes_through_openrouter(self):
        from agent.config import config
        from agent.generator import OPENROUTER_URL
        self.assertEqual(config.primary_text_model, "anthropic/claude-haiku-5.5")
        self.assertIn("openrouter.ai", OPENROUTER_URL)

    def test_what_she_calls_the_operator_is_her_choice(self):
        from agent.memory_store import memory_store
        self.assertIn("What you call him is up to you", memory_store.format_identity_prompt())

    def test_telegram_outbox_logging(self):
        from agent.notifier import TELEGRAM_OUTBOX_FILE, notifier
        self.assertTrue(notifier.ask_operator("integrity check message", context="Integrity test", dry_run=True))
        last = json.loads(TELEGRAM_OUTBOX_FILE.read_text(encoding="utf-8").strip().splitlines()[-1])
        self.assertNotIn("integrity check message", json.dumps(last))  # what is said in private is not logged
        self.assertEqual(last["status"], "simulated_dry_run")

    def test_the_shipped_example_cannot_be_mistaken_for_a_persona(self):
        example = json.loads((ROOT / "persona.example" / "persona.json").read_text(encoding="utf-8"))
        self.assertEqual(example["handle"], "")
        self.assertIn("Example", example["full_name"])


if __name__ == "__main__":
    unittest.main()
