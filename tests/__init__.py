"""The isolation of ``scripts/run_tests.py`` for every other way of starting these tests (pytest, python -m unittest).

Without it a direct run read the real .env, and tests that hold back a private text sent real alerts to Telegram.
"""
import atexit
import os
import pathlib
import shutil
import socket
import tempfile


def _denied(*args, **kwargs):
    raise RuntimeError("Tests may not access the network")


socket.socket.connect = _denied
socket.socket.connect_ex = _denied

if os.environ.get("PERSONA_TEST_MODE") != "1":  # scripts/run_tests.py has already done all of this
    _data = pathlib.Path(tempfile.mkdtemp(prefix="persona-tests-data-"))
    atexit.register(shutil.rmtree, _data, True)
    (_data / "memory").mkdir()
    os.environ.update(ENV="test", PERSONA_TEST_MODE="1", PERSONA_GIT_CHECKPOINT="0", PERSONA_DIR=str(pathlib.Path(__file__).resolve().parent / "persona"),
                      PERSONA_DATA_DIR=str(_data), DATA_ENCRYPTION_KEY="isolated-test-key")
    os.environ["UNSCRIPTLE_FOLDER"] = str(_data / "people")
    os.environ.pop("PERSONA_MODE", None)
    os.environ.pop("PERSONA_HOME", None)
for _key in ("BSKY_APP_PASSWORD", "OPENROUTER_API_KEY", "KIE_API_KEY", "TELEGRAM_BOT_TOKEN", "PRIVATE_PROMPTS"):
    os.environ[_key] = ""
