"""Run the tests in a disposable copy with no credentials and no network.

  python scripts/run_tests.py                  everything, in parallel parts
  python scripts/run_tests.py test_studio ...  only these test files
  python scripts/run_tests.py --jobs 1         everything in one process
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("agent", "studio", "tests", "scripts", "persona.example", ".github", "deploy", "docs")
FILES = ("AGENTS.md", "README.md", "CHANGELOG.md", "LICENSE.md", "agent_runner.py", "studio.py", "requirements.txt", ".gitignore", ".gitattributes", "start-studio.bat")
SECRETS = ("BSKY_APP_PASSWORD", "OPENROUTER_API_KEY", "KIE_API_KEY", "TELEGRAM_BOT_TOKEN", "PRIVATE_PROMPTS", "FANVUE_CLIENT_ID", "FANVUE_CLIENT_SECRET", "FANVUE_REFRESH_TOKEN")
RUN = '''import socket, sys, unittest
def denied(*args, **kwargs): raise RuntimeError("Tests may not access the network")
socket.socket.connect = denied
suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
sys.exit(not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful())
'''


def start(modules, folder: Path):
    """One part of the suite in its own copy, so parts never share files."""
    for name in FOLDERS:
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, folder / name, ignore=shutil.ignore_patterns("__pycache__", "*.lock"))
    for name in FILES:
        if (ROOT / name).is_file():
            shutil.copy2(ROOT / name, folder / name)
    env = dict(os.environ, ENV="test", PERSONA_TEST_MODE="1", PERSONA_GIT_CHECKPOINT="0", PERSONA_DIR=str(folder / "tests" / "persona"),
               PERSONA_DATA_DIR=str(folder / "data"), DATA_ENCRYPTION_KEY="isolated-test-key", PERSONA_SEAL_KEY_FILE=str(folder / "seal.key"), PYTHONUTF8="1")
    env.update(dict.fromkeys(SECRETS, ""))
    env["UNSCRIPTLE_FOLDER"] = str(folder / "people")
    env.pop("PERSONA_MODE", None)
    env.pop("PERSONA_HOME", None)
    (folder / "data" / "memory").mkdir(parents=True)
    log = open(folder / "result.txt", "w+", encoding="utf-8")  # noqa: SIM115  # closed by caller after process exits
    return subprocess.Popen([sys.executable, "-c", RUN, *(f"tests.{m}" for m in modules)], cwd=folder, env=env, stdout=log, stderr=log), log


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tests", nargs="*")
    parser.add_argument("--jobs", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2)))
    args = parser.parse_args()
    files = sorted((ROOT / "tests").glob("test_*.py"), key=lambda p: -p.stat().st_size)
    modules = [m.removesuffix(".py").removeprefix("tests.") for m in args.tests] or [p.stem for p in files]
    parts = [p for p in (modules[i::max(1, args.jobs)] for i in range(max(1, args.jobs))) if p]
    failed = False
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # a Windows console may not know every letter in a test
    with tempfile.TemporaryDirectory(prefix="persona-tests-") as temporary:
        running = []
        for number, part in enumerate(parts):
            (folder := Path(temporary) / str(number)).mkdir()
            running.append(start(part, folder))
        for process, log in running:
            code = process.wait()
            log.seek(0)
            text = log.read()
            log.close()
            summary = [line for line in text.splitlines() if line.startswith(("Ran ", "OK", "FAILED"))]
            print(text if code else " ".join(summary))
            failed = failed or bool(code)
    print("FAILED" if failed else f"All {len(modules)} test files passed.")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
