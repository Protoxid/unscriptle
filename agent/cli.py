"""Establish isolation before importing modules with persistent singletons."""
from contextlib import closing
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile

from . import places, version


def main():
    if sys.argv[1:] == ["--version"]:
        print("Unscriptle", version.current())
        return 0
    args = places.choose()
    if "-h" in args or "--help" in args:
        from .runner import main as run
        return run()
    if "--preflight" in args and "--dry-run" not in args:
        from .runner_cli import run_preflight
        return run_preflight()
    offline = "--dry-run" in args or "--status" in args or "--replay" in args
    preview = "--preview" in args
    if offline and preview:
        raise SystemExit("Choose either offline replay or paid preview")
    if "--daemon" in args:
        if len(args) > 1:
            raise SystemExit("--daemon runs live and alone; it takes no other option")
        from .daemon import main as stay
        return stay()
    if offline or preview:
        with tempfile.TemporaryDirectory(prefix="persona-isolated-") as directory:
            source = Path(os.environ.get("PERSONA_DATA_DIR", str(places.home() / "data")))
            destination = Path(directory) / "data"
            if source.exists():
                shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".vault", "vault.enc", "snapshots", "*.bak", "*.lock"))
            os.environ["PERSONA_DATA_DIR"] = str(destination)
            os.environ["PERSONA_MODE"] = "offline" if offline else "preview"
            os.environ["PERSONA_GIT_CHECKPOINT"] = "0"
            os.environ["DATA_ENCRYPTION_KEY"] = "isolated-disposable-preview-key"
            if offline:
                os.environ["ENV"] = "test"
                for key in ("OPENROUTER_API_KEY", "KIE_API_KEY", "TELEGRAM_BOT_TOKEN", "BSKY_APP_PASSWORD"):
                    os.environ[key] = ""
                def denied(*args, **kwargs):
                    raise RuntimeError("Offline replay attempted a network connection")
                socket.socket.connect = denied
            from .runner import main as run
            return run()
    from .storage import file_lock
    root = Path(os.environ.get("PERSONA_DATA_DIR", str(places.home() / "data")))
    with file_lock(root / "runtime"):
        from .vault import vault
        with closing(vault):  # no readable copy of the memory stays behind
            if vault.enc_file.exists() and not vault.load_vault():
                return 1
            from .runner import main as run
            try:
                return run()
            finally:
                from .delivery import checkpoint
                checkpoint()
