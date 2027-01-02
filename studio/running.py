"""Start and stop a character from Studio, with the same command as by hand (``agent_runner.py --daemon``).

The character runs in the background and holds a line to Studio: its standard input. When that closes it saves and ends by itself.
Stop closes it, and so does the end of Studio, however that comes: nobody lives, or spends money, without a window that shows it.
"""
import os
import pathlib
import subprocess
import sys
import threading

from agent.places import ENDS_WITH_STUDIO, MOVED, ROOT
from agent.storage import LockBusy, file_lock
from .store import Refused

STUDIOS_OWN = ("PERSONA_MODE", "PERSONA_HOME")  # Studio itself is offline and for everybody; a character is neither
WINDOWS = os.name == "nt"


def _persona(store) -> list:
    return ["--persona", store.name] if store.name else []


def command(store) -> list:
    return [sys.executable, "-u", str(ROOT / "agent_runner.py"), *_persona(store), "--daemon"]


def surroundings(store) -> dict:
    return {**{k: v for k, v in os.environ.items() if k not in STUDIOS_OWN}, ENDS_WITH_STUDIO: "1", "PYTHONUTF8": "1"}


def show_memory_key(store) -> None:
    """In a window of its own, so the key never passes through the browser."""
    if not WINDOWS:
        raise Refused("Studio can open that window on Windows only. Use the command.")
    shows = "import subprocess, sys; subprocess.call(sys.argv[1:]); input('\\nSave it in a password manager, then press Enter to close this window.')"
    proc = subprocess.Popen([sys.executable, "-c", shows, sys.executable, str(ROOT / "scripts" / "maintain.py"), *_persona(store), "show-memory-key"],
                            cwd=ROOT, env=surroundings(store), creationflags=subprocess.CREATE_NEW_CONSOLE)
    threading.Thread(target=proc.wait, daemon=True).start()


class Running:
    def __init__(self, command=command):
        self.command, self._mine = command, {}  # by data folder: the process and whether it was asked to stop

    @staticmethod
    def _log(store) -> pathlib.Path:
        """What the program prints: counts and kinds of errors, never what was said. Each start begins it anew."""
        return store.data / "last_run.log"

    def _printed(self, store) -> list:
        try:
            lines = self._log(store).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        return [line.removeprefix("[Daemon] ") for line in lines if line.startswith("[Daemon] ")]

    def _process(self, store):
        mine = self._mine.get(store.data)
        return mine["process"] if mine and mine["process"].poll() is None else None

    def state(self, store) -> dict:
        """{now: off, starting, on, stopping, elsewhere or moved; said: why it did not start, or ended by itself}"""
        mine = self._mine.get(store.data)
        if self._process(store):
            now = "stopping" if mine["stop"] else "on" if any(line.startswith("Started.") for line in self._printed(store)) else "starting"
            return {"now": now, "said": ""}
        if (store.data / MOVED).exists():
            return {"now": "moved", "said": ""}
        if (store.data / "runtime.lock").exists():
            try:
                with file_lock(store.data / "runtime", wait=False):
                    pass
            except LockBusy:
                return {"now": "elsewhere", "said": ""}
        code = mine["process"].returncode if mine else 0
        if not code:
            return {"now": "off", "said": ""}
        why = [line for line in self._printed(store) if not line.startswith("Started.")]
        return {"now": "off", "said": why[-1].removeprefix("Not started: ") if why
                else f"It ended by itself (code {code}). What it printed is in {self._log(store)}."}

    def start(self, store) -> None:
        now = self.state(store)["now"]
        if now == "moved":
            raise Refused(f"This character lives on another computer. Two copies would both answer you. If it came back for good, delete the file {store.data / MOVED}.")
        if now != "off":
            raise Refused("This character is running already.")
        saved = store.state()
        open_parts = [row["label"] for row in saved["ready"] if row["needed"] and not row["done"]]
        if open_parts:
            raise Refused("Still open: " + ", ".join(open_parts) + ".")
        self.launch(store, self.command(store), surroundings(store))

    def launch(self, store, command, env) -> None:
        old = self._mine.get(store.data)
        if old and old["process"].stdin and not old["process"].stdin.closed:
            try:
                old["process"].stdin.close()
            except OSError:
                pass
        with open(self._log(store), "wb") as log:
            # A console of its own (Windows) or a session of its own: Ctrl+C or closing Studio's window must not cut it off before it has saved.
            apart = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {"start_new_session": True}
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=log, stderr=log, **apart)
        self._mine[store.data] = {"process": process, "stop": False, "name": store.name or "The character"}

    def stop(self, store) -> None:
        """Ask it to save and end. It finishes what it has begun, so this does not wait."""
        if self._process(store):
            self._ask(self._mine[store.data])
        elif self.state(store)["now"] == "elsewhere":
            raise Refused("It was started in another window. Stop it there with Ctrl+C.")

    @staticmethod
    def _ask(mine) -> None:
        mine["stop"] = True
        if mine["process"].stdin and not mine["process"].stdin.closed:
            try:
                mine["process"].stdin.close()
            except OSError:
                pass

    def names(self) -> list:
        return [mine["name"] for mine in self._mine.values() if mine["process"].poll() is None]

    def stop_all(self) -> None:
        """Ask everybody at once, then wait until each has saved."""
        for mine in self._mine.values():
            self._ask(mine)
        for mine in self._mine.values():
            mine["process"].wait()
