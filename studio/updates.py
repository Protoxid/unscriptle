"""Whether GitHub has a newer version than this copy.

Studio asks when its page opens, unless that is switched off there. The question is the same for everybody: it asks for the
changelog and does not say which version this is. Nothing is installed: the page only shows the steps.
"""
import base64
import pathlib
import re
import subprocess

from agent import version

from .accounts import ask

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = "Protoxid/unscriptle"
CHANGELOG = f"https://api.github.com/repos/{REPO}/contents/CHANGELOG.md?ref=main"


def _git(root, *command) -> str:
    try:
        done = subprocess.run(["git", "-C", str(root), *command], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
    except (OSError, subprocess.SubprocessError):  # no Git here
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _how(root) -> str:
    """How this copy came here, which decides how it is updated: git, zip or other."""
    if not (root / ".git").exists():
        return "zip"
    origin = re.search(r"github\.com[:/](.+?)(?:\.git)?/?$", _git(root, "remote", "get-url", "origin"))
    ours = origin and origin.group(1).lower() == REPO.lower()
    return "git" if ours and _git(root, "rev-parse", "--abbrev-ref", "@{upstream}") == "origin/main" else "other"  # what `git pull` would bring here


def look(root=ROOT) -> dict:
    """``status``: new, latest or unknown. ``releases``: every newer version with its date and changes, newest first."""
    mine = version.current(root / "CHANGELOG.md")
    found = {"status": "unknown", "how": _how(root), "version": mine, "releases": []}
    if not mine:
        return found
    try:
        online = version.releases(base64.b64decode(ask(CHANGELOG)["content"]).decode("utf-8"))
        if online:
            newer = [one for one in online if version.number(one["version"]) > version.number(mine)]
            found.update(status="new" if newer else "latest", releases=newer)
    except Exception:  # offline, or a strange answer: Studio works without it
        pass
    return found
