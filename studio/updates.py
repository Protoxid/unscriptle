"""Whether GitHub has a newer version than this copy.

Studio asks when its page opens, unless that is switched off there. The question is the same for everybody: it asks for the
latest changes and does not say which version this is. Nothing is installed: the page only shows the steps.
"""
import pathlib
import re
import subprocess

from .accounts import ask

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = "Protoxid/unscriptle"
COMMITS = f"https://api.github.com/repos/{REPO}/commits?sha=main&per_page=50"
SHOWN, LONGEST = 8, 120
_SHA = re.compile(r"[0-9a-f]{40}")


def _git(root, *command) -> str:
    done = subprocess.run(["git", "-C", str(root), *command], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
    return done.stdout.strip() if done.returncode == 0 else ""


def _here(root):
    """(how this copy came here, the versions it holds)."""
    if (root / ".git").exists():
        origin = re.search(r"github\.com[:/](.+?)(?:\.git)?/?$", _git(root, "remote", "get-url", "origin"))
        ours = origin and origin.group(1).lower() == REPO.lower()
        if ours and _git(root, "rev-parse", "--abbrev-ref", "@{upstream}") == "origin/main":  # what `git pull` would bring here
            return "git", set(_git(root, "rev-list", "-n", "500", "HEAD").split())
        return "other", set()
    stamp = root / "studio" / "version.txt"  # GitHub fills it in when it makes a ZIP, see .gitattributes
    held = set(_SHA.findall(stamp.read_text(encoding="utf-8"))) if stamp.is_file() else set()
    return ("zip" if held else "other"), held


def look(root=ROOT) -> dict:
    """``status``: new, latest or unknown. ``changes``: the first line of each newer change, ``more`` that are not listed."""
    how, held = "other", set()
    try:
        how, held = _here(root)
        if held:
            changes = []
            online = ask(COMMITS)
            for row in online:
                if row["sha"] in held:
                    break
                changes.append(row["commit"]["message"].strip().split("\n")[0][:LONGEST])
            if online:
                return {"status": "new" if changes else "latest", "how": how, "changes": changes[:SHOWN], "more": len(changes[SHOWN:])}
    except Exception:  # offline, no Git, a strange answer: Studio works without it
        pass
    return {"status": "unknown", "how": how, "changes": [], "more": 0}
