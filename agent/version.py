"""Which version this is. CHANGELOG.md is the only place where that is written: its newest heading is the version."""
import pathlib
import re

CHANGELOG = pathlib.Path(__file__).resolve().parents[1] / "CHANGELOG.md"
_HEADING = re.compile(r"(\d+\.\d+\.\d+) - (\d{4}-\d\d-\d\d)")


def number(version: str) -> tuple:
    """To compare by: 0.10.0 is newer than 0.9.0."""
    return tuple(int(part) for part in version.split("."))


def releases(text: str) -> list:
    """Every version in a changelog, newest first. What stands under "Unreleased" is no version yet."""
    found = []
    for section in re.split(r"^## ", text.replace("\r\n", "\n"), flags=re.M)[1:]:
        heading, _, rest = section.partition("\n")
        match = _HEADING.fullmatch(heading.strip())
        if match:
            found.append({"version": match[1], "date": match[2], "changes": [line[2:].strip() for line in rest.split("\n") if line.startswith("- ")]})
    return found


def current(changelog=CHANGELOG) -> str:
    """Empty if the file is gone: the program works without it."""
    try:
        return releases(changelog.read_text(encoding="utf-8"))[0]["version"]
    except (OSError, UnicodeDecodeError, IndexError):
        return ""
