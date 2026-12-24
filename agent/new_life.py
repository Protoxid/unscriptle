"""The first start of a new persona: an empty encrypted memory, made once and only on request.

The always-on process never starts without a memory, so that a lost one is noticed and restored instead of replaced.
"""
import datetime as dt
import json


def _holds_something(path) -> bool:
    """False for the empty starter files every command leaves behind; a file that cannot be read counts as something."""
    if path.name == "identity_memory.json":  # written by older versions: a copy of persona.json, nothing lived
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return any(data.values()) if isinstance(data, dict) else bool(data)


def begin(vault) -> str:
    """Create the empty memory; "" when done, else the name of what is there already. Nothing existing is changed."""
    data = vault.data_dir
    found = [data / name for name in ("vault.enc", "vault.enc.bak", ".state_base")]
    for folder in (vault.vault_dir, data / "memory"):
        found += sorted(p for p in folder.glob("*") if p.is_file() and p.suffix != ".lock" and _holds_something(p)) if folder.is_dir() else []
    for path in found:
        if path.exists():
            return path.name
    (vault.vault_dir / "begun.json").write_text(json.dumps({"begun": dt.datetime.now(dt.timezone.utc).isoformat()}), encoding="utf-8")
    vault.save_vault()
    (data / ".state_base").write_text("")  # no backup exists yet
    return ""
