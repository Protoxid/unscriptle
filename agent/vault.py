"""
agent/vault.py — Secure, Encrypted Private Storage Manager.

Protects sensitive character and user state (private nightly journal reflections,
raw direct message logs) across ephemeral cloud runners without committing
plaintext to the public Git repository.

Persistence Model:
  1. Plaintext files reside in data/.vault/ (strictly git-ignored).
  2. At tick startup, load_vault() decrypts data/vault.enc into data/.vault/.
  3. Private journals and raw DM transcripts are written to data/.vault/.
  4. At tick completion, save_vault() encrypts data/.vault/ into data/vault.enc.
  5. When the program stops, close() removes the plaintext, once vault.enc is seen to hold all of it.
  6. The public GitHub repository only commits data/vault.enc (encrypted ciphertext).

Security & Invariants:
  - Production REQUIRES dedicated secret (DATA_ENCRYPTION_KEY or VAULT_KEY).
  - Deterministic fallback is strictly prohibited in production.
  - If decryption of an existing vault.enc fails, execution halts and save_vault()
    refuses to overwrite to prevent catastrophic data loss. The same goes for a vault.enc that was never opened.
  - An atomic backup (vault.enc.bak) is created prior to updating ciphertext.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import shutil
import sys
from typing import Any, Dict, List, Optional

from .config import DATA_DIR, config

VAULT_DIR = DATA_DIR / ".vault"
VAULT_ENC_FILE = DATA_DIR / "vault.enc"

# Runtime state that used to be committed as plaintext. It now travels inside the encrypted bundle
# under STATE_PREFIX and is restored to data/ on the first load of a process. Authored identity
# (memory/identity_memory.json) stays in the repository and is never overwritten from the bundle.
STATE_PREFIX = "__state__/"
STATE_DIRS = ("memory", "historical")
STATE_FILES = ("logs/tick_history.jsonl", "budget_ledger.json")
STATE_EXCLUDE = {"memory/identity_memory.json"}
# Files the agent no longer uses. Older bundles may still hold them: they are dropped on restore and never saved.
RETIRED_STATE = {"memory/opinions_memory.json"}
# Derived from the other files and rebuilt on use (agent/memory_index.py); not text, and never part of the bundle.
MEMORY_INDEX = "memory_index.db"
# Her feelings, with causes that can come from the private chat: the one state file that close() removes too.
PRIVATE_STATE = "memory/agent_state.json"
TICK_HISTORY_KEEP = 3000
COMPRESSED_MAGIC = b"zlib1:"
ZLIB_LEVEL = 3

_OVERRIDE_KEY: Optional[str] = None


def set_encryption_key_override(key: Optional[str]) -> None:
    """Used in unit tests to explicitly configure or clear test encryption keys."""
    global _OVERRIDE_KEY
    _OVERRIDE_KEY = key


def _is_test_environment() -> bool:
    """Detects whether code is running under an automated unit test suite."""
    if os.environ.get("ENV") == "production":
        return False
    return (
        os.environ.get("ENV") == "test"
        or os.environ.get("PERSONA_TEST_MODE") == "1"
        or "unittest" in sys.modules
        or "pytest" in sys.modules
    )


def _get_encryption_key(key_override: Optional[str] = None) -> bytes:
    """
    Retrieves or derives a 32-byte urlsafe-base64 key suitable for Fernet.
    Priority:
      1. Explicit key parameter or programmatic override
      2. DATA_ENCRYPTION_KEY or VAULT_KEY environment variable
    In production (ENV == 'production' or GITHUB_ACTIONS == 'true'):
      Raises RuntimeError if dedicated secret is missing. Deterministic fallback is prohibited.
    In local development:
      Derives from BSKY_APP_PASSWORD if present.
    In automated test environments without credentials:
      Uses isolated test key.
    Otherwise:
      Raises RuntimeError when no credentials are configured.
    """
    explicit = key_override or _OVERRIDE_KEY or os.environ.get("DATA_ENCRYPTION_KEY") or os.environ.get("VAULT_KEY")
    if explicit and explicit.strip():
        raw = hashlib.sha256(explicit.strip().encode("utf-8")).digest()
        return base64.urlsafe_b64encode(raw)

    is_production = os.environ.get("ENV") == "production" or os.environ.get("GITHUB_ACTIONS") == "true"
    if is_production:
        raise RuntimeError(
            "Dedicated encryption key missing! Set DATA_ENCRYPTION_KEY or VAULT_KEY environment variable. "
            "Deterministic fallback is strictly prohibited in production."
        )

    # Local development credential derivation
    if config.bsky_app_password:
        seed = f"{config.bsky_app_password}:{config.bsky_handle}:persona_base_test_key"
        raw = hashlib.sha256(seed.encode("utf-8")).digest()
        return base64.urlsafe_b64encode(raw)

    # Automated test environments only
    if _is_test_environment():
        test_seed = os.environ.get("TEST_VAULT_KEY", "persona_base_test_key")
        raw = hashlib.sha256(test_seed.encode("utf-8")).digest()
        return base64.urlsafe_b64encode(raw)

    raise RuntimeError(
        "Dedicated encryption key missing! Set DATA_ENCRYPTION_KEY or VAULT_KEY environment variable. "
        "Deterministic fallback is strictly prohibited."
    )


class PrivateVault:
    def __init__(self, vault_dir: pathlib.Path = VAULT_DIR, enc_file: pathlib.Path = VAULT_ENC_FILE,
                 data_dir: Optional[pathlib.Path] = None):
        self.vault_dir = vault_dir
        self.enc_file = enc_file
        self.data_dir = data_dir or enc_file.parent
        self.digest_file = self.data_dir / ".vault.digest"
        self._state_restored = False
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self._load_failed: bool = False
        self._load_error: Optional[str] = None
        self._opened = False  # vault_dir holds what vault.enc holds, or something newer

    def _decrypt(self, key_override: Optional[str] = None) -> Dict[str, str]:
        """Everything in vault.enc."""
        from cryptography.fernet import Fernet
        # No credential-derived fallback: the vault is encrypted only with the dedicated key.
        data = Fernet(_get_encryption_key(key_override=key_override)).decrypt(self.enc_file.read_bytes())
        if data.startswith(COMPRESSED_MAGIC):
            import zlib
            data = zlib.decompress(data[len(COMPRESSED_MAGIC):])
        return json.loads(data.decode("utf-8"))

    def _private_files(self) -> Dict[str, str]:
        """What lies in vault_dir and belongs in vault.enc."""
        return {item.name: item.read_text(encoding="utf-8") for item in self.vault_dir.iterdir()
                if item.is_file() and item.suffix not in {".lock", ".tmp"} and not item.name.startswith(MEMORY_INDEX)}

    def close(self) -> bool:
        """
        Removes the plaintext from data/.vault/, and her feelings, when the program stops; the next load_vault() brings it back.
        Saves nothing itself. If vault.enc does not open or lacks anything that lies there, all of it stays.
        Call it only while holding the runtime lock.
        """
        try:
            if not self.enc_file.exists() or not self.vault_dir.exists():
                return False
            feelings = self.data_dir / PRIVATE_STATE
            lying = self._private_files()
            if feelings.is_file():
                lying[STATE_PREFIX + PRIVATE_STATE] = feelings.read_text(encoding="utf-8")
            saved = self._decrypt()
            if any(saved.get(name) != text for name, text in lying.items()):
                print("[PrivateVault] The readable copy in data/.vault stays: not all of it is in vault.enc.")
                return False
            self._opened = self._state_restored = False  # should this process open it again, it is a first load
            for item in (*self.vault_dir.iterdir(), *feelings.parent.glob(feelings.name + "*")):
                if item.is_file() and item.suffix != ".lock":  # a lock holds no text
                    item.unlink()
            return True
        except Exception as error:  # stopping must not fail because of it
            print(f"[PrivateVault] The readable copy in data/.vault could not be removed: {type(error).__name__}.")
            return False

    def load_vault(self, key_override: Optional[str] = None) -> bool:
        """
        Decrypts data/vault.enc into data/.vault/ if it exists.
        If decryption fails, flags _load_failed = True to prevent destructive overwrites.
        """
        if not self.enc_file.exists():
            self._load_failed = False
            self._load_error = None
            return False

        try:
            bundle = self._decrypt(key_override)
            state = {
                k[len(STATE_PREFIX):]: v for k, v in bundle.items()
                if k.startswith(STATE_PREFIX) and k[len(STATE_PREFIX):] not in RETIRED_STATE
            }
            bundle = {k: v for k, v in bundle.items() if not k.startswith(STATE_PREFIX)}

            self.vault_dir.mkdir(parents=True, exist_ok=True)
            for relative, content in state.items():
                if self._state_target(relative) is None or not isinstance(content, str):
                    raise ValueError("Unsafe vault state member")
            if not self._state_restored:
                # Only the first load restores runtime state; a later reload in the same process must not
                # roll back files (e.g. tick history) written since the last save.
                for relative, content in state.items():
                    target = self._state_target(relative)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                self._state_restored = True
            for filename, content in bundle.items():
                if pathlib.Path(filename).name != filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
                    raise ValueError("Unsafe vault member name")
                if not isinstance(content, str):
                    raise ValueError("Invalid vault member content")
                target_path = self.vault_dir / filename
                target_path.write_text(content, encoding="utf-8")
            self._load_failed = False
            self._load_error = None
            self._opened = True
            return True
        except Exception as e:
            self._load_failed = True
            self._load_error = str(e)
            print(f"[PrivateVault] CRITICAL: Decryption failed for {self.enc_file}: {e}")
            return False

    def save_vault(self, key_override: Optional[str] = None) -> bool:
        """
        Packages all files in data/.vault/ and encrypts them into data/vault.enc.
        Strictly refuses to overwrite if previous load/decryption failed (_load_failed == True).
        Creates atomic backup (vault.enc.bak) before modifying existing ciphertext.
        """
        if self._load_failed:
            raise RuntimeError(
                f"Refusing to save vault: decryption failed on load ({self._load_error}). "
                "Saving would permanently overwrite and destroy existing encrypted vault data."
            )

        if not self.vault_dir.exists():
            return False
        if self.enc_file.exists() and not self._opened:
            raise RuntimeError("Refusing to save vault: vault.enc was not opened first, and what is in it would be lost.")

        try:
            from cryptography.fernet import Fernet
            bundle = {**self._private_files(), **self._collect_state()}

            if not bundle and not self.enc_file.exists():
                return False

            import zlib
            raw_json = json.dumps(bundle, ensure_ascii=False, sort_keys=True).encode("utf-8")
            digest = hashlib.sha256(raw_json).hexdigest()
            if self.enc_file.exists() and self.digest_file.exists() and self.digest_file.read_text().strip() == digest:
                return True  # Unchanged content: keep the existing ciphertext so nothing new is published.
            key = _get_encryption_key(key_override=key_override)
            fernet = Fernet(key)
            encrypted_bytes = fernet.encrypt(COMPRESSED_MAGIC + zlib.compress(raw_json, ZLIB_LEVEL))

            self.enc_file.parent.mkdir(parents=True, exist_ok=True)

            # 1. Create safety backup of existing ciphertext
            if self.enc_file.exists() and self.enc_file.stat().st_size > 0:
                bak_file = self.enc_file.with_name(f"{self.enc_file.name}.bak")
                shutil.copy2(self.enc_file, bak_file)

            # 2. Atomic write using temporary file + replace
            tmp_file = self.enc_file.with_suffix(".tmp")
            with open(tmp_file, "wb") as out:
                out.write(encrypted_bytes)
                out.flush()
                os.fsync(out.fileno())  # close() deletes the readable copy because this file holds all of it
            os.replace(tmp_file, self.enc_file)
            self.digest_file.write_text(digest)
            self._opened = True
            return True
        except Exception as e:
            print(f"[PrivateVault] Warning: Failed to save/encrypt vault: {e}")
            raise

    def snapshot_daily(self, day_str: str, keep_days: int = 7) -> Optional[pathlib.Path]:
        """Keep one encrypted daily copy of ``vault.enc`` under ``data/snapshots/`` for multi-day rollback."""
        if self._load_failed or not self.enc_file.exists() or not day_str:
            return None
        snap_dir = self.data_dir / "snapshots"
        target = snap_dir / f"vault-{day_str}.enc"
        if not target.exists():
            snap_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = target.with_suffix(".tmp")
            with open(self.enc_file, "rb") as src, open(tmp_file, "wb") as out:
                shutil.copyfileobj(src, out)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp_file, target)
        if keep_days > 0:
            snaps = sorted(snap_dir.glob("vault-*.enc"))
            for old in snaps[:-keep_days]:
                try:
                    old.unlink()
                except OSError:
                    pass
        return target

    def _state_target(self, relative: str) -> Optional[pathlib.Path]:
        """Map a bundled state path to data/, accepting only the known state locations."""
        parts = pathlib.PurePosixPath(relative).parts
        if not parts or any(p in {"", ".", ".."} for p in parts) or "\\" in relative or relative in STATE_EXCLUDE:
            return None
        if not (relative in STATE_FILES or (len(parts) == 2 and parts[0] in STATE_DIRS)):
            return None
        return self.data_dir.joinpath(*parts)

    def _collect_state(self) -> Dict[str, str]:
        state: Dict[str, str] = {}
        candidates = [self.data_dir / f for f in STATE_FILES]
        for directory in STATE_DIRS:
            folder = self.data_dir / directory
            if folder.is_dir():
                candidates += sorted(p for p in folder.iterdir() if p.is_file())
        for path in candidates:
            if not path.is_file() or path.suffix in {".lock", ".tmp", ".bak"}:
                continue
            relative = path.relative_to(self.data_dir).as_posix()
            if relative in RETIRED_STATE or self._state_target(relative) is None:
                continue
            text = path.read_text(encoding="utf-8")
            if relative == "logs/tick_history.jsonl":
                lines = text.splitlines(keepends=True)
                text = "".join(lines[-TICK_HISTORY_KEEP:])
            state[STATE_PREFIX + relative] = text
        return state

    def append_journal(self, entry: Dict[str, Any]) -> None:
        """Appends a private journal entry inside the secure vault."""
        if self._load_failed:
            raise RuntimeError(
                f"Cannot append to journal: vault decryption failed on load ({self._load_error})."
            )
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        journal_path = self.vault_dir / "private_journal.jsonl"
        with open(journal_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.save_vault()

    def read_journal_entries(self, limit: int = 10, notes: int = 0) -> List[Dict[str, Any]]:
        """The last ``limit`` reflections from the secure vault, then the last ``notes`` short notes of a moment."""
        journal_path = self.vault_dir / "private_journal.jsonl"
        if not journal_path.exists():
            return []
        entries: List[Dict[str, Any]] = []
        unreadable = 0
        try:
            lines = journal_path.read_text(encoding="utf-8").splitlines()
        except (OSError, ValueError) as exc:
            print(f"[PrivateVault] Diary unreadable: {type(exc).__name__}")
            lines = []
        for line in lines:  # one damaged line costs only itself, never the entries after it
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    unreadable += 1
        if unreadable:
            print(f"[PrivateVault] Skipped {unreadable} unreadable diary line(s).")
        def is_note(entry):
            return isinstance(entry, dict) and entry.get("source") == "mind"
        reflections = [e for e in entries if not is_note(e)][-limit:]
        return reflections + ([e for e in entries if is_note(e)][-notes:] if notes else [])

    def append_private_dm(self, convo_id: str, handle: str, incoming: str, outgoing: str) -> None:
        """Records raw private DM transcript in the secure vault."""
        if self._load_failed:
            raise RuntimeError(
                f"Cannot append DM: vault decryption failed on load ({self._load_error})."
            )
        import datetime as dt
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        dms_path = self.vault_dir / "private_dms.jsonl"
        entry = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            "convo_id": convo_id,
            "handle": handle,
            "incoming": incoming,
            "outgoing": outgoing,
        }
        with open(dms_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.save_vault()


vault = PrivateVault()
