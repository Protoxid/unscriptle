"""Atomic JSON storage with process and thread serialization; no silent resets."""
from __future__ import annotations

import contextlib
import copy
import json
import os
import tempfile
import threading
from pathlib import Path

_locks: dict[str, threading.RLock] = {}
_guard = threading.Lock()
_local = threading.local()


class LockBusy(Exception):
    """Someone else holds the lock and the caller did not want to wait."""


def _require_path(path) -> Path:
    """Reject accidental Mock objects so tests can never create a MagicMock/ directory on disk."""
    if isinstance(path, (str, Path)):
        return Path(path)
    if isinstance(path, os.PathLike) and "Mock" not in type(path).__name__:
        return Path(path)
    raise TypeError(f"Expected a filesystem path, got {type(path).__name__}")


@contextlib.contextmanager
def file_lock(path: Path, *, wait: bool = True):
    path = _require_path(path)
    key = str(path.resolve())
    with _guard:
        lock = _locks.setdefault(key, threading.RLock())
    if not lock.acquire(blocking=wait):
        raise LockBusy(Path(path).name)
    try:
        held = getattr(_local, "held", set())
        if key in held:
            yield
            return
        lock_path = Path(key + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as handle:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                import time
                if wait:
                    def how():
                        while True:
                            try:
                                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                                return
                            except OSError as err:
                                if err.errno not in (11, 13, 36):  # EAGAIN, EACCES, EDEADLK
                                    raise
                                time.sleep(0.05)
                else:
                    how = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                how = lambda: fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                how()
            except OSError:
                if wait:
                    raise
                raise LockBusy(Path(path).name) from None
            _local.held = held | {key}
            try:
                yield
            finally:
                _local.held = held
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        lock.release()


def read_json(path: Path, default):
    path = _require_path(path)
    if not path.exists():
        return copy.deepcopy(default)
    # A corrupt file is an operational error, never a new empty personality/budget.
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically with fsync, temp cleanup, and Windows AV/indexer replace retry."""
    import time
    path = _require_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 4:
                    raise
                time.sleep(.01 * (attempt + 1))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, value):
    path = _require_path(path)
    with file_lock(path):
        payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        atomic_write_bytes(path, payload)


def serialized(path_attribute):
    """Serialize an entire read/modify/write method, including nested methods."""
    import functools
    def decorate(fn):
        @functools.wraps(fn)
        def run(self, *args, **kwargs):
            with file_lock(getattr(self, path_attribute)):
                return fn(self, *args, **kwargs)
        return run
    return decorate
