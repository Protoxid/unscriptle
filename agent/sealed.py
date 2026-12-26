"""Keys on the disk, encrypted so that only the account that wrote them can open them.

On Windows the system does it (DPAPI, tied to the Windows account). Elsewhere a key file in the account's own folder does,
outside the program's folder, so a copy, a backup or a commit of that folder opens no key. A persona's facts, texts and
pictures are kept readable; an older version sealed those too, so sealed ones still open (``maintain.py unlock-files``).
"""
import base64
import functools
import os
import pathlib
import subprocess

WINDOWS = os.name == "nt"
MARK = b"UNSCRIPTLE-SEALED-1\n"
VALUE_MARK = "sealed:"


class SealError(ValueError):
    """This cannot be opened here; the text says why and may be shown."""


_ELSEWHERE = "was encrypted on another computer or account, or is damaged"


def _dpapi(name: str, data: bytes) -> bytes:
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("at", ctypes.POINTER(ctypes.c_char))]

    given, result = Blob(len(data), ctypes.cast(ctypes.create_string_buffer(data, len(data)), ctypes.POINTER(ctypes.c_char))), Blob()
    no_questions = 1  # never open a window: the program runs alone
    if not getattr(ctypes.windll.crypt32, name)(ctypes.byref(given), None, None, None, None, no_questions, ctypes.byref(result)):
        raise SealError(_ELSEWHERE)
    try:
        return ctypes.string_at(result.at, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(result.at, ctypes.c_void_p))


def _key_file() -> pathlib.Path:
    return pathlib.Path(os.environ.get("PERSONA_SEAL_KEY_FILE", "").strip() or pathlib.Path.home() / ".config" / "unscriptle" / "seal.key")


def _own_key(make: bool):
    from cryptography.fernet import Fernet
    path = _key_file()
    if make and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
                out.write(Fernet.generate_key())
        except FileExistsError:
            pass  # another process was first
    try:
        return Fernet(path.read_bytes())
    except (OSError, ValueError):
        raise SealError(_ELSEWHERE) from None


def is_sealed(data: bytes) -> bool:
    return data.startswith(MARK)


def seal(data: bytes) -> bytes:
    return MARK + (_dpapi("CryptProtectData", data) if WINDOWS else _own_key(make=True).encrypt(data))


def unseal(data: bytes) -> bytes:
    """What was sealed, or ``data`` itself when it never was."""
    if not is_sealed(data):
        return data
    data = data[len(MARK):]
    if WINDOWS:
        return _dpapi("CryptUnprotectData", data)
    from cryptography.fernet import InvalidToken
    try:
        return _own_key(make=False).decrypt(data)
    except InvalidToken:
        raise SealError(_ELSEWHERE) from None


def read(path: pathlib.Path) -> bytes:
    try:
        return unseal(path.read_bytes())
    except SealError as error:
        raise SealError(f"{path.name} {error}") from None


def seal_value(value: str) -> str:
    """One line for ``.env``."""
    return VALUE_MARK + base64.urlsafe_b64encode(seal(value.encode("utf-8"))).decode()


def unseal_value(value: str) -> str:
    if not value.startswith(VALUE_MARK):
        return value
    try:
        return unseal(base64.urlsafe_b64decode(value[len(VALUE_MARK):])).decode("utf-8")
    except SealError:
        raise
    except ValueError:
        raise SealError(_ELSEWHERE) from None


@functools.lru_cache(maxsize=1)
def _account() -> str:
    """This Windows account's own number: names can be translated or renamed."""
    row = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], capture_output=True, text=True, check=True).stdout
    return row.strip().rsplit(",", 1)[1].strip('"')


def only_me(path: pathlib.Path) -> None:
    """Close a file, or a folder with everything in it, to every other account (the system itself can always get in)."""
    if not WINDOWS:
        os.chmod(path, 0o700 if path.is_dir() else 0o600)
        if path.is_dir():
            for child in path.rglob("*"):
                try:
                    os.chmod(child, 0o700 if child.is_dir() else 0o600)
                except OSError:
                    pass
        return
    rights = "(OI)(CI)F" if path.is_dir() else "F"
    done = subprocess.run(["icacls", str(path), "/inheritance:r", "/grant:r", f"*{_account()}:{rights}", f"*S-1-5-18:{rights}", "/q"], capture_output=True)
    if done.returncode:
        raise OSError(f"The permissions of {path.name} could not be set.")
