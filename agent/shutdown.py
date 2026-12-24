"""A request to stop, for the always-on mode (agent/daemon.py). In a normal single run nobody ever asks.

Work that has begun is finished: code that could start something new asks ``requested()`` first. Only plain waiting, which
changes nothing, goes through ``interruptible`` and ends at once.
"""
_requested = False
_waiting = False


class _Stop(BaseException):
    """Raised by the signal handler, only while waiting."""


def request(*_signal) -> None:
    global _requested
    _requested = True
    if _waiting:
        raise _Stop


def requested() -> bool:
    return _requested


def reset() -> None:
    global _requested, _waiting
    _requested = _waiting = False


def interruptible(wait):
    """The result of ``wait()``, or None when a stop was asked for before or during it."""
    global _waiting
    try:
        _waiting = True
        return None if _requested else wait()
    except _Stop:
        return None
    finally:
        _waiting = False
