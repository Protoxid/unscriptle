"""Shared low-level network error helpers."""
from __future__ import annotations

import errno
import socket
import sys

_UNREACHABLE_ERRNOS = frozenset({errno.ENETUNREACH, errno.EHOSTUNREACH})


def is_connection_refused(exc: BaseException) -> bool:
    """Return True when an exception or its URLError reason is ConnectionRefusedError."""
    for candidate in (exc, getattr(exc, "reason", None)):
        if isinstance(candidate, ConnectionRefusedError):
            return True
    return False


def is_pre_connect_error(exc: BaseException) -> bool:
    """Return True only when no connection was established, so no request left this process.

    Handles stdlib socket/URLError failures (gaierror, ConnectionRefusedError, ENETUNREACH,
    EHOSTUNREACH) and requests/urllib3 pre-connect errors when those modules are loaded.
    """
    requests_mod = sys.modules.get("requests")
    if requests_mod is not None:
        conn_err = getattr(getattr(requests_mod, "exceptions", None), "ConnectionError", None)
        if conn_err is not None and isinstance(exc, conn_err) and exc.args:
            reason = getattr(exc.args[0], "reason", exc.args[0])
            urllib3_exc = sys.modules.get("urllib3.exceptions")
            if urllib3_exc is not None:
                pre_types = tuple(
                    t
                    for t in (
                        getattr(urllib3_exc, "NewConnectionError", None),
                        getattr(urllib3_exc, "NameResolutionError", None),
                    )
                    if t is not None
                )
                if pre_types:
                    return isinstance(reason, pre_types)
            return False
    for candidate in (exc, getattr(exc, "reason", None)):
        if isinstance(candidate, (socket.gaierror, ConnectionRefusedError)):
            return True
        if isinstance(candidate, OSError) and candidate.errno in _UNREACHABLE_ERRNOS:
            return True
    return False
