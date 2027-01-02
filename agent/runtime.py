"""Explicit offline / preview / live execution boundaries."""
import os
from contextlib import contextmanager
from contextvars import ContextVar

MODE = ContextVar("execution_mode", default=os.environ.get("PERSONA_MODE", "live"))  # noqa: B039

always_on = False  # set once by the always-on process (agent/daemon.py); shown by /health


@contextmanager
def execution_mode(mode):
    if mode not in {"offline", "preview", "live"}:
        raise ValueError("Unknown execution mode")
    token = MODE.set(mode)
    try:
        yield
    finally:
        MODE.reset(token)


def may_publish():
    return MODE.get() == "live"
