"""Old import paths for modules that were split into parts.

``agent.runner``, ``agent.notifier``, ``agent.generator`` and ``agent.bsky_client`` only collect what their parts
define. A function looks names up in the part it lives in, so replacing one on the old path (``patch("agent.runner.
memory_store", ...)``) would have no effect. ``share`` passes such a replacement on to the parts.
"""
from __future__ import annotations

import sys
import types


def share(name, *parts):
    """Make setting an attribute of module ``name`` also set it in every part that holds the same object."""
    class Facade(types.ModuleType):
        def __setattr__(self, key, value):
            missing = object()
            old = vars(self).get(key, missing)
            super().__setattr__(key, value)
            for part in parts:
                if old is not missing and vars(part).get(key, missing) is old:
                    setattr(part, key, value)

    sys.modules[name].__class__ = Facade
