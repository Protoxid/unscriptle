"""Backwards-compatible runtime collaborator container for Unscriptle.

Bundles the live runtime collaborators in a frozen typed dataclass so callers
and tests can inject substitutes explicitly while default code paths continue
using module-level singletons.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .budget_manager import BudgetManager
    from .config import AgentConfig
    from .fanvue_client import FanvueClient
    from .generator import ContentGenerator
    from .image_engine import ImageEngine
    from .memory_store import MemoryStore
    from .vault import PrivateVault


@dataclass(frozen=True)
class AppContext:
    """Immutable bundle of core runtime collaborators."""

    config: AgentConfig
    memory_store: MemoryStore
    vault: PrivateVault
    budget_manager: BudgetManager
    generator: ContentGenerator
    fanvue_client: FanvueClient
    image_engine: ImageEngine

    @classmethod
    def default(cls) -> AppContext:
        """Return an AppContext backed by the live module-level singletons.

        Imports are deferred until call time to avoid import cycles.
        """
        from .budget_manager import budget_manager
        from .config import config
        from .fanvue_client import fanvue_client
        from .generator import generator
        from .image_engine import image_engine
        from .memory_store import memory_store
        from .vault import vault

        return cls(
            config=config,
            memory_store=memory_store,
            vault=vault,
            budget_manager=budget_manager,
            generator=generator,
            fanvue_client=fanvue_client,
            image_engine=image_engine,
        )

    def with_overrides(self, **overrides: Any) -> AppContext:
        """Return a new AppContext with the named collaborator(s) replaced."""
        return replace(self, **overrides)
