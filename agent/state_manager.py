"""
agent/state_manager.py — her current feelings and a few dates, saved between runs.

Feelings are hers: she decides them after real events (agent/emotions.py), and they fade with time. Now and then one
comes over her by itself (agent/unprompted.py).
There is no battery, fatigue or drive that fills or drains by itself.
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, Optional

from .config import MEMORY_DIR


STATE_FILE = MEMORY_DIR / "agent_state.json"


@dataclass
class AgentState:
    mood_descriptor: str = ""
    last_updated: str = ""
    last_consolidation_date: str = ""
    # Mixed feelings from real events; see agent/emotions.py.
    emotions: Dict[str, Any] = field(default_factory=dict)
    # When it was last looked at whether a feeling came by itself, and the last ones that did; see agent/unprompted.py.
    unprompted: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StateManager:
    def __init__(self, state_file: Optional[pathlib.Path] = None):
        self.state_file = state_file or STATE_FILE
        self._state: Optional[AgentState] = None

    def get_state(self) -> AgentState:
        if self._state is None:
            self._state = self.load_state()
        return self._state

    def load_state(self) -> AgentState:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                return AgentState(
                    mood_descriptor=str(data.get("mood_descriptor", "")),
                    last_updated=str(data.get("last_updated", "")),
                    last_consolidation_date=str(data.get("last_consolidation_date", "")),
                    emotions=data.get("emotions") if isinstance(data.get("emotions"), dict) else {},
                    unprompted=data.get("unprompted") if isinstance(data.get("unprompted"), dict) else {},
                )
            except Exception as e:
                print(f"[StateManager] Failed to parse state file, using defaults: {e}")
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        state = AgentState(last_updated=now_iso)
        self.save_state(state)
        return state

    def save_state(self, state: Optional[AgentState] = None, now=None) -> None:
        if state is not None:
            self._state = state
        cur = self._state or AgentState()
        cur.last_updated = (now or dt.datetime.now(dt.timezone.utc)).isoformat()
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        from .storage import write_json
        write_json(self.state_file, cur.to_dict())

    def record_feelings(self, feelings: Dict[str, object], cause: str, scope: str) -> None:
        """Feelings she decided she has after a real event, each with how strong it is now (and how long it stays, if she said)."""
        from .emotions import apply_appraisal, short_mood
        st = self.get_state()
        st.emotions = apply_appraisal(st.emotions, feelings, cause, scope)
        st.mood_descriptor = short_mood(st.emotions)
        self.save_state(st)

    def feelings_text(self, scope: str) -> str:
        """The current blend of feelings in words; public scope hides private causes."""
        from .emotions import describe
        st = self.get_state()
        return describe(st.emotions, scope)

    def feelings_list(self) -> str:
        """All her feelings with their reasons, private ones too: only ever for the operator's own chat."""
        from .emotions import listing
        try:
            return listing(self.get_state().emotions)
        except Exception as error:  # his other messages are still to be answered
            return f"feelings: unreadable ({type(error).__name__})"

    def format_prompt_state(self) -> str:
        feelings = self.feelings_text("public") or "even, nothing in particular"
        return (
            f"- How you feel (let it colour what you do when it fits; never force a mood post and never mention or hint "
            f"at private conversations): '{feelings}'."
        )


state_manager = StateManager()
