from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Generator, Literal, Optional

ModuleKind = Literal["image", "chat"]
SupervisorState = Literal["idle", "image_busy", "chat_busy", "image_ready", "chat_ready"]


@dataclass
class SupervisorSnapshot:
    state: SupervisorState
    active_module: Optional[ModuleKind]
    last_transition_at: str
    message: str


class ModuleSupervisor:
    """Coordinate access to chat and image pipelines."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: SupervisorState = "idle"
        self._active_module: Optional[ModuleKind] = None
        self._last_transition_at = self._timestamp()
        self._message = "Application ready."

    def _timestamp(self) -> str:
        return datetime.now().isoformat(timespec="seconds")

    def snapshot(self) -> SupervisorSnapshot:
        with self._lock:
            return SupervisorSnapshot(
                state=self._state,
                active_module=self._active_module,
                last_transition_at=self._last_transition_at,
                message=self._message,
            )

    def _set_state(
        self,
        state: SupervisorState,
        active_module: Optional[ModuleKind],
        message: str,
    ) -> None:
        self._state = state
        self._active_module = active_module
        self._last_transition_at = self._timestamp()
        self._message = message

    @contextmanager
    def claim(self, module: ModuleKind, action: str) -> Generator[None, None, None]:
        busy_state: SupervisorState = "image_busy" if module == "image" else "chat_busy"
        ready_state: SupervisorState = "image_ready" if module == "image" else "chat_ready"
        opposite_ready_state: SupervisorState = "chat_ready" if module == "image" else "image_ready"

        with self._lock:
            if self._state in {"image_busy", "chat_busy"}:
                raise RuntimeError("Another module is already processing a request.")
            if self._state == opposite_ready_state:
                self._set_state("idle", None, f"Unloaded {self._active_module} module.")
            self._set_state(busy_state, module, action)

        try:
            yield
        except Exception:
            with self._lock:
                self._set_state("idle", None, f"{module.title()} request failed.")
            raise
        else:
            with self._lock:
                self._set_state(ready_state, module, f"{module.title()} module completed the last request.")
