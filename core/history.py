from __future__ import annotations
import numpy as np


class MapHistory:
    """Bounded undo/redo history for generated texture-map states."""

    def __init__(self, limit: int = 20):
        self.limit = max(2, int(limit))
        self._states: list[dict[str, np.ndarray]] = []
        self._index = -1

    @staticmethod
    def _copy(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {name: np.array(image, copy=True) for name, image in state.items()}

    def reset(self, state: dict[str, np.ndarray] | None = None) -> None:
        self._states = [self._copy(state or {})]
        self._index = 0

    def record(self, state: dict[str, np.ndarray]) -> None:
        if self._index < 0:
            self.reset(state)
            return
        self._states = self._states[:self._index + 1]
        self._states.append(self._copy(state))
        if len(self._states) > self.limit:
            self._states.pop(0)
        self._index = len(self._states) - 1

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return 0 <= self._index < len(self._states) - 1

    def undo(self) -> dict[str, np.ndarray]:
        if not self.can_undo:
            return self._copy(self._states[max(0, self._index)])
        self._index -= 1
        return self._copy(self._states[self._index])

    def redo(self) -> dict[str, np.ndarray]:
        if not self.can_redo:
            return self._copy(self._states[max(0, self._index)])
        self._index += 1
        return self._copy(self._states[self._index])
