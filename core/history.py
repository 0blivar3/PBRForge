from __future__ import annotations

import numpy as np


class MapHistory:
    """Undo/redo snapshots bounded by both state count and total memory."""

    def __init__(self, limit: int = 20, max_bytes: int = 256 * 1024 * 1024):
        self.limit = max(2, int(limit))
        self.max_bytes = max(1, int(max_bytes))
        self._states: list[dict[str, np.ndarray]] = []
        self._metadata: list[dict] = []
        self._index = -1
        self._bytes = 0

    @staticmethod
    def _copy(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        copied = {}
        for name, image in state.items():
            array = np.asarray(image)
            if not np.issubdtype(array.dtype, np.number):
                raise ValueError(f"History map {name!r} must be a numeric array")
            copied[name] = np.array(array, copy=True)
        return copied

    @staticmethod
    def _size(state: dict[str, np.ndarray]) -> int:
        return sum(array.nbytes for array in state.values())

    def _recount(self) -> None:
        self._bytes = sum(self._size(state) for state in self._states)

    def _trim(self) -> None:
        while len(self._states) > 1 and (
            len(self._states) > self.limit or self._bytes > self.max_bytes
        ):
            removed = self._states.pop(0)
            self._metadata.pop(0)
            self._bytes -= self._size(removed)
            self._index -= 1
        self._index = max(0, self._index) if self._states else -1

    def reset(self, state: dict[str, np.ndarray] | None = None, metadata: dict | None = None) -> None:
        copied = self._copy(state or {})
        self._states = [copied]
        self._metadata = [dict(metadata or {})]
        self._index = 0
        self._bytes = self._size(copied)

    def record(self, state: dict[str, np.ndarray], metadata: dict | None = None) -> None:
        if self._index < 0:
            self.reset(state, metadata)
            return
        self._states = self._states[:self._index + 1]
        self._metadata = self._metadata[:self._index + 1]
        self._recount()
        copied = self._copy(state)
        self._states.append(copied)
        self._metadata.append(dict(metadata or {}))
        self._bytes += self._size(copied)
        self._index = len(self._states) - 1
        self._trim()

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return 0 <= self._index < len(self._states) - 1

    @property
    def memory_bytes(self) -> int:
        return self._bytes

    @property
    def current_metadata(self) -> dict:
        if not self._metadata or self._index < 0:
            return {}
        return dict(self._metadata[self._index])

    def undo(self) -> dict[str, np.ndarray]:
        if not self._states:
            return {}
        if not self.can_undo:
            return self._copy(self._states[max(0, self._index)])
        self._index -= 1
        return self._copy(self._states[self._index])

    def redo(self) -> dict[str, np.ndarray]:
        if not self._states:
            return {}
        if not self.can_redo:
            return self._copy(self._states[max(0, self._index)])
        self._index += 1
        return self._copy(self._states[self._index])
