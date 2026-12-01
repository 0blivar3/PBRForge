import numpy as np
from core.history import MapHistory


def test_history_undo_redo_restores_map_states():
    history = MapHistory(limit=5)
    first = {"height": np.zeros((4, 4), dtype=np.uint8)}
    second = {
        "height": np.full((4, 4), 127, dtype=np.uint8),
        "normal": np.ones((4, 4, 3), dtype=np.uint8),
    }
    history.reset(first)
    history.record(second)
    assert history.can_undo and not history.can_redo
    restored = history.undo()
    assert set(restored) == {"height"}
    assert np.array_equal(restored["height"], first["height"])
    assert history.can_redo
    redone = history.redo()
    assert set(redone) == {"height", "normal"}
    assert np.array_equal(redone["height"], second["height"])


def test_history_new_action_discards_redo_branch():
    history = MapHistory()
    history.reset({})
    history.record({"height": np.zeros((2, 2), dtype=np.uint8)})
    history.undo()
    history.record({"roughness": np.ones((2, 2), dtype=np.uint8)})
    assert not history.can_redo
    assert set(history.undo()) == set()


def test_history_is_bounded():
    history = MapHistory(limit=3)
    history.reset({})
    for value in range(5):
        history.record({"height": np.full((1, 1), value, dtype=np.uint8)})
    assert history.can_undo
    assert history.undo()["height"][0, 0] == 3


def test_history_respects_memory_budget():
    history = MapHistory(limit=10, max_bytes=20)
    history.reset({"height": np.zeros((4, 4), dtype=np.uint8)})
    history.record({"height": np.ones((4, 4), dtype=np.uint8)})
    assert history.memory_bytes <= 32
    assert not history.can_undo


def test_empty_history_undo_is_safe():
    history = MapHistory()
    assert history.undo() == {}
    assert history.redo() == {}


def test_history_restores_normal_map_metadata_with_snapshots():
    history = MapHistory(limit=5)
    history.reset({}, {"normal_convention": None})
    opengl = {"normal": np.zeros((2, 2, 3), dtype=np.uint8)}
    history.record(opengl, {"normal_convention": "opengl"})
    directx = {"normal": np.ones((2, 2, 3), dtype=np.uint8)}
    history.record(directx, {"normal_convention": "directx"})
    history.undo()
    assert history.current_metadata["normal_convention"] == "opengl"
    history.redo()
    assert history.current_metadata["normal_convention"] == "directx"
