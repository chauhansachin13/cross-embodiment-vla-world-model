"""CPU-only tests for task lists and episode-task metadata resolution."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from xvla.data import task_lists as tl


class _FakeEpisodes:
    def __init__(self, data: dict[str, list]):
        self._data = data
        self.column_names = list(data.keys())

    def select_columns(self, cols: list[str]):
        return _FakeEpisodes({c: self._data[c] for c in cols})

    def to_dict(self) -> dict[str, list]:
        return dict(self._data)

    def __getitem__(self, key: str):
        return self._data[key]


class _FakeTasksRow:
    def __init__(self, task_index: int):
        self.task_index = task_index


class _FakeTasksFrame:
    def __init__(self, mapping: dict[int, str]):
        self._mapping = mapping

    def iterrows(self):
        for idx, sentence in self._mapping.items():
            yield sentence, _FakeTasksRow(idx)


def test_task_list_loading_and_selection():
    libero = tl.load_task_list("configs/tasks/libero_object.yaml")
    metaworld = tl.load_task_list("configs/tasks/metaworld_easy10.yaml")
    assert len(libero["tasks"]) == 10
    assert len(metaworld["tasks"]) == 10
    assert tl.eval_env(libero) == {"type": "libero", "task": "libero_object", "task_ids": list(range(10))}
    assert tl.hash_rank(metaworld["group_tasks"], metaworld["selection_salt"])[:10] == [
        t["name"] for t in metaworld["tasks"]
    ]


def test_select_episodes_matches_exact_sentences():
    task_list = {
        "benchmark": "metaworld",
        "tasks": [
            {"name": "drawer-open-v3", "instruction": "Open a drawer"},
            {"name": "dial-turn-v3", "instruction": "Rotate a dial 180 degrees"},
        ],
    }
    ep_tasks = {
        0: ["Open a drawer"],
        1: ["Press a button"],
        2: ["Rotate a dial 180 degrees"],
        3: ["Open a drawer", "Press a button"],
    }
    out = tl.select_episodes(ep_tasks, task_list)
    assert out["episodes"] == [0, 2]
    assert out["episodes_per_task"] == {"Open a drawer": 1, "Rotate a dial 180 degrees": 1}


def test_episode_tasks_from_metadata_with_tasks_column():
    meta = SimpleNamespace(
        episodes=_FakeEpisodes({"episode_index": [0, 1], "tasks": [["Task A"], "Task B"]}),
        tasks=_FakeTasksFrame({0: "Task A", 1: "Task B"}),
    )
    assert tl.episode_tasks_from_metadata(meta) == {0: ["Task A"], 1: ["Task B"]}


def test_episode_tasks_from_metadata_with_task_index_column():
    meta = SimpleNamespace(
        episodes=_FakeEpisodes({"episode_index": [0, 1], "task_index": [np.int64(1), [0, 1]]}),
        tasks={0: "Task A", 1: "Task B"},
    )
    assert tl.episode_tasks_from_metadata(meta) == {0: ["Task B"], 1: ["Task A", "Task B"]}


def test_episode_tasks_fallback_to_remote_data_columns(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    meta = SimpleNamespace(
        episodes=_FakeEpisodes({"episode_index": [0, 1], "length": [10, 12]}),
        tasks=_FakeTasksFrame({0: "Pick up block", 2: "Push button"}),
    )
    calls: list[tuple[str, str | None, list[str]]] = []

    def fake_read_columns(repo_id: str, revision: str | None, columns: list[str], workers: int = 8):
        calls.append((repo_id, revision, columns))
        return {
            "episode_index": np.array([0, 0, 1, 1], dtype=np.int64),
            "task_index": np.array([2, 2, 0, 0], dtype=np.int64),
        }

    monkeypatch.setattr(tl, "read_columns", fake_read_columns)
    first = tl.dataset_episode_tasks("lerobot/libero", "abc123", meta=meta)
    assert first == {0: ["Push button"], 1: ["Pick up block"]}
    assert calls == [("lerobot/libero", "abc123", ["episode_index", "task_index"])]

    # Second call uses cached JSON without calling read_columns or touching meta again.
    second = tl.dataset_episode_tasks("lerobot/libero", "abc123")
    assert second == first
    assert len(calls) == 1


def test_episode_tasks_fallback_to_local_columns(monkeypatch, tmp_path):
    meta = SimpleNamespace(
        episodes=_FakeEpisodes({"episode_index": [0], "length": [5]}),
        tasks=_FakeTasksFrame({3: "Open a drawer"}),
    )
    monkeypatch.setattr(
        tl,
        "read_local_columns",
        lambda root, cols: {
            "episode_index": np.array([[0], [0]], dtype=np.int64),
            "task_index": np.array([[3], [3]], dtype=np.int64),
        },
    )
    assert tl.episode_tasks_from_metadata(meta, root=tmp_path) == {0: ["Open a drawer"]}


def test_episodes_from_frame_tasks_raises_on_unknown_task_index():
    with pytest.raises(KeyError, match="99"):
        tl.episodes_from_frame_tasks(np.array([0]), np.array([99]), {0: "Task A"})
