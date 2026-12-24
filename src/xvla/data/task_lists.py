"""Fixed task lists (configs/tasks/): the tasks a run is trained on and evaluated on.

A task list names its benchmark (`libero` or `metaworld`) and its tasks, each with the instruction
sentence the simulator gives the policy. A run's training episodes are the dataset episodes whose
task is one of those sentences, and its evaluation runs exactly those tasks, so the training data and
the evaluation tasks cannot drift apart (CLAUDE.md rule 3).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from xvla.data.parquet_columns import read_columns, read_local_columns

ROOT = Path(__file__).resolve().parents[3]
BENCHMARKS = ("libero", "metaworld")


def load_task_list(path: str | Path) -> dict[str, Any]:
    """Read and check a task list; relative paths are taken from the repository root."""
    full = Path(path) if Path(path).is_absolute() else ROOT / path
    task_list = yaml.safe_load(full.read_text())
    if task_list.get("benchmark") not in BENCHMARKS:
        raise ValueError(f"{path}: benchmark must be one of {BENCHMARKS}")
    tasks = task_list.get("tasks") or []
    if not tasks:
        raise ValueError(f"{path}: no tasks")
    key = "task_id" if task_list["benchmark"] == "libero" else "name"
    if task_list["benchmark"] == "libero" and not task_list.get("suite"):
        raise ValueError(f"{path}: a LIBERO task list needs a suite")
    for field in (key, "instruction"):
        values = [task.get(field) for task in tasks]
        if any(value is None for value in values) or len(set(values)) != len(values):
            raise ValueError(f"{path}: every task needs a distinct {field!r}")
    return task_list


def instructions(task_list: Mapping[str, Any]) -> list[str]:
    return [str(task["instruction"]) for task in task_list["tasks"]]


def hash_rank(names: Iterable[str], salt: str) -> list[str]:
    """Names ordered by the SHA-256 of salt + name: a seeded random order anyone can recompute."""
    return sorted(names, key=lambda name: hashlib.sha256(f"{salt}{name}".encode()).hexdigest())


def eval_env(task_list: Mapping[str, Any]) -> dict[str, Any]:
    """LeRobot `--env.*` options that evaluate exactly the tasks of a task list."""
    if task_list["benchmark"] == "libero":
        return {
            "type": "libero",
            "task": task_list["suite"],
            "task_ids": [int(task["task_id"]) for task in task_list["tasks"]],
        }
    return {"type": "metaworld", "task": ",".join(str(task["name"]) for task in task_list["tasks"])}


def select_episodes(
    episode_tasks: Mapping[int, Sequence[str]], task_list: Mapping[str, Any]
) -> dict[str, Any]:
    """The dataset episodes whose task sentences all belong to the task list, with a count per task.

    `episode_tasks` maps each episode index to its task sentences, as stored in the dataset's metadata.
    Raises if a listed task has no episode, so a typo in a task list cannot silently shrink the data.
    """
    per_task = {sentence: 0 for sentence in instructions(task_list)}
    episodes = []
    for episode in sorted(episode_tasks):
        tasks = list(episode_tasks[episode])
        if tasks and all(task in per_task for task in tasks):
            episodes.append(int(episode))
            for task in set(tasks):
                per_task[task] += 1
    missing = [sentence for sentence, count in per_task.items() if count == 0]
    if missing:
        raise ValueError(f"No dataset episode has these task sentences: {missing}")
    return {"episodes": episodes, "episodes_per_task": per_task}


def _episode_tasks_cache_path(repo_id: str, revision: str) -> Path:
    digest = hashlib.sha256(f"{repo_id}@{revision}".encode()).hexdigest()[:16]
    base = Path(os.environ.get("HF_HOME") or tempfile.gettempdir())
    return base / "xvla-cache" / f"episode_tasks_{digest}.json"


def _column_names(episodes: Any) -> list[str]:
    if hasattr(episodes, "column_names"):
        return list(episodes.column_names)
    if hasattr(episodes, "features") and episodes.features is not None:
        return list(episodes.features)
    if isinstance(episodes, Mapping):
        return list(episodes.keys())
    return []


def _select_episode_columns(episodes: Any, columns: list[str]) -> Mapping[str, Any]:
    if hasattr(episodes, "select_columns"):
        return episodes.select_columns(columns).to_dict()
    return {col: episodes[col] for col in columns}


def task_index_to_names(meta: Any) -> dict[int, str]:
    """Map integer `task_index` to task sentence strings from `LeRobotDatasetMetadata.tasks`."""
    tasks = getattr(meta, "tasks", None)
    if tasks is None:
        raise ValueError("Dataset metadata has no tasks table")
    if isinstance(tasks, Mapping):
        return {int(k): str(v) for k, v in tasks.items()}
    return {int(row.task_index): str(task) for task, row in tasks.iterrows()}


def episodes_from_frame_tasks(
    episode_indices: Sequence[int] | np.ndarray,
    task_indices: Sequence[int] | np.ndarray,
    task_names: Mapping[int, str],
) -> dict[int, list[str]]:
    """Aggregate frame-level `(episode_index, task_index)` pairs into `{episode: [task_sentences]}`."""
    ep_arr = np.asarray(episode_indices, dtype=np.int64).reshape(-1)
    tk_arr = np.asarray(task_indices, dtype=np.int64).reshape(-1)
    if ep_arr.shape != tk_arr.shape:
        raise ValueError(f"episode_index and task_index length mismatch: {ep_arr.shape} vs {tk_arr.shape}")
    if ep_arr.size == 0:
        return {}
    pairs = np.unique(np.column_stack([ep_arr, tk_arr]), axis=0)
    missing = sorted({int(tk) for tk in pairs[:, 1].tolist()} - set(task_names))
    if missing:
        raise KeyError(f"task_index value(s) {missing} missing from dataset meta.tasks")
    out: dict[int, list[str]] = {}
    for ep, tk in pairs.tolist():
        out.setdefault(int(ep), []).append(task_names[int(tk)])
    return out


def episode_tasks_from_metadata(
    meta: Any,
    *,
    repo_id: str | None = None,
    revision: str | None = None,
    root: str | Path | None = None,
) -> dict[int, list[str]]:
    """Resolve `{episode_index: [task_sentences]}` from `meta.episodes` or `data/*.parquet`."""
    episodes = getattr(meta, "episodes", None)
    if episodes is None:
        raise ValueError("Dataset metadata has no episodes table")
    cols = _column_names(episodes)
    if "tasks" in cols:
        selected = _select_episode_columns(episodes, ["episode_index", "tasks"])
        return {
            int(ep): ([tasks] if isinstance(tasks, str) else ([] if tasks is None else [str(t) for t in tasks]))
            for ep, tasks in zip(selected["episode_index"], selected["tasks"], strict=True)
        }
    if "task_index" in cols:
        names = task_index_to_names(meta)
        selected = _select_episode_columns(episodes, ["episode_index", "task_index"])
        out: dict[int, list[str]] = {}
        for ep, ti in zip(selected["episode_index"], selected["task_index"], strict=True):
            indices = [int(ti)] if isinstance(ti, (int, np.integer)) else [int(x) for x in ti]
            out[int(ep)] = [names[idx] for idx in indices]
        return out

    names = task_index_to_names(meta)
    if root is not None:
        frame_cols = read_local_columns(root, ["episode_index", "task_index"])
    elif repo_id:
        frame_cols = read_columns(repo_id, revision, ["episode_index", "task_index"])
    else:
        raise ValueError("meta.episodes lacks 'tasks'/'task_index' and no repo_id or root was given")
    return episodes_from_frame_tasks(frame_cols["episode_index"], frame_cols["task_index"], names)


def dataset_episode_tasks(
    repo_id: str,
    revision: str | None = None,
    root: str | Path | None = None,
    *,
    meta: Any = None,
    use_cache: bool = True,
) -> dict[int, list[str]]:
    """Each episode's task sentences, read from dataset metadata (or `episode_index`/`task_index` parquet columns)."""
    cache_path = _episode_tasks_cache_path(repo_id, revision) if (use_cache and root is None and revision) else None
    if cache_path is not None and cache_path.is_file():
        cached = json.loads(cache_path.read_text())
        if isinstance(cached, dict) and cached:
            return {int(k): [str(t) for t in v] for k, v in cached.items()}

    if meta is None:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(repo_id, root=root, revision=revision)

    episode_tasks = episode_tasks_from_metadata(meta, repo_id=repo_id, revision=revision, root=root)
    if cache_path is not None and episode_tasks:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps({str(k): v for k, v in sorted(episode_tasks.items())}))
            tmp_path.replace(cache_path)
        except OSError:
            pass
    return episode_tasks
