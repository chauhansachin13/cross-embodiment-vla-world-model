"""Fixed task lists (configs/tasks/): the tasks a run is trained on and evaluated on.

A task list names its benchmark (`libero` or `metaworld`) and its tasks, each with the instruction
sentence the simulator gives the policy. A run's training episodes are the dataset episodes whose
task is one of those sentences, and its evaluation runs exactly those tasks, so the training data and
the evaluation tasks cannot drift apart (CLAUDE.md rule 3).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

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


def dataset_episode_tasks(repo_id: str, revision: str | None) -> dict[int, list[str]]:
    """Each episode's task sentences, read from a dataset's metadata (needs LeRobot; downloads meta/ only)."""
    from lerobot.datasets import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id, revision=revision)
    columns = meta.episodes.select_columns(["episode_index", "tasks"]).to_dict()
    return {
        int(episode): [str(task) for task in tasks]
        for episode, tasks in zip(columns["episode_index"], columns["tasks"], strict=True)
    }
