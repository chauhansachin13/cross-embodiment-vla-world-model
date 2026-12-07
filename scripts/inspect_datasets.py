#!/usr/bin/env python
"""Stage 0: describe both datasets at their pinned revisions (configs/datasets.yaml).

For each dataset this script
- reads meta/info.json and the task list through LeRobot,
- reads the non-image columns of every data file over HTTP range requests, so the 45.9 GB of
  images embedded in Meta-World's data files are never downloaded,
- computes per-dimension action and state ranges over all frames and the distinct gripper values,
- loads one real sample through LeRobotDataset and records every tensor's shape,
- checks the unit-test fixture rows (tests/fixtures/real_samples.json) against the pinned data,
- for Meta-World, counts the distinct initial object, goal and hand positions of each task.

Usage:
    python scripts/inspect_datasets.py --out runs/stage0/dataset_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xvla.config import pinned_datasets  # noqa: E402
from xvla.utils.repro import package_info, utc_now, write_json  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "real_samples.json"
BASE_COLUMNS = ["index", "episode_index", "frame_index", "task_index", "action", "observation.state"]
EXTRA_COLUMNS = {"metaworld": ["observation.environment_state", "next.success"]}
GRIPPER_DIM = {"libero": 6, "metaworld": 3}


def read_columns(repo_id: str, revision: str, columns: list[str], workers: int = 8) -> dict[str, np.ndarray]:
    """Read some columns of every data file, fetching only the byte ranges of those columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{repo_id}@{revision}/data/*/*.parquet"))
    if not files:
        raise RuntimeError(f"No data files found for {repo_id}@{revision}")

    def read(path: str) -> pa.Table:
        with fs.open(path, "rb", cache_type="none") as handle:
            return pq.ParquetFile(handle).read(columns=columns)

    with ThreadPoolExecutor(workers) as pool:
        table = pa.concat_tables(list(pool.map(read, files)))
    out: dict[str, np.ndarray] = {"_files": np.asarray(len(files))}
    for name in columns:
        array = table.column(name).combine_chunks()
        if pa.types.is_list(array.type) or pa.types.is_large_list(array.type) or pa.types.is_fixed_size_list(array.type):
            out[name] = array.flatten().to_numpy(zero_copy_only=False).reshape(len(array), -1)
        else:
            out[name] = array.to_numpy(zero_copy_only=False)
    return out


def vector_stats(values: np.ndarray) -> dict[str, list[float]]:
    values = values.astype(np.float64)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
    }


def task_names(meta: Any) -> dict[int, str]:
    tasks = meta.tasks
    return {int(row.task_index): str(task) for task, row in tasks.iterrows()}


def per_task_counts(cols: dict[str, np.ndarray], names: dict[int, str]) -> list[dict[str, Any]]:
    rows = []
    for task_index in sorted(np.unique(cols["task_index"]).tolist()):
        selected = cols["task_index"] == task_index
        episodes = np.unique(cols["episode_index"][selected])
        rows.append(
            {
                "task_index": int(task_index),
                "task": names.get(int(task_index)),
                "episodes": int(len(episodes)),
                "frames": int(selected.sum()),
                "first_episode": int(episodes.min()),
                "last_episode": int(episodes.max()),
            }
        )
    return rows


def metaworld_diversity(cols: dict[str, np.ndarray], names: dict[int, str]) -> list[dict[str, Any]]:
    first = cols["frame_index"] == 0
    task_index = cols["task_index"][first]
    env_state = cols["observation.environment_state"][first]
    state = cols["observation.state"][first]
    success_by_episode: dict[int, bool] = {}
    for episode, success in zip(cols["episode_index"].tolist(), cols["next.success"].tolist(), strict=True):
        success_by_episode[episode] = success_by_episode.get(episode, False) or bool(success)
    episode_task = dict(zip(cols["episode_index"].tolist(), cols["task_index"].tolist(), strict=True))
    rows = []
    for task in sorted(np.unique(task_index).tolist()):
        selected = task_index == task
        episodes = [e for e, t in episode_task.items() if t == task]
        rows.append(
            {
                "task_index": int(task),
                "task": names.get(int(task)),
                "episodes": int(selected.sum()),
                "distinct_initial_object_positions": int(len(np.unique(env_state[selected][:, 4:7], axis=0))),
                "distinct_goal_positions": int(len(np.unique(env_state[selected][:, 36:39], axis=0))),
                "distinct_initial_hand_positions": int(len(np.unique(state[selected][:, :3], axis=0))),
                "episodes_with_success": int(sum(success_by_episode[e] for e in episodes)),
            }
        )
    return rows


def fixture_check(name: str, cols: dict[str, np.ndarray]) -> dict[str, Any]:
    fixture = json.loads(FIXTURE.read_text())[name]
    position = {int(index): i for i, index in enumerate(cols["index"].tolist())}
    diffs_action, diffs_state = [], []
    for row in fixture["rows"]:
        i = position[int(row["index"])]
        diffs_action.append(np.abs(cols["action"][i].astype(np.float64) - np.asarray(row["action"])).max())
        diffs_state.append(
            np.abs(cols["observation.state"][i].astype(np.float64) - np.asarray(row["observation.state"])).max()
        )
    return {
        "rows_checked": len(fixture["rows"]),
        "max_abs_diff_action": float(max(diffs_action)),
        "max_abs_diff_state": float(max(diffs_state)),
    }


def sample_shapes(repo_id: str, revision: str) -> dict[str, Any]:
    from lerobot.datasets import LeRobotDataset
    from lerobot.utils.import_utils import get_safe_default_video_backend

    backend = get_safe_default_video_backend()
    dataset = LeRobotDataset(repo_id, revision=revision, episodes=[0], video_backend=backend)
    item = dataset[0]
    return {
        "video_backend": backend,
        "episode_index": int(item["episode_index"]),
        "frame_index": int(item["frame_index"]),
        "task": item.get("task"),
        "tensors": {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in item.items()
            if hasattr(value, "shape")
        },
    }


def describe(name: str, repo_id: str, revision: str) -> dict[str, Any]:
    from lerobot.datasets import LeRobotDatasetMetadata

    started = time.time()
    meta = LeRobotDatasetMetadata(repo_id, revision=revision)
    info = meta.info
    names = task_names(meta)
    cols = read_columns(repo_id, revision, BASE_COLUMNS + EXTRA_COLUMNS.get(name, []))
    gripper = np.unique(cols["action"][:, GRIPPER_DIM[name]])
    report: dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "robot_type": info.get("robot_type"),
        "codebase_version": info.get("codebase_version"),
        "fps": info.get("fps"),
        "total_episodes": info.get("total_episodes"),
        "total_frames": info.get("total_frames"),
        "total_tasks": info.get("total_tasks"),
        "features": {
            key: {"dtype": value.get("dtype"), "shape": value.get("shape"), "names": value.get("names")}
            for key, value in info["features"].items()
        },
        "camera_keys": list(meta.camera_keys),
        "data_files_read": int(cols["_files"]),
        "frames_read": int(len(cols["index"])),
        "episodes_read": int(len(np.unique(cols["episode_index"]))),
        "action_stats": vector_stats(cols["action"]),
        "state_stats": vector_stats(cols["observation.state"]),
        "gripper_action": {
            "dim": GRIPPER_DIM[name],
            "distinct_values": int(len(gripper)),
            "values": gripper.astype(np.float64).tolist() if len(gripper) <= 10 else None,
            "fraction_positive": float((cols["action"][:, GRIPPER_DIM[name]] > 0).mean()),
        },
        "tasks": per_task_counts(cols, names),
        "fixture_check": fixture_check(name, cols),
        "sample": sample_shapes(repo_id, revision),
    }
    if name == "metaworld":
        report["initial_state_diversity"] = metaworld_diversity(cols, names)
    report["seconds"] = time.time() - started
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()

    report: dict[str, Any] = {
        "created_utc": utc_now(),
        "lerobot": package_info("lerobot"),
        "datasets": {},
    }
    for name, entry in pinned_datasets().items():
        print(f"== {name}: {entry['repo_id']} @ {entry['revision']}", flush=True)
        report["datasets"][name] = describe(name, entry["repo_id"], entry["revision"])
        ds = report["datasets"][name]
        print(
            json.dumps(
                {
                    key: ds[key]
                    for key in ("fps", "total_episodes", "total_frames", "total_tasks", "camera_keys", "gripper_action")
                },
                indent=2,
            ),
            flush=True,
        )
        print(json.dumps(ds["sample"], indent=2), flush=True)
        print("fixture check:", ds["fixture_check"], flush=True)
    write_json(opts.out, report)
    print(f"wrote {opts.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
