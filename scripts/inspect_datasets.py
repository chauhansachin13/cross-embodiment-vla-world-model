#!/usr/bin/env python
"""Stage 0: describe both datasets at their pinned revisions (configs/datasets.yaml).

For each dataset this script
- reads meta/info.json and the task list through LeRobot,
- reads the non-image columns of every data file with HTTP range requests, so the 45.9 GB of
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
import io
import json
import sys
import threading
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


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of one remote file that downloads only the byte ranges asked for.

    The Hub's /resolve/ address is asked once per file for the storage (CDN) address it redirects
    to; every range request then goes to that address. This keeps the number of requests to the
    Hub itself at one per file, well inside its rate limits for clients without a token.
    """

    def __init__(self, resolve_url: str, size: int, session: Any, attempts: int = 6) -> None:
        super().__init__()
        self.resolve_url, self._size, self.session, self.attempts = resolve_url, size, session, attempts
        self.url: str | None = None
        self.pos = 0
        self.range_requests = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def size(self) -> int:
        return self._size

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self._size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int | None = -1) -> bytes:
        end = self._size if n is None or n < 0 else min(self._size, self.pos + n)
        if end <= self.pos:
            return b""
        data = self._get(self.pos, end - 1)
        self.pos = end
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def _storage_url(self) -> str:
        response = self.session.get(self.resolve_url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60)
        response.close()
        if response.status_code not in (200, 206):
            raise OSError(f"HTTP {response.status_code} while resolving {self.resolve_url}")
        return response.url

    def _get(self, start: int, end: int) -> bytes:
        error: Exception | None = None
        for attempt in range(self.attempts):
            try:
                if self.url is None:
                    self.url = self._storage_url()
                response = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                if response.status_code == 206 and len(response.content) == end - start + 1:
                    self.range_requests += 1
                    return response.content
                if response.status_code in (401, 403, 404, 410):
                    self.url = None  # the signed storage address expired: ask the Hub again
                raise OSError(f"HTTP {response.status_code} for bytes {start}-{end} of {self.resolve_url}")
            except Exception as err:  # noqa: BLE001 - network errors and rate limits are retried
                error = err
                time.sleep(min(60, 5 * 2**attempt))
        raise OSError(f"giving up on {self.resolve_url} after {self.attempts} attempts") from error


def read_columns(repo_id: str, revision: str, columns: list[str], workers: int = 8) -> dict[str, np.ndarray]:
    """Read some columns of every data file, downloading only the byte ranges of those columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import requests
    from huggingface_hub import HfApi, hf_hub_url

    entries = HfApi().list_repo_tree(repo_id, path_in_repo="data", recursive=True, repo_type="dataset", revision=revision)
    files = sorted((e.path, e.size) for e in entries if e.path.endswith(".parquet"))
    if not files:
        raise RuntimeError(f"No data files found for {repo_id}@{revision}")
    local = threading.local()
    counts: list[int] = []

    def read(item: tuple[str, int]) -> pa.Table:
        if not hasattr(local, "session"):
            local.session = requests.Session()
        path, size = item
        url = hf_hub_url(repo_id, path, repo_type="dataset", revision=revision)
        with RangeFile(url, size, local.session) as handle:
            table = pq.ParquetFile(handle, pre_buffer=True).read(columns=columns)
            counts.append(handle.range_requests)
        return table

    with ThreadPoolExecutor(workers) as pool:
        table = pa.concat_tables(list(pool.map(read, files)))
    out: dict[str, np.ndarray] = {
        "_files": np.asarray(len(files)),
        "_bytes_in_files": np.asarray(sum(size for _, size in files)),
        "_range_requests": np.asarray(sum(counts)),
    }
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
        "data_file_bytes": int(cols["_bytes_in_files"]),
        "range_requests": int(cols["_range_requests"]),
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
