#!/usr/bin/env python
"""Generate scripted Meta-World demonstrations in LeRobotDataset format (PLAN.md, Stage 3).

Uses Meta-World's built-in scripted policies (`lerobot.sim.integrations.metaworld.TASK_POLICY_MAPPING`)
on the fixed Meta-World task list (`configs/tasks/metaworld_easy10.yaml`) to produce successful
episodes with the exact same camera (`corner2`, 480x480), fps (80), 4-D state and 4-D action schema
as `lerobot/metaworld_mt50`.

Usage:
    python scripts/generate_metaworld_episodes.py \
        --task-list configs/tasks/metaworld_easy10.yaml \
        --out /tmp/xvla-scripted-mw \
        --episodes-per-task 10 \
        --seed 2000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xvla.data.task_lists import load_task_list  # noqa: E402
from xvla.utils.repro import set_seed, utc_now, write_json  # noqa: E402


def metaworld_dataset_features(height: int = 480, width: int = 480) -> dict[str, dict[str, Any]]:
    """Feature schema matching `lerobot/metaworld_mt50` (camera, 4-D state, 4-D action)."""
    return {
        "observation.image": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {"dtype": "float32", "shape": (4,), "names": None},
        "action": {"dtype": "float32", "shape": (4,), "names": None},
    }


def _make_mt1_env(task_name: str, camera_name: str = "corner2"):
    import metaworld

    mt1 = metaworld.MT1(task_name, seed=42)
    env = mt1.train_classes[task_name](render_mode="rgb_array", camera_name=camera_name)
    env.set_task(mt1.train_tasks[0])
    if camera_name == "corner2":
        env.model.cam_pos[2] = [0.75, 0.075, 0.7]
    env.reset()
    env._freeze_rand_vec = False  # enable per-seed object randomization
    env.seeded_rand_vec = True
    return env


def rollout_scripted_episode(
    env: Any,
    expert_policy: Any,
    task_instruction: str,
    seed: int,
    max_steps: int = 500,
    camera_name: str = "corner2",
) -> tuple[list[dict[str, Any]], bool]:
    """Run one scripted episode; return `(frames, succeeded)`."""
    if hasattr(env, "seed"):
        env.seed(seed)
    raw_obs, _ = env.reset(seed=seed)
    frames: list[dict[str, Any]] = []
    succeeded = False

    for _ in range(max_steps):
        image = env.render()
        if camera_name == "corner2":
            image = np.flip(image, (0, 1))
        image = np.ascontiguousarray(image, dtype=np.uint8)
        state = np.asarray(raw_obs[:4], dtype=np.float32).copy()
        action = np.asarray(expert_policy.get_action(raw_obs), dtype=np.float32).copy()
        frames.append(
            {
                "observation.image": image,
                "observation.state": state,
                "action": action,
                "task": task_instruction,
            }
        )
        raw_obs, _reward, done, truncated, info = env.step(action)
        if bool(info.get("success", 0)):
            succeeded = True
            break
        if done or truncated:
            break

    return frames, succeeded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task-list", type=Path, default=ROOT / "configs/tasks/metaworld_easy10.yaml")
    parser.add_argument("--out", type=Path, required=True, help="output LeRobotDataset root directory")
    parser.add_argument("--repo-id", default="xvla/metaworld_scripted_easy10")
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--max-attempts-per-episode", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--overwrite", action="store_true")
    opts = parser.parse_args()

    if opts.out.exists():
        if not opts.overwrite:
            raise SystemExit(f"{opts.out} already exists; pass --overwrite to replace")
        import shutil

        shutil.rmtree(opts.out)

    set_seed(opts.seed)
    task_list = load_task_list(opts.task_list)
    if task_list["benchmark"] != "metaworld":
        raise SystemExit(f"Expected a metaworld task list, got {task_list['benchmark']!r}")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.sim.integrations.metaworld import TASK_POLICY_MAPPING

    dataset = LeRobotDataset.create(
        repo_id=opts.repo_id,
        fps=80,
        features=metaworld_dataset_features(),
        root=opts.out,
        robot_type="metaworld",
        use_videos=True,
    )

    started = utc_now()
    t0 = time.time()
    per_task: list[dict[str, Any]] = []
    seed_cursor = opts.seed
    total_saved = 0
    total_frames = 0

    for task_entry in task_list["tasks"]:
        task_name = str(task_entry["name"])
        instruction = str(task_entry["instruction"])
        expert_cls = TASK_POLICY_MAPPING[task_name]
        env = _make_mt1_env(task_name)
        saved_for_task = 0
        attempts = 0
        max_attempts = opts.episodes_per_task * opts.max_attempts_per_episode
        try:
            while saved_for_task < opts.episodes_per_task and attempts < max_attempts:
                attempts += 1
                seed_cursor += 1
                frames, ok = rollout_scripted_episode(
                    env,
                    expert_cls(),
                    instruction,
                    seed=seed_cursor,
                    max_steps=opts.max_steps,
                )
                if not ok:
                    continue
                for frame in frames:
                    dataset.add_frame(frame)
                dataset.save_episode()
                saved_for_task += 1
                total_saved += 1
                total_frames += len(frames)
        finally:
            env.close()

        per_task.append(
            {
                "task": task_name,
                "instruction": instruction,
                "episodes_saved": saved_for_task,
                "attempts": attempts,
            }
        )
        print(
            f"[generate] {task_name}: {saved_for_task}/{opts.episodes_per_task} episodes ({attempts} attempts)",
            flush=True,
        )

    dataset.finalize()
    summary = {
        "created_utc": started,
        "wall_time_s": round(time.time() - t0, 2),
        "repo_id": opts.repo_id,
        "root": str(opts.out),
        "task_list": str(opts.task_list),
        "seed": opts.seed,
        "episodes_requested": opts.episodes_per_task * len(task_list["tasks"]),
        "episodes_saved": total_saved,
        "total_frames": total_frames,
        "per_task": per_task,
    }
    write_json(opts.out / "generated_summary.json", summary)
    print(f"[generate] saved {total_saved} episodes ({total_frames} frames) to {opts.out}", flush=True)
    return 0 if total_saved == summary["episodes_requested"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
