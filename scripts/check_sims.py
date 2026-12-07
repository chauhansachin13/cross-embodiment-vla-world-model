#!/usr/bin/env python
"""Stage 0: check that both simulators start and render without a display (MUJOCO_GL=egl).

For LIBERO (libero_object, task 0) and Meta-World (assembly-v3) it builds the environment the
way lerobot-eval does, resets it, takes a few zero actions and records the observation shapes,
the mean pixel value (0 would mean a black image) and the time per simulator step.

Usage:
    python scripts/check_sims.py --out runs/stage0/sim_check.json
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xvla.utils.repro import package_info, utc_now, write_json  # noqa: E402


def describe(obs: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obs, dict):
        out: dict[str, Any] = {}
        for key, value in obs.items():
            out.update(describe(value, f"{prefix}{key}/"))
        return out
    array = np.asarray(obs)
    return {prefix.rstrip("/"): {"shape": list(array.shape), "dtype": str(array.dtype), "mean": float(array.mean())}}


def check(env_cfg: Any, action_dim: int, steps: int) -> dict[str, Any]:
    from lerobot.envs import close_envs, make_env

    start = time.time()
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    suite = next(iter(envs))
    task_id = next(iter(envs[suite]))
    env = envs[suite][task_id]
    obs, _ = env.reset(seed=[0])
    reset_s = time.time() - start
    try:
        description = env.call("task_description")[0]
    except Exception:  # noqa: BLE001 - not every wrapper exposes it
        description = None
    start = time.time()
    for _ in range(steps):
        obs, _, _, _, _ = env.step(np.zeros((1, action_dim), dtype=np.float32))
    step_s = (time.time() - start) / steps
    close_envs(envs)
    return {
        "suite": suite,
        "task_id": task_id,
        "task_description": description,
        "observation_after_steps": describe(obs),
        "make_and_reset_s": reset_s,
        "steps": steps,
        "mean_step_s": step_s,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    opts = parser.parse_args()

    from lerobot.envs.configs import LiberoEnvConfig, MetaworldEnvConfig

    checks = {
        "libero": (lambda: LiberoEnvConfig(task="libero_object", task_ids=[0]), 7),
        "metaworld": (lambda: MetaworldEnvConfig(task="assembly-v3"), 4),
    }
    report: dict[str, Any] = {
        "created_utc": utc_now(),
        "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
        "packages": {name: package_info(name) for name in ("lerobot", "mujoco", "metaworld", "hf-libero", "robosuite")},
        "simulators": {},
    }
    failed = False
    for name, (make_cfg, action_dim) in checks.items():
        print(f"== {name}", flush=True)
        try:
            result = check(make_cfg(), action_dim, opts.steps)
            result["ok"] = True
        except Exception as err:  # noqa: BLE001 - record any failure and keep checking the other simulator
            failed = True
            result = {"ok": False, "error": repr(err), "traceback": traceback.format_exc()}
        report["simulators"][name] = result
        print({k: v for k, v in result.items() if k != "traceback"}, flush=True)
        if not result["ok"]:
            print(result["traceback"], flush=True)
    write_json(opts.out, report)
    print(f"wrote {opts.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
