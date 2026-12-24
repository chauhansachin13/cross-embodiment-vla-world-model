#!/usr/bin/env python
"""Closed-loop evaluation of a trained run with LeRobot's evaluation script.

Usage:
    python scripts/eval.py configs/stage0/smoke_libero.yaml --runs-dir runs --name smoke
        [--checkpoint last|<step, e.g. 020000>] [--set eval.n_episodes=10 ...]

Reads the `eval` section of the config (simulator, task list, episodes, seed) and the checkpoint
in runs/<run_id>/lerobot/checkpoints/. Writes runs/<run_id>/eval/<name>/:
    command.txt, eval.log      the exact command and its console output
    lerobot/eval_info.json     LeRobot's own per-episode results
    eval_summary.json          success counts per task and overall, seed, checkpoint, code version
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xvla.config import eval_cli_args, is_xvla_config, load_config  # noqa: E402
from xvla.eval.rollout import run_closed_loop_eval  # noqa: E402
from xvla.utils.repro import git_info, hardware_info, package_info, read_json, utc_now, write_json  # noqa: E402


def summarize(eval_info: dict) -> dict:
    keep = ("n_success", "n_episodes", "pc_success", "pc_success_ci95", "avg_sum_reward", "eval_s")
    overall = {key: eval_info.get("overall", {}).get(key) for key in keep}
    per_task = [
        {
            "task_group": item.get("task_group"),
            "task_id": item.get("task_id"),
            "n_success": item.get("n_success"),
            "n_episodes": item.get("n_episodes"),
            "pc_success": item.get("pc_success"),
        }
        for item in eval_info.get("per_task", [])
    ]
    return {"overall": overall, "per_task": per_task}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", required=True, help="name of this evaluation, e.g. smoke or final_50ep")
    parser.add_argument("--checkpoint", default="last")
    parser.add_argument("--target", help="eval_targets key for cross-embodiment configs (e.g. libero, metaworld)")
    parser.add_argument("--n-action-steps", type=int, help="override action execution horizon (10, 25, 50)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    opts = parser.parse_args()

    config = load_config(opts.config, opts.overrides)
    run_dir = opts.runs_dir / config["run_id"]
    checkpoint = run_dir / "lerobot" / "checkpoints" / opts.checkpoint / "pretrained_model"
    if not checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    eval_dir = run_dir / "eval" / opts.name
    if eval_dir.exists():
        raise SystemExit(f"{eval_dir} already exists; choose another --name")
    eval_dir.mkdir(parents=True)

    if is_xvla_config(config) or opts.target is not None or opts.n_action_steps is not None:
        import contextlib
        import io
        import traceback

        cmd = [
            sys.executable,
            str(Path(__file__)),
            str(opts.config),
            "--runs-dir",
            str(opts.runs_dir),
            "--name",
            opts.name,
            "--checkpoint",
            opts.checkpoint,
            *(["--target", opts.target] if opts.target else []),
            *(["--n-action-steps", str(opts.n_action_steps)] if opts.n_action_steps else []),
        ]
        (eval_dir / "command.txt").write_text(shlex.join(cmd) + "\n")

        class _Tee(io.TextIOBase):
            def __init__(self, a, b):
                self.a, self.b = a, b

            def write(self, s):
                self.a.write(s)
                self.b.write(s)
                return len(s)

            def flush(self):
                self.a.flush()
                self.b.flush()

        with open(eval_dir / "eval.log", "w") as log_file:
            tee_out = _Tee(sys.stdout, log_file)
            tee_err = _Tee(sys.stderr, log_file)
            with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
                try:
                    summary = run_closed_loop_eval(
                        config=config,
                        checkpoint_dir=checkpoint,
                        eval_dir=eval_dir,
                        eval_name=opts.name,
                        eval_target=opts.target,
                        n_action_steps_override=opts.n_action_steps,
                        root_dir=ROOT,
                    )
                except Exception:
                    traceback.print_exc()
                    raise
        print(json.dumps({k: summary[k] for k in ("exit_code", "wall_time_s", "overall")}, indent=2), flush=True)
        return int(summary["exit_code"])

    step_file = checkpoint.parent / "training_state" / "training_step.json"
    checkpoint_step = read_json(step_file).get("step") if step_file.exists() else None
    command = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_eval",
        *eval_cli_args(config, checkpoint, eval_dir / "lerobot"),
    ]
    (eval_dir / "command.txt").write_text(shlex.join(command) + "\n")
    print(shlex.join(command), flush=True)

    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    started = utc_now()
    start = time.time()
    with open(eval_dir / "eval.log", "w") as log:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, cwd=ROOT
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        exit_code = process.wait()
    wall_time = time.time() - start

    info_path = eval_dir / "lerobot" / "eval_info.json"
    results = summarize(read_json(info_path)) if info_path.exists() else {"overall": {}, "per_task": []}
    summary = {
        "run_id": config["run_id"],
        "eval_name": opts.name,
        "started_utc": started,
        "exit_code": exit_code,
        "wall_time_s": wall_time,
        "checkpoint": opts.checkpoint,
        "checkpoint_step": checkpoint_step,
        "env": config["eval"]["env"],
        "n_episodes_per_task": config["eval"].get("n_episodes"),
        "seed": config["eval"].get("seed", config["seed"]),
        "policy_overrides": config["eval"].get("policy", {}),
        **results,
        "git": git_info(ROOT),
        "packages": {name: package_info(name) for name in ("lerobot", "torch", "metaworld", "hf-libero")},
        "hardware": hardware_info(),
    }
    write_json(eval_dir / "eval_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("exit_code", "wall_time_s", "overall")}, indent=2), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
