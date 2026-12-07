#!/usr/bin/env python
"""Train one experiment from a YAML config with LeRobot's training script.

Usage:
    python scripts/train.py configs/stage0/smoke_libero.yaml --runs-dir runs [--set train.steps=100 ...]
    python scripts/train.py <config> --runs-dir runs --resume      continue from the last checkpoint

Writes runs/<run_id>/:
    run_info.json         resolved config, seed, git commit, package versions, dataset revision, hardware
    command.txt           the exact training command
    train.log             full console output
    train_metrics.jsonl   one line per logging window, values exactly as LeRobot printed them
    train_summary.json    exit code, wall time, first and last logged loss, peak GPU memory
    lerobot/              LeRobot's own output: checkpoints and train_config.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xvla.config import load_config, train_cli_args  # noqa: E402
from xvla.utils.logparse import parse_train_line, summarize_train_records  # noqa: E402
from xvla.utils.repro import collect_run_info, read_json, set_seed, utc_now, write_json  # noqa: E402

COUNTS = {
    "num_learnable_params": re.compile(r"num_learnable_params=(\d+)"),
    "num_total_params": re.compile(r"num_total_params=(\d+)"),
    "dataset_num_frames": re.compile(r"dataset\.num_frames=(\d+)"),
    "dataset_num_episodes": re.compile(r"dataset\.num_episodes=(\d+)"),
}


def resolve_video_backend(config: dict) -> None:
    """Record the video decoder explicitly, so the run is repeatable."""
    if config["dataset"].get("video_backend"):
        return
    from lerobot.utils.import_utils import get_safe_default_video_backend

    config["dataset"]["video_backend"] = get_safe_default_video_backend()


def build_command(config: dict, args: list[str]) -> list[str]:
    gpus = int(config["train"].get("gpus", 1))
    module = ["-m", "lerobot.scripts.lerobot_train"]
    if gpus > 1:
        return [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={gpus}", *module, *args]
    return [sys.executable, *module, *args]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", action="store_true", help="continue from runs/<run_id>/lerobot/checkpoints/last")
    opts = parser.parse_args()

    config = load_config(opts.config, opts.overrides)
    run_dir = opts.runs_dir / config["run_id"]
    lerobot_dir = run_dir / "lerobot"
    set_seed(int(config["seed"]))

    if opts.resume:
        last = lerobot_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        if not last.exists():
            raise SystemExit(f"Nothing to resume: {last} does not exist")
        config = read_json(run_dir / "run_info.json")["config"]
        lerobot_args = [f"--config_path={last}", "--resume=true"]
    else:
        if run_dir.exists():
            raise SystemExit(f"{run_dir} already exists; use a new run_id or --resume")
        resolve_video_backend(config)
        lerobot_args = train_cli_args(config, lerobot_dir)
        run_dir.mkdir(parents=True)
        info = collect_run_info(
            run_id=config["run_id"],
            stage=config["stage"],
            config=config,
            seed=int(config["seed"]),
            datasets=[
                {
                    "repo_id": config["dataset"]["repo_id"],
                    "revision": config["dataset"].get("revision"),
                    "episodes": config["dataset"].get("episodes"),
                }
            ],
            repo_dir=ROOT,
            extra={"config_file": str(opts.config), "overrides": opts.overrides, "lerobot_args": lerobot_args},
        )
        write_json(run_dir / "run_info.json", info)

    command = build_command(config, lerobot_args)
    suffix = "_resume" if opts.resume else ""
    (run_dir / f"command{suffix}.txt").write_text(shlex.join(command) + "\n")
    print(shlex.join(command), flush=True)

    log_freq = int(config["train"].get("log_freq", 200))
    first_step = 0
    metrics_path = run_dir / "train_metrics.jsonl"
    summary_path = run_dir / "train_summary.json"
    previous = read_json(summary_path) if opts.resume and summary_path.exists() else {}
    if opts.resume:
        # LeRobot restarts from the step stored in the checkpoint; drop log lines written after it.
        step_file = lerobot_dir / "checkpoints" / "last" / "training_state" / "training_step.json"
        first_step = int(read_json(step_file)["step"])
        kept = []
        if metrics_path.exists():
            kept = [line for line in metrics_path.read_text().splitlines() if line.strip()]
            kept = [line for line in kept if json.loads(line)["step"] <= first_step]
        metrics_path.write_text("".join(line + "\n" for line in kept))

    env = dict(os.environ, PYTHONUNBUFFERED="1", TQDM_DISABLE="1", TOKENIZERS_PARALLELISM="false")
    counts: dict[str, int] = {}
    records = []
    started = utc_now()
    start = time.time()
    with (
        open(run_dir / f"train{suffix}.log", "w") as log,
        open(metrics_path, "a") as metrics_file,
    ):
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, cwd=ROOT
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            for key, pattern in COUNTS.items():
                match = pattern.search(line)
                if match and key not in counts:
                    counts[key] = int(match.group(1))
            record = parse_train_line(line)
            if record is None:
                continue
            record["step"] = first_step + log_freq * (len(records) + 1)
            printed = record["step_printed"]
            if printed.isdigit() and int(printed) != record["step"]:
                record["step_mismatch"] = True
            records.append(record)
            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()
        exit_code = process.wait()
    wall_time = time.time() - start

    all_records = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    checkpoint = lerobot_dir / "checkpoints" / "last" / "pretrained_model"
    sessions = previous.get("sessions", []) + [
        {
            "started_utc": started,
            "first_step": first_step,
            "wall_time_s": wall_time,
            "exit_code": exit_code,
            "resumed": opts.resume,
        }
    ]
    summary = {
        "run_id": config["run_id"],
        "finished_utc": utc_now(),
        "exit_code": exit_code,
        "wall_time_s": sum(session["wall_time_s"] for session in sessions),
        "sessions": sessions,
        "steps_requested": config["train"].get("steps"),
        "log_freq": log_freq,
        **{key: previous[key] for key in COUNTS if key in previous},
        **counts,
        **summarize_train_records(all_records),
        "checkpoint": str(checkpoint) if checkpoint.exists() else None,
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
