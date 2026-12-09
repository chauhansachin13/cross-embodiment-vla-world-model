#!/usr/bin/env python
"""Train one experiment from a YAML config with LeRobot's training script.

Usage:
    python scripts/train.py <config> --runs-dir runs [--set train.steps=100 ...]
    python scripts/train.py <config> --runs-dir runs --resume
        continue from runs/<run_id>/lerobot/checkpoints/last
    python scripts/train.py <config> --runs-dir runs --hub-repo xvla-runs --auto-resume [--stop-at-step N]
        for notebook sessions that can end at any time (docs/notebooks.md). Every new checkpoint is
        copied to a private Hugging Face Hub repository while training goes on. The run continues
        from its latest checkpoint (found locally, or else on the Hub), starts if there is none, and
        does nothing if it has already finished. --stop-at-step N ends this session once the step-N
        checkpoint is saved and uploaded.

A config with a `task_list` (configs/tasks/) trains on the dataset episodes of exactly those tasks;
the episode list is read from the dataset's metadata at the pinned revision when the run starts.

Writes runs/<run_id>/:
    run_info.json         resolved config (with the episode list), seed, git commit, package versions,
                          dataset revision, hardware
    command.txt           the exact training command (command_s2.txt, ... in later sessions)
    train.log             full console output (train_s2.log, ... in later sessions)
    train_metrics.jsonl   one line per logging window, values exactly as LeRobot printed them
    train_summary.json    status, sessions, wall time, first and last logged loss, peak GPU memory
    hub_checkpoint.json   step and upload time of the checkpoint last copied to the Hub
    lerobot/              LeRobot's own output: checkpoints and train_config.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xvla.config import dataset_entries, is_xvla_config, load_config, train_cli_args  # noqa: E402
from xvla.data.task_lists import dataset_episode_tasks, load_task_list, select_episodes  # noqa: E402
from xvla.utils import hub  # noqa: E402
from xvla.utils.logparse import parse_train_line, summarize_train_records  # noqa: E402
from xvla.utils.repro import collect_run_info, git_info, read_json, utc_now, write_json  # noqa: E402

COUNTS = {
    "num_learnable_params": re.compile(r"num_learnable_params=(\d+)"),
    "num_total_params": re.compile(r"num_total_params=(\d+)"),
    "dataset_num_frames": re.compile(r"dataset\.num_frames=(\d+)"),
    "dataset_num_episodes": re.compile(r"dataset\.num_episodes=(\d+)"),
}
# Config values filled in when a run starts. Apart from these, a resumed run must have the config it
# started with (CLAUDE.md rule 2).
RESOLVED_AT_START = (("dataset", "episodes"), ("dataset", "video_backend"))
SHOWN_AT_END = ("status", "exit_code", "wall_time_s", "last_logged_step", "last_logged_loss", "checkpoint_step")


# ------------------------------------------------------------------ helpers (unit-tested)


def read_metrics(path: Path, up_to_step: int | None = None) -> list[dict[str, Any]]:
    """Logged records, skipping a last line cut short when a session ended and, if `up_to_step` is
    given, the records after it (a resumed run repeats the steps after its checkpoint)."""
    records = []
    if not path.exists():
        return records
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if up_to_step is None or int(record.get("step", 0)) <= up_to_step:
            records.append(record)
    return records


def config_changes(current: dict[str, Any], started: dict[str, Any]) -> list[str]:
    """Top-level config sections that differ from the config the run started with."""
    current = copy.deepcopy(current)
    for section, key in RESOLVED_AT_START:
        if key in started.get(section, {}):
            current.setdefault(section, {})[key] = started[section][key]
    if "datasets" in current and "datasets" in started and len(current["datasets"]) == len(started["datasets"]):
        for cur_ds, st_ds in zip(current["datasets"], started["datasets"], strict=True):
            for _, key in RESOLVED_AT_START:
                if key in st_ds:
                    cur_ds[key] = st_ds[key]
    return sorted(key for key in set(current) | set(started) if current.get(key) != started.get(key))


def past_sessions(previous: dict[str, Any]) -> list[dict[str, Any]]:
    """Sessions recorded so far. A session still marked current ended without writing its final
    summary (the notebook stopped or was lost); it is kept, marked lost, with the time it had
    recorded by then."""
    sessions = list(previous.get("sessions", []))
    lost = previous.get("current_session")
    if lost:
        sessions.append({**lost, "status": "lost", "exit_code": None, "wall_time_s": lost.get("elapsed_s")})
    return sessions


def check_stop_step(stop_at: int | None, train: dict[str, Any]) -> None:
    if stop_at is None:
        return
    save_freq = train.get("save_freq")
    if train.get("save_checkpoint") is False or not save_freq:
        raise SystemExit("--stop-at-step needs checkpoints: set train.save_freq")
    if not 0 < stop_at < int(train["steps"]) or stop_at % int(save_freq):
        raise SystemExit("--stop-at-step must be a multiple of save_freq, before the last step")


def uploaded_step(run_dir: Path) -> int | None:
    path = run_dir / "hub_checkpoint.json"
    return read_json(path).get("step") if path.exists() else None


# ------------------------------------------------------------------ run setup


def resolve_video_backend(config: dict) -> None:
    """Record the video decoder explicitly, so the run is repeatable."""
    entries = dataset_entries(config)
    if all(entry.get("video_backend") for entry in entries):
        return
    from lerobot.utils.import_utils import get_safe_default_video_backend

    default_backend = get_safe_default_video_backend()
    for entry in entries:
        if not entry.get("video_backend"):
            entry["video_backend"] = default_backend


def _resolve_one_task_list(entry: dict[str, Any], task_list_path: str) -> dict[str, Any]:
    if entry.get("episodes") is not None:
        raise SystemExit("A config with a task_list must not also set dataset.episodes")
    task_list = load_task_list(task_list_path)
    if entry.get("root"):
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(entry["repo_id"], root=entry["root"], revision=entry.get("revision"))
        episode_tasks = {
            int(ep): [str(t) for t in tasks]
            for ep, tasks in zip(meta.episodes["episode_index"], meta.episodes["tasks"], strict=True)
        }
    else:
        episode_tasks = dataset_episode_tasks(entry["repo_id"], entry.get("revision"))
    selected = select_episodes(episode_tasks, task_list)
    entry["episodes"] = selected["episodes"]
    return {
        "path": task_list_path,
        "benchmark": task_list["benchmark"],
        "n_tasks": len(task_list["tasks"]),
        "n_episodes": len(selected["episodes"]),
        "episodes_per_task": selected["episodes_per_task"],
    }


def resolve_task_list(config: dict) -> dict[str, Any] | list[dict[str, Any]] | None:
    """With a task list, train on the dataset episodes of exactly its tasks (CLAUDE.md rule 3)."""
    if config.get("task_list") and "dataset" in config:
        return _resolve_one_task_list(config["dataset"], config["task_list"])
    if "datasets" in config:
        resolved = []
        for entry in config["datasets"]:
            if entry.get("task_list") and entry.get("episodes") is None and not entry.get("use_all_episodes"):
                resolved.append(_resolve_one_task_list(entry, entry["task_list"]))
        return resolved or None
    return None


def build_command(config: dict, args: list[str]) -> list[str]:
    if is_xvla_config(config):
        return [sys.executable, str(ROOT / "scripts" / "train_xvla.py"), *args]
    gpus = int(config["train"].get("gpus", 1))
    module = ["-m", "lerobot.scripts.lerobot_train"]
    if gpus > 1:
        return [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={gpus}", *module, *args]
    return [sys.executable, *module, *args]


def say(message: str) -> None:
    print(f"[train] {message}", flush=True)


def set_aside(run_dir: Path) -> None:
    """Move an earlier attempt that never saved a checkpoint out of the way, keeping its files."""
    dest = run_dir.parent / ".attempts" / f"{run_dir.name}-{utc_now().replace(':', '')}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    run_dir.rename(dest)
    say(f"an earlier attempt without a checkpoint was moved to {dest}")


def connect_hub(name: str) -> str:
    if not hub.have_token():
        raise SystemExit("--hub-repo needs a Hugging Face write token in HF_TOKEN (see docs/notebooks.md)")
    repo_id = hub.resolve_repo_id(name)
    hub.ensure_repo(repo_id)
    print(f"[hub] checkpoints and logs go to the private model repository {repo_id}", flush=True)
    return repo_id


def known_status(run_dir: Path, repo_id: str | None) -> str | None:
    local = run_dir / "train_summary.json"
    if local.exists():
        return read_json(local).get("status")
    if repo_id:
        return (hub.read_remote_json(repo_id, f"{run_dir.name}/train_summary.json") or {}).get("status")
    return None


def fetch_from_hub(repo_id: str, run_dir: Path) -> None:
    """Download the run's latest checkpoint and logs from the Hub, if it has any."""
    step_file = f"{run_dir.name}/lerobot/checkpoints/{hub.LAST}/training_state/training_step.json"
    if step_file not in hub.remote_files(repo_id, f"{run_dir.name}/lerobot/"):
        return
    if run_dir.exists():
        set_aside(run_dir)
    print(f"[hub] downloading the latest checkpoint of {run_dir.name}", flush=True)
    hub.download_run(repo_id, run_dir.name, run_dir.parent)
    hub.restore_last_link(run_dir / "lerobot")


def upload_logs(repo_id: str, run_dir: Path) -> bool:
    return hub.retry(lambda: hub.upload_logs(repo_id, run_dir), what="log upload")


def decide_start(opts: argparse.Namespace, run_dir: Path, repo_id: str | None) -> bool | None:
    """True to resume from the latest checkpoint, False to start at step 0, None if already finished."""
    lerobot_dir = run_dir / "lerobot"
    if not opts.auto_resume:
        if opts.resume and hub.latest_checkpoint(lerobot_dir) is None:
            raise SystemExit(f"Nothing to resume: {lerobot_dir}/checkpoints/last does not exist")
        if not opts.resume and run_dir.exists():
            raise SystemExit(f"{run_dir} already exists; use a new run_id, --resume or --auto-resume")
        return opts.resume
    if known_status(run_dir, repo_id) == "finished":
        return None
    if hub.latest_checkpoint(lerobot_dir) is None and repo_id:
        fetch_from_hub(repo_id, run_dir)
    if hub.latest_checkpoint(lerobot_dir) is not None:
        return True
    if run_dir.exists():
        set_aside(run_dir)
    return False


def end_process(process: subprocess.Popen, grace_s: float = 60.0) -> None:
    """Stop LeRobot and its data-loading workers (they share its process group)."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=grace_s)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)


class StopAtStep(threading.Thread):
    """Ends the training process as soon as the checkpoint of a given step is complete."""

    def __init__(self, lerobot_dir: Path, step: int, process: subprocess.Popen, poll_s: float = 2.0) -> None:
        super().__init__(daemon=True, name="stop-at-step")
        self.lerobot_dir = lerobot_dir
        self.step = step
        self.process = process
        self.poll_s = poll_s
        self.stopped = False
        self.done = threading.Event()

    def run(self) -> None:
        while not self.done.wait(self.poll_s):
            found = hub.latest_checkpoint(self.lerobot_dir)
            if found is not None and found[0] >= self.step:
                self.stopped = True
                say(f"the step-{found[0]} checkpoint is saved; ending this session as asked")
                end_process(self.process)
                return


# ------------------------------------------------------------------ main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", action="store_true", help="continue from the local last checkpoint")
    parser.add_argument("--auto-resume", action="store_true", help="continue, start or skip, as the run needs")
    parser.add_argument("--hub-repo", help="private Hub model repository for checkpoints and logs")
    parser.add_argument("--stop-at-step", type=int, help="end this session after this step's checkpoint")
    opts = parser.parse_args()

    config = load_config(opts.config, opts.overrides)
    run_id = config["run_id"]
    run_dir = opts.runs_dir / run_id
    lerobot_dir = run_dir / "lerobot"
    steps = int(config["train"]["steps"])
    log_freq = int(config["train"].get("log_freq", 200))
    check_stop_step(opts.stop_at_step, config["train"])
    repo_id = connect_hub(opts.hub_repo) if opts.hub_repo else None

    resume = decide_start(opts, run_dir, repo_id)
    if resume is None:
        say(f"{run_id} has already finished its {steps} steps; nothing to do")
        if repo_id and (run_dir / "train_summary.json").exists() and not upload_logs(repo_id, run_dir):
            return 3
        return 0

    first_step = 0
    previous: dict[str, Any] = {}
    summary_path = run_dir / "train_summary.json"
    resolved_cfg_path = run_dir / "resolved_config.json"
    if resume:
        first_step = hub.latest_checkpoint(lerobot_dir)[0]
        if opts.stop_at_step is not None and first_step >= opts.stop_at_step:
            say(f"{run_id} is already at step {first_step}; nothing to do before the stop")
            uploader = hub.CheckpointUploader(repo_id, run_dir, uploaded_step=uploaded_step(run_dir))
            return 0 if not repo_id or uploader.upload_new() else 3
        started_config = read_json(run_dir / "run_info.json")["config"]
        changed = config_changes(config, started_config)
        if changed:
            raise SystemExit(
                f"The config of {run_id} changed since the run started (sections {changed}). "
                "Resume with the config it started with, or start a new run_id."
            )
        config = started_config
        if is_xvla_config(config):
            write_json(resolved_cfg_path, config)
            lerobot_args = ["--config", str(resolved_cfg_path), "--output-dir", str(lerobot_dir), "--resume"]
        else:
            last = lerobot_dir / "checkpoints" / hub.LAST / "pretrained_model" / "train_config.json"
            lerobot_args = [f"--config_path={last}", "--resume=true"]
        previous = read_json(summary_path) if summary_path.exists() else {}
        say(f"resuming {run_id} from its step-{first_step} checkpoint")
    else:
        resolve_video_backend(config)
        task_list = resolve_task_list(config)
        run_dir.mkdir(parents=True)
        if is_xvla_config(config):
            write_json(resolved_cfg_path, config)
            lerobot_args = ["--config", str(resolved_cfg_path), "--output-dir", str(lerobot_dir)]
        else:
            lerobot_args = train_cli_args(config, lerobot_dir)
        info = collect_run_info(
            run_id=run_id,
            stage=config["stage"],
            config=config,
            seed=int(config["seed"]),
            datasets=[
                {
                    "repo_id": entry["repo_id"],
                    "revision": entry.get("revision"),
                    "episodes": entry.get("episodes"),
                    **({"robot": entry["robot"]} if "robot" in entry else {}),
                    **({"source_weight": entry["source_weight"]} if "source_weight" in entry else {}),
                }
                for entry in dataset_entries(config)
            ],
            repo_dir=ROOT,
            extra={
                "config_file": str(opts.config),
                "overrides": opts.overrides,
                "task_list": task_list,
                "hub_repo": opts.hub_repo,
                "lerobot_args": lerobot_args,
            },
        )
        write_json(run_dir / "run_info.json", info)

    sessions = past_sessions(previous)
    session_no = len(sessions) + 1
    suffix = "" if session_no == 1 else f"_s{session_no}"
    command = build_command(config, lerobot_args)
    (run_dir / f"command{suffix}.txt").write_text(shlex.join(command) + "\n")
    print(shlex.join(command), flush=True)

    metrics_path = run_dir / "train_metrics.jsonl"
    kept = read_metrics(metrics_path, up_to_step=first_step)
    metrics_path.write_text("".join(json.dumps(record) + "\n" for record in kept))

    counts: dict[str, int] = {key: previous[key] for key in COUNTS if key in previous}
    current: dict[str, Any] = {
        "session": session_no,
        "started_utc": utc_now(),
        "first_step": first_step,
        "elapsed_s": 0.0,
        "git": git_info(ROOT),
    }
    base = {"run_id": run_id, "steps_requested": steps, "log_freq": log_freq, "hub_repo": opts.hub_repo}

    def save_summary(extra: dict[str, Any]) -> dict[str, Any]:
        summary = {**base, **extra, **counts, **summarize_train_records(read_metrics(metrics_path))}
        write_json(summary_path, summary)
        return summary

    save_summary({"status": "running", "sessions": sessions, "current_session": current})

    env = dict(os.environ, PYTHONUNBUFFERED="1", TQDM_DISABLE="1", TOKENIZERS_PARALLELISM="false")
    start = time.time()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        env=env,
        cwd=ROOT,
        start_new_session=True,  # its own process group, so stopping it also stops its data workers
    )
    uploader = None
    if repo_id:
        uploader = hub.CheckpointUploader(repo_id, run_dir, uploaded_step=uploaded_step(run_dir))
        uploader.start()
    stopper = None
    if opts.stop_at_step:
        stopper = StopAtStep(lerobot_dir, opts.stop_at_step, process)
        stopper.start()

    session_records = 0
    interrupted = False
    try:
        with open(run_dir / f"train{suffix}.log", "w") as log, open(metrics_path, "a") as metrics_file:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                if not interrupted:
                    try:
                        print(line, end="", flush=True)
                    except OSError:  # a broken pipe: the notebook cell running this script was stopped
                        interrupted = True
                        sys.stdout = open(os.devnull, "w")  # noqa: SIM115
                        end_process(process)
                for key, pattern in COUNTS.items():
                    match = pattern.search(line)
                    if match and key not in counts:
                        counts[key] = int(match.group(1))
                record = parse_train_line(line)
                if record is None:
                    continue
                session_records += 1
                record["step"] = first_step + log_freq * session_records
                printed = record["step_printed"]
                if printed.isdigit() and int(printed) != record["step"]:
                    record["step_mismatch"] = True
                metrics_file.write(json.dumps(record) + "\n")
                metrics_file.flush()
                current.update(elapsed_s=round(time.time() - start, 1), last_logged_step=record["step"])
                save_summary({"status": "running", "sessions": sessions, "current_session": current})
    except KeyboardInterrupt:
        interrupted = True
        end_process(process)
    exit_code = process.wait()
    wall_time = time.time() - start
    if stopper:
        stopper.done.set()
    if uploader:
        print("[hub] making sure the latest checkpoint is on the Hub", flush=True)
        uploader.stop()
        uploader.join()

    if stopper and stopper.stopped:
        status = "stopped"
    elif interrupted:
        status = "interrupted"
    elif exit_code == 0:
        status = "finished"
    else:
        status = "failed"
    found = hub.latest_checkpoint(lerobot_dir)
    current.update(elapsed_s=round(wall_time, 1), wall_time_s=wall_time, exit_code=exit_code, status=status)
    sessions.append(current)
    summary = save_summary(
        {
            "status": status,
            "finished_utc": utc_now(),
            "exit_code": exit_code,
            "wall_time_s": sum(session.get("wall_time_s") or 0.0 for session in sessions),
            "sessions": sessions,
            "checkpoint_step": found[0] if found else None,
            "hub_checkpoint_step": uploader.uploaded_step if uploader else None,
            "hub_upload_failures": uploader.failures if uploader else None,
        }
    )
    print(json.dumps({key: summary.get(key) for key in SHOWN_AT_END}, indent=2), flush=True)

    if repo_id:
        logs_ok = upload_logs(repo_id, run_dir)
        if not logs_ok or (found and uploader and uploader.uploaded_step != found[0]):
            print("[hub] the Hub copy is incomplete; run the same cell again before this session ends", flush=True)
            return 3
    if status in ("finished", "stopped"):
        return 0
    if status == "interrupted":
        return 130
    return exit_code if exit_code > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
