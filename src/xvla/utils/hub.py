"""Keep runs in a private Hugging Face Hub model repository, so a run can continue in a new notebook
session (a free Colab or Kaggle session can end at any time, and its disk is wiped).

The repository mirrors the local runs folder:

    <run_id>/run_info.json, train_summary.json, train_metrics.jsonl, command*.txt, train*.log, ...
    <run_id>/lerobot/checkpoints/last/{pretrained_model,training_state}/   the latest checkpoint only
    <run_id>/eval/<name>/                                                  evaluation results (no videos)

Only the latest checkpoint is kept: each upload replaces the previous one, and the repository's
history is squashed afterwards so old checkpoints do not pile up in storage. (LeRobot's own
`--save_checkpoint_to_hub` keeps every checkpoint and pauses training while it uploads; this
uploader runs beside training instead.)

The token comes from the HF_TOKEN environment variable (a notebook secret). It is never printed,
logged or written to a file. Functions that talk to the Hub import huggingface_hub lazily, so the
pure helpers here can be unit-tested without it.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from xvla.utils.repro import read_json, utc_now, write_json

DEFAULT_REPO = "xvla-runs"
RUN_LOG_FILES = (
    "run_info.json",
    "train_summary.json",
    "train_metrics.jsonl",
    "command*.txt",
    "train*.log",
    "hub_checkpoint.json",
)
EVAL_SKIP = ("*.mp4", "*.tmp")
LAST = "last"
MISSING_ERRORS = ("RepositoryNotFoundError", "RevisionNotFoundError", "EntryNotFoundError")


# ------------------------------------------------------------------ pure helpers (unit-tested)


def step_identifier(step: int, total_steps: int) -> str:
    """LeRobot's checkpoint folder name for a step (common/train_utils.py: at least 6 digits)."""
    return f"{step:0{max(6, len(str(total_steps)))}d}"


def latest_checkpoint(lerobot_dir: Path) -> tuple[int, Path] | None:
    """(step, folder) of the checkpoint LeRobot's `last` link points to, once that checkpoint is complete.

    LeRobot moves the link only after a checkpoint is fully written, so a checkpoint found through the
    link can be uploaded while training continues into the next one.
    """
    last = Path(lerobot_dir) / "checkpoints" / LAST
    try:
        target = last.resolve(strict=True)
    except (FileNotFoundError, RuntimeError):
        return None
    step_file = target / "training_state" / "training_step.json"
    if not step_file.is_file():
        return None
    try:
        return int(read_json(step_file)["step"]), target
    except (ValueError, KeyError):
        return None


def restore_last_link(lerobot_dir: Path) -> int | None:
    """Turn a downloaded `checkpoints/last` folder back into LeRobot's layout and return its step.

    The Hub keeps the checkpoint as a plain `last` folder, but LeRobot expects `checkpoints/<step>` with
    a `last` symlink (it replaces the link at its next save). The checkpoint's train_config.json also
    records the output folder of the session that saved it; it is pointed at this session's folder.
    """
    checkpoints = Path(lerobot_dir) / "checkpoints"
    last = checkpoints / LAST
    if last.is_symlink():
        found = latest_checkpoint(lerobot_dir)
        return found[0] if found else None
    if not last.is_dir():
        return None
    step = int(read_json(last / "training_state" / "training_step.json")["step"])
    config_path = last / "pretrained_model" / "train_config.json"
    train_config = read_json(config_path)
    target = checkpoints / step_identifier(step, int(train_config.get("steps") or step))
    if target.exists():
        shutil.rmtree(target)
    last.rename(target)
    last.symlink_to(target.name)
    train_config["output_dir"] = str(Path(lerobot_dir))
    write_json(target / "pretrained_model" / "train_config.json", train_config)
    return step


def prune_older_checkpoints(lerobot_dir: Path, keep_step: int) -> list[str]:
    """Delete local checkpoint folders of steps before `keep_step` and return their names.

    Used once `keep_step` is safely on the Hub, so a long run does not fill the notebook's disk
    (each SmolVLA checkpoint is about 1.3 GB). Folders of later steps are never touched: LeRobot
    may be writing one.
    """
    checkpoints = Path(lerobot_dir) / "checkpoints"
    removed = []
    for folder in sorted(checkpoints.glob("*")):
        is_step_folder = folder.is_dir() and not folder.is_symlink() and folder.name.isdigit()
        if is_step_folder and int(folder.name) < keep_step:
            shutil.rmtree(folder)
            removed.append(folder.name)
    return removed


# ------------------------------------------------------------------ Hub access (needs huggingface_hub)


def have_token() -> bool:
    return bool(os.environ.get("HF_TOKEN"))


def _is_missing(err: Exception) -> bool:
    return type(err).__name__ in MISSING_ERRORS


def resolve_repo_id(name: str) -> str:
    """`name` or `user/name`; a bare name is placed in the token owner's namespace."""
    if "/" in name:
        return name
    from huggingface_hub import HfApi

    return f"{HfApi().whoami()['name']}/{name}"


def ensure_repo(repo_id: str) -> None:
    """Create the private model repository if it does not exist yet."""
    from huggingface_hub import create_repo

    create_repo(repo_id, repo_type="model", private=True, exist_ok=True)


def remote_files(repo_id: str, prefix: str) -> list[str]:
    from huggingface_hub import HfApi

    try:
        files = HfApi().list_repo_files(repo_id, repo_type="model")
    except Exception as err:  # noqa: BLE001 - a missing repository simply has no files
        if _is_missing(err):
            return []
        raise
    return [path for path in files if path.startswith(prefix)]


def read_remote_json(repo_id: str, path_in_repo: str) -> Any:
    """A JSON file of the repository, or None if the repository or the file does not exist."""
    from huggingface_hub import hf_hub_download

    try:
        local = hf_hub_download(repo_id, path_in_repo, repo_type="model")
    except Exception as err:  # noqa: BLE001
        if _is_missing(err):
            return None
        raise
    return json.loads(Path(local).read_text())


def upload_logs(repo_id: str, run_dir: Path) -> None:
    from huggingface_hub import HfApi

    run_dir = Path(run_dir)
    HfApi().upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=run_dir,
        path_in_repo=run_dir.name,
        allow_patterns=list(RUN_LOG_FILES),
        commit_message=f"{run_dir.name}: logs",
    )


def upload_checkpoint(repo_id: str, run_dir: Path, checkpoint_dir: Path, step: int) -> dict[str, Any]:
    """Make `checkpoint_dir` the run's `last` checkpoint on the Hub, then upload the run's logs."""
    from huggingface_hub import HfApi

    api = HfApi()
    run_dir = Path(run_dir)
    started = time.time()
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=checkpoint_dir,
        path_in_repo=f"{run_dir.name}/lerobot/checkpoints/{LAST}",
        delete_patterns="*",
        commit_message=f"{run_dir.name}: checkpoint at step {step}",
    )
    record = {"step": step, "uploaded_utc": utc_now(), "upload_s": round(time.time() - started, 1)}
    try:
        api.super_squash_history(repo_id=repo_id, repo_type="model")
        record["history_squashed"] = True
    except Exception as err:  # noqa: BLE001 - squashing only saves storage; the upload itself succeeded
        record["history_squashed"] = False
        record["squash_error"] = type(err).__name__
    write_json(run_dir / "hub_checkpoint.json", record)
    upload_logs(repo_id, run_dir)
    return record


def download_run(repo_id: str, run_id: str, runs_dir: Path, checkpoint: bool = True) -> list[str]:
    """Download one run (its logs, evaluation results and, if asked, its latest checkpoint)."""
    from huggingface_hub import snapshot_download

    files = remote_files(repo_id, f"{run_id}/")
    if not files:
        return []
    patterns = [f"{run_id}/{name}" for name in RUN_LOG_FILES] + [f"{run_id}/eval/*"]
    if checkpoint:
        patterns.append(f"{run_id}/lerobot/*")
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=runs_dir,
        allow_patterns=patterns,
        ignore_patterns=list(EVAL_SKIP),
    )
    return files


def download_logs(repo_id: str, runs_dir: Path, prefix: str) -> list[str]:
    """Download the logs and evaluation results (never checkpoints) of the runs whose id starts with
    `prefix`; return the run ids."""
    from huggingface_hub import snapshot_download

    runs = sorted({path.split("/", 1)[0] for path in remote_files(repo_id, prefix) if "/" in path})
    if runs:
        patterns = [f"{run}/{name}" for run in runs for name in RUN_LOG_FILES]
        patterns += [f"{run}/eval/*" for run in runs]
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=runs_dir,
            allow_patterns=patterns,
            ignore_patterns=list(EVAL_SKIP),
        )
    return runs


def upload_eval(repo_id: str, run_dir: Path, eval_dir: Path) -> None:
    from huggingface_hub import HfApi

    HfApi().upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=eval_dir,
        path_in_repo=f"{Path(run_dir).name}/eval/{Path(eval_dir).name}",
        ignore_patterns=list(EVAL_SKIP),
        commit_message=f"{Path(run_dir).name}: evaluation {Path(eval_dir).name}",
    )


def retry(action, attempts: int = 3, wait_s: float = 15.0, what: str = "upload") -> bool:
    """Run `action` up to `attempts` times; print each failure; return whether it succeeded."""
    for attempt in range(1, attempts + 1):
        try:
            action()
            return True
        except Exception:  # noqa: BLE001
            print(f"[hub] {what} failed (attempt {attempt} of {attempts}):", flush=True)
            print(traceback.format_exc(), flush=True)
            if attempt < attempts:
                time.sleep(wait_s)
    return False


class CheckpointUploader(threading.Thread):
    """Uploads each new checkpoint of a running training job, in the background.

    It polls LeRobot's `last` link. An upload failure is printed and retried at the next poll, so a
    network problem never stops training. After each upload, older local checkpoints are deleted
    (the Hub keeps only the latest one anyway). When stopped, it uploads the final checkpoint, with
    a few retries.
    """

    def __init__(
        self,
        repo_id: str,
        run_dir: Path,
        poll_s: float = 20.0,
        uploaded_step: int | None = None,
        prune_local: bool = True,
        final_attempts: int = 3,
    ) -> None:
        super().__init__(daemon=True, name="checkpoint-uploader")
        self.repo_id = repo_id
        self.run_dir = Path(run_dir)
        self.poll_s = poll_s
        self.uploaded_step = uploaded_step
        self.prune_local = prune_local
        self.final_attempts = final_attempts
        self.records: list[dict[str, Any]] = []
        self.failures = 0
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.wait(self.poll_s):
            self.upload_new()
        for attempt in range(self.final_attempts):
            if self.upload_new():
                return
            time.sleep(10.0 * (attempt + 1))

    def upload_new(self) -> bool:
        """Upload the latest local checkpoint if the Hub does not have it yet; False if that failed."""
        lerobot_dir = self.run_dir / "lerobot"
        found = latest_checkpoint(lerobot_dir)
        if found is None or found[0] == self.uploaded_step:
            return True
        step, folder = found
        try:
            record = upload_checkpoint(self.repo_id, self.run_dir, folder, step)
        except Exception:  # noqa: BLE001 - keep training; retry at the next poll
            self.failures += 1
            print(f"[hub] upload of the step-{step} checkpoint failed, will retry:", flush=True)
            print(traceback.format_exc(), flush=True)
            return False
        self.uploaded_step = step
        self.records.append(record)
        print(f"[hub] checkpoint at step {step} uploaded in {record['upload_s']} s", flush=True)
        if self.prune_local:
            removed = prune_older_checkpoints(lerobot_dir, step)
            if removed:
                kept = f"the Hub has step {step}"
                print(f"[hub] deleted local checkpoints {', '.join(removed)} ({kept})", flush=True)
        return True
