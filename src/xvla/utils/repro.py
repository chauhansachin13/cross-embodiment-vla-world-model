"""Seeds and run records, so every run can be traced and repeated (CLAUDE.md rule 2)."""

from __future__ import annotations

import datetime as dt
import importlib.metadata as metadata
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

TRACKED_PACKAGES = ("lerobot", "torch", "torchvision", "transformers", "accelerate", "metaworld", "hf-libero")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and every GPU)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_info(repo_dir: str | Path = ".") -> dict[str, Any]:
    """Commit, branch and whether tracked files have uncommitted changes."""

    def run(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=repo_dir, capture_output=True, text=True, check=True)
        return result.stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "branch": None, "dirty": None}


def package_info(name: str) -> dict[str, Any]:
    """Installed version of a package and, for a git install, the exact commit."""
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return {"version": None}
    info: dict[str, Any] = {"version": dist.version}
    direct_url = dist.read_text("direct_url.json")
    if direct_url:
        data = json.loads(direct_url)
        info["url"] = data.get("url")
        vcs = data.get("vcs_info") or {}
        if vcs:
            info["commit"] = vcs.get("commit_id")
    return info


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch
    except ImportError:
        return info
    info["torch"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    mps = getattr(torch.backends, "mps", None)
    info["mps_available"] = bool(mps is not None and mps.is_available())
    return info


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_run_info(
    *,
    run_id: str,
    stage: int | str,
    config: dict[str, Any],
    seed: int,
    datasets: list[dict[str, Any]],
    repo_dir: str | Path = ".",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything needed to trace a run: config, seed, code commit, package versions, data revisions."""
    return {
        "run_id": run_id,
        "stage": stage,
        "created_utc": utc_now(),
        "seed": seed,
        "config": config,
        "datasets": datasets,
        "git": git_info(repo_dir),
        "packages": {name: package_info(name) for name in TRACKED_PACKAGES},
        "hardware": hardware_info(),
        **(extra or {}),
    }


def write_json(path: str | Path, obj: Any) -> Path:
    """Write JSON atomically (temporary file, then rename), so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())
