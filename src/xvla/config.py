"""Experiment configs: one YAML file per run, turned into LeRobot command-line arguments.

A config looks like this (see configs/stage0/smoke_libero.yaml):

    run_id: stage0_smoke_libero
    stage: 0
    seed: 1000
    dataset: {repo_id: lerobot/libero, revision: <sha>, episodes: [0, 1]}   -> --dataset.*
    policy:  {type: smolvla, load_vlm_weights: true, device: cuda}           -> --policy.*
    train:   {steps: 200, batch_size: 8, gpus: 1}                            -> top-level flags
    eval:    {env: {type: libero, task: libero_object}, n_episodes: 1}      -> used by scripts/eval.py

From Stage 1 a config names a fixed task list instead of episodes and evaluation tasks:

    task_list: configs/tasks/libero_object.yaml   -> training episodes (resolved by scripts/train.py)
                                                     and evaluation tasks (eval_env below)
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATASETS_FILE = ROOT / "configs" / "datasets.yaml"

# Keys of the `train` section that this repo uses itself and does not pass to LeRobot.
WRAPPER_TRAIN_KEYS = ("gpus",)
# Config keys whose mapping is passed to LeRobot as one value: rename maps and the policy's
# input and output features.
WHOLE_VALUE_SUFFIXES = ("_map", "_features")


def load_yaml(path: str | Path) -> Any:
    return yaml.safe_load(Path(path).read_text())


def apply_overrides(config: dict[str, Any], overrides: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    """Apply `key.sub=value` overrides; values are parsed as YAML (so `[0,1]`, `true`, `3e-4` work)."""
    config = copy.deepcopy(config)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot set {key!r}: {part!r} is not a mapping")
        node[parts[-1]] = yaml.safe_load(raw)
    return config


def load_config(path: str | Path, overrides: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    config = apply_overrides(load_yaml(path), overrides)
    for key in ("run_id", "stage", "seed", "policy", "train"):
        if key not in config:
            raise ValueError(f"{path}: missing required key {key!r}")
    if "dataset" not in config and "datasets" not in config:
        raise ValueError(f"{path}: missing required key 'dataset' or 'datasets'")
    return config


def is_xvla_config(config: dict[str, Any]) -> bool:
    """True when a run needs `scripts/train_xvla.py` / `xvla.eval.rollout` (Stages 2–4)."""
    wm = config.get("world_model") or {}
    return bool(
        config.get("cross_embodiment")
        or config.get("datasets")
        or wm.get("enabled")
        or config.get("fine_tuning")
    )


def dataset_entries(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every dataset spec in an experiment config (single-robot or cross-embodiment)."""
    if "datasets" in config:
        return list(config["datasets"])
    return [config["dataset"]]


def cli_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list | dict):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def to_cli_args(mapping: dict[str, Any], prefix: str = "") -> list[str]:
    """{"a": {"b": 1}} -> ["--a.b=1"]. None values are left out (LeRobot keeps its default).

    A mapping under a key in WHOLE_VALUE_SUFFIXES stays one JSON value (LeRobot reads it as YAML),
    because its own keys contain dots, e.g. --policy.input_features={"observation.state": ...}.
    """
    args: list[str] = []
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else key
        if value is None:
            continue
        if isinstance(value, dict) and not key.endswith(WHOLE_VALUE_SUFFIXES):
            args += to_cli_args(value, name)
        else:
            args.append(f"--{name}={cli_value(value)}")
    return args


def train_cli_args(config: dict[str, Any], output_dir: str | Path) -> list[str]:
    """LeRobot `lerobot-train` arguments for one experiment config."""
    train = {k: v for k, v in config["train"].items() if k not in WRAPPER_TRAIN_KEYS}
    args = to_cli_args({"dataset": config["dataset"], "policy": config["policy"]})
    args += to_cli_args(train)
    args += [f"--seed={config['seed']}", f"--output_dir={output_dir}", f"--job_name={config['run_id']}"]
    return args


def eval_env(config: dict[str, Any]) -> dict[str, Any]:
    """The `env` options of an evaluation. With a `task_list`, its tasks are the evaluation tasks, and
    the config's own `eval.env` may add options (e.g. episode length) but not name other tasks."""
    env = dict(config["eval"].get("env", {}))
    if config.get("task_list"):
        from xvla.data.task_lists import eval_env as task_list_env
        from xvla.data.task_lists import load_task_list

        listed = task_list_env(load_task_list(config["task_list"]))
        clashes = sorted(key for key in listed if key in env and env[key] != listed[key])
        if clashes:
            raise ValueError(f"eval.env sets {clashes}, which the task list {config['task_list']} decides")
        env.update(listed)
    return env


def eval_cli_args(config: dict[str, Any], policy_path: str | Path, output_dir: str | Path) -> list[str]:
    """LeRobot `lerobot-eval` arguments for the `eval` section of an experiment config."""
    ev = config["eval"]
    args = [f"--policy.path={policy_path}"]
    policy_overrides = dict(ev.get("policy", {}))
    if "device" in config["policy"]:
        policy_overrides.setdefault("device", config["policy"]["device"])
    args += to_cli_args({"policy": policy_overrides, "env": eval_env(config)})
    args += to_cli_args(
        {
            "eval": {
                "n_episodes": ev.get("n_episodes"),
                "batch_size": ev.get("batch_size"),
                "use_async_envs": ev.get("use_async_envs"),
                "max_episode_steps": ev.get("max_episode_steps"),
            }
        }
    )
    args += [f"--seed={ev.get('seed', config['seed'])}", f"--output_dir={output_dir}"]
    return args


def pinned_datasets(path: str | Path = DATASETS_FILE) -> dict[str, dict[str, str]]:
    """The dataset revisions every experiment must use (configs/datasets.yaml)."""
    return load_yaml(path)
