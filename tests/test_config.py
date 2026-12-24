"""CPU-only tests for experiment configs and the LeRobot arguments built from them."""

from pathlib import Path

import pytest

from xvla import config as xc
from xvla.models.embodiment import STRATEGIES
from xvla.models.tuning import FineTuningConfig

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_CONFIGS = sorted(
    path
    for path in (ROOT / "configs").rglob("*.yaml")
    if path.name != "datasets.yaml" and "tasks" not in path.relative_to(ROOT / "configs").parts
)


def test_overrides_parse_yaml_values_and_do_not_touch_the_input():
    config = {"train": {"steps": 10}}
    out = xc.apply_overrides(config, ["train.steps=20", "dataset.episodes=[0, 1]", "policy.load_vlm_weights=false"])
    assert out["train"]["steps"] == 20
    assert out["dataset"]["episodes"] == [0, 1]
    assert out["policy"]["load_vlm_weights"] is False
    assert config == {"train": {"steps": 10}}
    with pytest.raises(ValueError):
        xc.apply_overrides(config, ["no-equals-sign"])


def test_cli_args_format():
    args = xc.to_cli_args(
        {
            "dataset": {"repo_id": "x", "episodes": [0, 1], "skipped": None},
            "policy": {
                "load_vlm_weights": True,
                "input_features": {"observation.state": {"type": "STATE", "shape": [4]}},
            },
            "rename_map": {"a": "b"},
        }
    )
    assert args == [
        "--dataset.repo_id=x",
        "--dataset.episodes=[0,1]",
        "--policy.load_vlm_weights=true",
        '--policy.input_features={"observation.state":{"type":"STATE","shape":[4]}}',
        '--rename_map={"a":"b"}',
    ]


def _uses_metaworld(config: dict) -> bool:
    return any("metaworld" in str(entry.get("repo_id", "")) for entry in xc.dataset_entries(config))


METAWORLD_CONFIGS = [path for path in EXPERIMENT_CONFIGS if _uses_metaworld(xc.load_yaml(path))]


def test_there_are_metaworld_configs():
    assert METAWORLD_CONFIGS


@pytest.mark.parametrize("path", METAWORLD_CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_metaworld_policies_see_only_the_camera_and_robot_state(path):
    """The Meta-World dataset also stores 39 numbers of simulator object state that the simulator does
    not return at evaluation time. Stage 0 found that a policy trained with them cannot be evaluated,
    so every Meta-World config must list its inputs and leave that state out."""
    config = xc.load_config(path)
    inputs = config["policy"].get("input_features")
    assert inputs, "list policy.input_features, or LeRobot feeds every dataset feature to the policy"
    assert "observation.environment_state" not in inputs
    assert {feature["type"] for feature in inputs.values()} <= {"VISUAL", "STATE"}
    if "dataset" in config:
        args = xc.train_cli_args(config, "out")
        assert [arg for arg in args if arg.startswith("--policy.input_features=")] == [
            "--policy.input_features=" + xc.cli_value(inputs)
        ]
        assert not any(arg.startswith("--policy.input_features.") for arg in args)


def test_there_are_experiment_configs():
    assert EXPERIMENT_CONFIGS


@pytest.mark.parametrize("path", EXPERIMENT_CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_experiment_configs_use_the_pinned_dataset_revisions(path):
    config = xc.load_config(path)
    pinned = {entry["repo_id"]: entry["revision"] for entry in xc.pinned_datasets().values()}
    for entry in xc.dataset_entries(config):
        if entry.get("local_generated"):
            assert entry.get("root")
            continue
        assert entry["repo_id"] in pinned
        assert entry["revision"] == pinned[entry["repo_id"]]
    assert config["run_id"] == path.stem or config["run_id"].endswith(path.stem)


STAGE2_AND_3_CONFIGS = [
    path
    for path in EXPERIMENT_CONFIGS
    if xc.load_yaml(path).get("stage") in (2, 3, 4)
]


@pytest.mark.parametrize("path", STAGE2_AND_3_CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_stage2_and_stage3_configs_validate(path):
    config = xc.load_config(path)
    assert xc.is_xvla_config(config)
    if config["stage"] == 2:
        wm = config["world_model"]
        assert wm["enabled"] is True
        assert wm["horizon_steps"] > 0
        assert wm["loss_weight"] >= 0.0
    if config["stage"] == 3:
        ce = config["cross_embodiment"]
        assert ce["strategy"] in STRATEGIES
        assert set(ce["robot_ratios"]) == {"franka", "sawyer"}
        assert set(config["eval_targets"]) == {"libero", "metaworld"}
    if config["stage"] == 4:
        ft = FineTuningConfig.from_dict(config.get("fine_tuning"))
        assert ft.regime in ("expert_only", "vlm_lora", "full")


def test_train_and_eval_arguments(tmp_path):
    config = xc.load_config(ROOT / "configs" / "stage0" / "smoke_libero.yaml")
    args = xc.train_cli_args(config, tmp_path / "out")
    assert "--policy.type=smolvla" in args
    assert "--dataset.revision=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4" in args
    assert "--dataset.episodes=[0,1,2,3,4]" in args
    assert "--steps=200" in args and "--seed=1000" in args
    assert f"--output_dir={tmp_path / 'out'}" in args
    assert not any(arg.startswith("--gpus") for arg in args)

    eval_args = xc.eval_cli_args(config, tmp_path / "ckpt", tmp_path / "eval")
    assert f"--policy.path={tmp_path / 'ckpt'}" in eval_args
    assert "--policy.device=cuda" in eval_args
    assert "--env.type=libero" in eval_args and "--env.task_ids=[0]" in eval_args
    assert "--eval.n_episodes=1" in eval_args and "--eval.use_async_envs=false" in eval_args
    assert not any(arg.startswith("--eval.max_episode_steps") for arg in eval_args)
