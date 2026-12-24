"""Closed-loop evaluation for LIBERO and Meta-World (PLAN.md, Stages 1-4).

Supports:
- Single-robot and cross-embodiment policies (adapting simulator observations into the shared
  7-D / 8-D layout, applying per-robot `RobotStats`, injecting `robot_id` and optional
  `robot: franka` / `robot: sawyer` instruction tags, and extracting the robot's native action).
- Action execution horizon sweeps (`n_action_steps` in {10, 25, 50}) without retraining.
- Emitting `eval_summary.json` in the exact schema consumed by `scripts/collect_logs.py` and
  `scripts/make_tables.py`.

Pure PyTorch/NumPy helpers (`adapt_env_observation`, `unified_to_robot_action`,
`preserve_extra_batch_keys`, `summarize_rollout_results`) run on CPU without simulators.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from xvla.data.mixed_embodiment import (
    Layout,
    RobotStats,
    action_from_unified,
    format_instruction,
    get_robot,
    robot_id_for,
    state_to_unified,
)
from xvla.utils.repro import git_info, hardware_info, package_info, utc_now, write_json

EXTRA_BATCH_KEYS = (
    "robot_id",
    "action_mask",
    "state_mask",
    "action_is_pad",
    "observation.images.image_padding_mask",
    "observation.images.image2_padding_mask",
    "world_model_target_image",
    "world_model_target_valid",
)


def _resize_batch_images(imgs: Tensor, target_hw: tuple[int, int] | None) -> Tensor:
    import torch.nn.functional as F  # noqa: N812

    out = imgs.to(torch.float32)
    if target_hw is not None and tuple(out.shape[-2:]) != tuple(target_hw):
        out = F.interpolate(out, size=target_hw, mode="bilinear", align_corners=False)
    return out.contiguous()


def adapt_env_observation(
    obs: dict[str, Any],
    *,
    robot: str,
    layout: Layout,
    use_robot_tag: bool,
    stats: RobotStats | None,
    task_descriptions: Sequence[str],
    target_image_size: tuple[int, int] | None = (256, 256),
) -> dict[str, Any]:
    """Convert `preprocess_observation(raw_obs)` from LIBERO or Meta-World into unified schema."""
    spec = get_robot(robot)
    primary_key = spec.camera_keys[0]
    if primary_key not in obs:
        raise KeyError(f"Expected camera {primary_key!r} in env observation, got {sorted(obs)}")

    primary = _resize_batch_images(torch.as_tensor(obs[primary_key]), target_image_size)
    bsize, c, h, w = primary.shape
    device = primary.device

    if len(spec.camera_keys) > 1 and spec.camera_keys[1] in obs:
        wrist = _resize_batch_images(torch.as_tensor(obs[spec.camera_keys[1]]), (h, w))
        wrist_mask = torch.ones(bsize, dtype=torch.bool, device=device)
    else:
        wrist = torch.zeros((bsize, c, h, w), dtype=torch.float32, device=device)
        wrist_mask = torch.zeros(bsize, dtype=torch.bool, device=device)

    state = torch.as_tensor(obs["observation.state"], dtype=torch.float32)
    if stats is not None:
        state = stats.normalize_state(state)
    unified_state = state_to_unified(state, spec, layout)

    if len(task_descriptions) != bsize:
        raise ValueError(f"Expected {bsize} task descriptions, got {len(task_descriptions)}")

    return {
        "observation.images.image": primary,
        "observation.images.image_padding_mask": torch.ones(bsize, dtype=torch.bool, device=device),
        "observation.images.image2": wrist,
        "observation.images.image2_padding_mask": wrist_mask,
        "observation.state": unified_state,
        "robot_id": torch.full((bsize,), robot_id_for(spec), dtype=torch.long, device=device),
        "task": [format_instruction(desc, spec, use_robot_tag=use_robot_tag) for desc in task_descriptions],
    }


def unified_to_robot_action(
    unified_action: Tensor,
    *,
    robot: str,
    layout: Layout,
    stats: RobotStats | None,
) -> np.ndarray:
    """Slice 7-D unified policy output back to the robot's native dims and unnormalize."""
    spec = get_robot(robot)
    native = action_from_unified(unified_action.detach().to(torch.float32), spec, layout)
    if stats is not None:
        native = stats.unnormalize_action(native)
    return native.cpu().numpy().astype(np.float32)


def preserve_extra_batch_keys(
    preprocessor: Any,
    batch: dict[str, Any],
    device: torch.device | str | None = None,
    extra_keys: Sequence[str] = EXTRA_BATCH_KEYS,
) -> dict[str, Any]:
    """Run a LeRobot preprocessor while retaining custom keys like ``robot_id`` and masks."""
    extras = {key: batch[key] for key in extra_keys if key in batch}
    processed = preprocessor(dict(batch))
    for key, value in extras.items():
        if key not in processed:
            if isinstance(value, Tensor) and device is not None:
                value = value.to(device)
            processed[key] = value
    return processed


def summarize_rollout_results(per_task: list[dict[str, Any]], eval_s: float) -> dict[str, Any]:
    """Aggregate per-task rollout metrics into the standard `eval_summary.json` structure."""
    total_success = sum(int(item["n_success"]) for item in per_task)
    total_episodes = sum(int(item["n_episodes"]) for item in per_task)
    pc_success = (100.0 * total_success / total_episodes) if total_episodes > 0 else 0.0
    avg_reward = (
        sum(float(item["avg_sum_reward"]) * int(item["n_episodes"]) for item in per_task) / total_episodes
        if total_episodes > 0
        else 0.0
    )
    return {
        "overall": {
            "n_success": total_success,
            "n_episodes": total_episodes,
            "pc_success": pc_success,
            "pc_success_ci95": None,
            "avg_sum_reward": avg_reward,
            "eval_s": eval_s,
        },
        "per_task": [
            {
                "task_group": item["task_group"],
                "task_id": item["task_id"],
                "n_success": item["n_success"],
                "n_episodes": item["n_episodes"],
                "pc_success": item["pc_success"],
            }
            for item in per_task
        ],
    }


def _action_queue_is_empty(policy_obj: Any) -> bool:
    """Return True when the policy's action queue will trigger a chunk replan on the next step."""
    queues = getattr(policy_obj, "_queues", None)
    if isinstance(queues, dict):
        for key in ("action", "actions"):
            if key in queues and queues[key] is not None:
                return len(queues[key]) == 0
    queue = getattr(policy_obj, "_action_queue", None)
    if queue is not None:
        return len(queue) == 0
    return False


def _extract_successes(info: dict[str, Any], num_envs: int) -> list[bool]:
    if "final_info" in info:
        final_info = info["final_info"]
        if isinstance(final_info, dict):
            val = final_info.get("is_success", [False] * num_envs)
            return val.tolist() if hasattr(val, "tolist") else [bool(val)] * num_envs
        return [
            bool(item.get("is_success", False)) if isinstance(item, dict) else False
            for item in final_info
        ]
    if "is_success" in info:
        val = info["is_success"]
        return val.tolist() if hasattr(val, "tolist") else [bool(val)] * num_envs
    return [False] * num_envs


def _task_description_for_env(env: Any, group: str, task_id: int, env_type: str) -> str:
    try:
        desc = env.call("task_description")[0]
        if desc:
            return str(desc)
    except Exception as err:
        logging.debug("env.call('task_description') unavailable for %s[%s]: %s", group, task_id, err)
    if env_type == "metaworld":
        from lerobot.sim.integrations.metaworld import TASK_DESCRIPTIONS

        clean = group.replace("metaworld-", "")
        if clean in TASK_DESCRIPTIONS:
            return TASK_DESCRIPTIONS[clean]
    return group


def _select_eval_section(config: dict[str, Any], eval_target: str | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Resolve `(eval_cfg, task_list_obj)` for single-robot or cross-embodiment configs."""
    from xvla.config import eval_env
    from xvla.data.task_lists import load_task_list

    if eval_target and "eval_targets" in config:
        if eval_target not in config["eval_targets"]:
            raise ValueError(f"Unknown eval target {eval_target!r}; expected {sorted(config['eval_targets'])}")
        section = dict(config["eval_targets"][eval_target])
        temp = {**config, "eval": section, "task_list": section.get("task_list")}
        section = dict(section)
        section["env"] = eval_env(temp)
        tl = load_task_list(temp["task_list"]) if temp.get("task_list") else None
        return section, tl

    section = dict(config["eval"])
    section["env"] = eval_env(config)
    tl = load_task_list(config["task_list"]) if config.get("task_list") else None
    return section, tl


def load_xvla_checkpoint_for_eval(
    checkpoint_dir: Path,
    device_str: str,
    n_action_steps: int | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load an XVLA checkpoint (Stage 2 or Stage 3) plus its processor & `xvla_meta.json`."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: F401
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file

    from xvla.models.embodiment import CrossEmbodimentSmolVLAWrapper, get_strategy
    from xvla.models.tuning import FineTuningConfig, apply_fine_tuning_regime, load_policy_state_dict
    from xvla.models.world_model_head import WorldModelConfig, WorldModelSmolVLAWrapper

    meta_path = checkpoint_dir / "xvla_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint_dir)
    policy_cfg.device = device_str
    policy_cfg.load_vlm_weights = False
    if n_action_steps is not None:
        n_steps = int(n_action_steps)
        if n_steps <= 0 or n_steps > int(policy_cfg.chunk_size):
            raise ValueError(
                f"n_action_steps must be in [1, {policy_cfg.chunk_size}], got {n_steps}"
            )
        policy_cfg.n_action_steps = n_steps

    base_policy = SmolVLAPolicy(policy_cfg)
    wm_cfg = WorldModelConfig.from_dict(meta.get("world_model"))
    ft_cfg = FineTuningConfig.from_dict(meta.get("fine_tuning"))

    if "cross_embodiment" in meta:
        ce_meta = meta["cross_embodiment"]
        strategy = get_strategy(ce_meta["strategy"], ce_meta.get("strategy_overrides"))
        wrapper: Any = CrossEmbodimentSmolVLAWrapper(base_policy, strategy=strategy, wm_config=wm_cfg)
    elif wm_cfg.enabled:
        wrapper = WorldModelSmolVLAWrapper(base_policy, wm_config=wm_cfg)
    else:
        wrapper = base_policy

    if ft_cfg.regime == "vlm_lora":
        apply_fine_tuning_regime(wrapper, ft_cfg)

    weights_file = checkpoint_dir / "model.safetensors"
    if weights_file.exists():
        state_dict = load_file(str(weights_file), device="cpu")
        target = wrapper.base_policy if hasattr(wrapper, "base_policy") else wrapper
        load_policy_state_dict(target, state_dict)

    wm_file = checkpoint_dir / "world_model_head.pt"
    if wm_file.exists() and getattr(wrapper, "world_model_head", None) is not None:
        payload = torch.load(wm_file, map_location="cpu", weights_only=True)
        wrapper.world_model_head.load_state_dict(payload["state_dict"])

    wrapper.to(torch.device(device_str))
    wrapper.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=checkpoint_dir,
        preprocessor_overrides={"device_processor": {"device": device_str}},
    )
    return wrapper, preprocessor, postprocessor, meta


def run_closed_loop_eval(
    *,
    config: dict[str, Any],
    checkpoint_dir: Path,
    eval_dir: Path,
    eval_name: str,
    eval_target: str | None = None,
    n_action_steps_override: int | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Run closed-loop simulator rollouts for Stage 2 or Stage 3 checkpoints and log `eval_summary.json`."""
    from lerobot.envs import close_envs, make_env, make_env_pre_post_processors, preprocess_observation
    from lerobot.envs.factory import make_env_config
    from lerobot.envs.utils import prepare_canonical_observation
    from lerobot.processor import policy_output_to_transition, transition_to_policy_action
    from lerobot.utils.constants import ACTION

    eval_cfg, _ = _select_eval_section(config, eval_target)
    n_episodes = int(eval_cfg.get("n_episodes", 10))
    batch_size = int(eval_cfg.get("batch_size", 1))
    use_async = bool(eval_cfg.get("use_async_envs", False))
    max_ep_steps = eval_cfg.get("max_episode_steps")
    seed = int(eval_cfg.get("seed", config["seed"]))
    n_action_steps = n_action_steps_override or eval_cfg.get("policy", {}).get("n_action_steps")
    device_str = str(eval_cfg.get("policy", {}).get("device", config["policy"].get("device", "cuda")))
    device = torch.device(device_str)

    policy, preprocessor, postprocessor, meta = load_xvla_checkpoint_for_eval(
        checkpoint_dir, device_str, n_action_steps=n_action_steps
    )
    ce_meta = meta.get("cross_embodiment")
    robot = eval_cfg.get("robot")
    if robot is None:
        robot = "franka" if eval_cfg["env"]["type"] == "libero" else "sawyer"

    stats: RobotStats | None = None
    if ce_meta and robot in ce_meta.get("robot_stats", {}):
        stats = RobotStats.from_dict(ce_meta["robot_stats"][robot])

    env_cfg = make_env_config(eval_cfg["env"]["type"], **{k: v for k, v in eval_cfg["env"].items() if k != "type"})
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)

    envs = make_env(env_cfg, n_envs=batch_size, use_async_envs=use_async)
    started = utc_now()
    t0 = time.perf_counter()
    per_task: list[dict[str, Any]] = []
    base_pol = policy.base_policy if hasattr(policy, "base_policy") else policy
    total_env_steps = 0
    total_replan_calls = 0
    policy_time_s = 0.0
    sim_time_s = 0.0
    try:
        n_batches = (n_episodes + batch_size - 1) // batch_size
        for group, task_dict in envs.items():
            for task_id, vec_env in task_dict.items():
                desc = _task_description_for_env(vec_env, group, task_id, eval_cfg["env"]["type"])
                ep_successes: list[bool] = []
                ep_rewards: list[float] = []
                for batch_idx in range(n_batches):
                    cur_batch = min(batch_size, n_episodes - len(ep_successes))
                    seeds = [seed + batch_idx * batch_size + i for i in range(vec_env.num_envs)]
                    raw_obs, _ = vec_env.reset(seed=seeds)
                    policy.reset()
                    preprocessor.reset()
                    postprocessor.reset()
                    done = np.zeros(vec_env.num_envs, dtype=bool)
                    success = np.zeros(vec_env.num_envs, dtype=bool)
                    rewards = np.zeros(vec_env.num_envs, dtype=np.float64)

                    max_steps = int(max_ep_steps) if max_ep_steps is not None else int(
                        vec_env.call("_max_episode_steps")[0]
                    )
                    for _step in range(max_steps):
                        if bool(done[:cur_batch].all()):
                            break
                        sim_t0 = time.perf_counter()
                        prepare_observation = (
                            prepare_canonical_observation
                            if vec_env.metadata.get("canonical_observations", False)
                            else preprocess_observation
                        )
                        obs = prepare_observation(raw_obs)
                        obs = env_pre(obs)
                        if ce_meta is not None:
                            obs = adapt_env_observation(
                                obs,
                                robot=robot,
                                layout=ce_meta["layout"],
                                use_robot_tag=bool(ce_meta["use_robot_tag"]),
                                stats=stats,
                                task_descriptions=[desc] * vec_env.num_envs,
                                target_image_size=tuple(ce_meta.get("target_image_size", [256, 256])),
                            )
                        else:
                            obs["task"] = [desc] * vec_env.num_envs
                            obs.pop("observation.environment_state", None)
                        sim_time_s += time.perf_counter() - sim_t0

                        pol_t0 = time.perf_counter()
                        if _action_queue_is_empty(base_pol):
                            total_replan_calls += 1
                        batch = preserve_extra_batch_keys(preprocessor, obs, device=device)
                        with torch.inference_mode():
                            raw_action = policy.select_action(batch)
                        if ce_meta is not None:
                            action_np = unified_to_robot_action(
                                raw_action,
                                robot=robot,
                                layout=ce_meta["layout"],
                                stats=stats,
                            )
                        else:
                            action = transition_to_policy_action(policy_output_to_transition(raw_action))
                            action = postprocessor(action)
                            action = env_post({ACTION: action})[ACTION]
                            action_np = action.to("cpu").numpy().astype(np.float32)
                        policy_time_s += time.perf_counter() - pol_t0

                        sim_step_t0 = time.perf_counter()
                        raw_obs, rew, term, trunc, info = vec_env.step(action_np)
                        sim_time_s += time.perf_counter() - sim_step_t0
                        total_env_steps += int((~done[:cur_batch]).sum())
                        step_succ = np.asarray(_extract_successes(info, vec_env.num_envs), dtype=bool)
                        active = ~done
                        rewards[active] += np.asarray(rew, dtype=np.float64)[active]
                        success = success | (step_succ & active)
                        done = done | np.asarray(term, dtype=bool) | np.asarray(trunc, dtype=bool)

                    ep_successes.extend(success[:cur_batch].tolist())
                    ep_rewards.extend(rewards[:cur_batch].tolist())

                n_ok = int(sum(ep_successes))
                n_tot = len(ep_successes)
                per_task.append(
                    {
                        "task_group": group,
                        "task_id": task_id,
                        "task_description": desc,
                        "n_success": n_ok,
                        "n_episodes": n_tot,
                        "pc_success": 100.0 * n_ok / max(n_tot, 1),
                        "avg_sum_reward": float(np.mean(ep_rewards)) if ep_rewards else 0.0,
                    }
                )
                print(
                    f"[eval] {group} (id={task_id}): {n_ok}/{n_tot} ({100.0 * n_ok / max(n_tot, 1):.1f}%)",
                    flush=True,
                )
    finally:
        close_envs(envs)

    wall_time = time.perf_counter() - t0
    step_file = checkpoint_dir.parent / "training_state" / "training_step.json"
    checkpoint_step = json.loads(step_file.read_text()).get("step") if step_file.exists() else None
    results = summarize_rollout_results(per_task, eval_s=wall_time)
    effective_n_action_steps = int(n_action_steps or getattr(policy.config, "n_action_steps", 50))
    control_metrics = {
        "n_action_steps": effective_n_action_steps,
        "chunk_size": int(getattr(policy.config, "chunk_size", 50)),
        "total_env_steps": total_env_steps,
        "total_replan_calls": total_replan_calls,
        "policy_time_s": policy_time_s,
        "sim_time_s": sim_time_s,
        "mean_policy_ms_per_step": 1000.0 * policy_time_s / max(total_env_steps, 1),
        "mean_replan_ms": (1000.0 * policy_time_s / total_replan_calls) if total_replan_calls > 0 else None,
        "policy_control_hz": (total_env_steps / policy_time_s) if policy_time_s > 0 else None,
        "closed_loop_hz": (total_env_steps / wall_time) if wall_time > 0 else None,
    }
    summary = {
        "run_id": config["run_id"],
        "eval_name": eval_name,
        "eval_target": eval_target,
        "robot": robot,
        "n_action_steps": effective_n_action_steps,
        "control_metrics": control_metrics,
        "started_utc": started,
        "exit_code": 0,
        "wall_time_s": wall_time,
        "checkpoint": checkpoint_dir.parent.name,
        "checkpoint_step": checkpoint_step,
        "env": eval_cfg["env"],
        "n_episodes_per_task": n_episodes,
        "seed": seed,
        "policy_overrides": eval_cfg.get("policy", {}),
        **results,
        "git": git_info(root_dir or "."),
        "packages": {name: package_info(name) for name in ("lerobot", "torch", "metaworld", "hf-libero")},
        "hardware": hardware_info(),
    }
    eval_dir.mkdir(parents=True, exist_ok=True)
    write_json(eval_dir / "eval_summary.json", summary)
    return summary
