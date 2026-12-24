#!/usr/bin/env python
"""Training runner for Stage 2 (latent world model) and Stage 3 (cross-embodiment + world model).

Usually launched by `scripts/train.py` whenever a config enables `world_model` or `cross_embodiment`.
Saves checkpoints in LeRobot's layout (`<output_dir>/checkpoints/<step_id>/{pretrained_model,training_state}`
plus `last` symlink) and writes LeRobot-compatible metric lines so `scripts/train.py`,
`xvla.utils.hub.CheckpointUploader`, `xvla.utils.logparse`, and `scripts/eval.py` work uniformly.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xvla.data.mixed_embodiment import (  # noqa: E402
    DatasetSource,
    MixedEmbodimentDataset,
    RobotStats,
    make_mixed_sampler,
)
from xvla.data.task_lists import dataset_episode_tasks, load_task_list, select_episodes  # noqa: E402
from xvla.eval.rollout import preserve_extra_batch_keys  # noqa: E402
from xvla.models.embodiment import CrossEmbodimentSmolVLAWrapper, get_strategy  # noqa: E402
from xvla.models.tuning import FineTuningConfig, apply_fine_tuning_regime, load_policy_state_dict  # noqa: E402
from xvla.models.world_model_head import (  # noqa: E402
    WorldModelConfig,
    WorldModelSmolVLAWrapper,
    resolve_main_camera_key,
    split_current_and_future_frames,
)
from xvla.utils.repro import read_json, set_seed, write_json  # noqa: E402


def _cycle(loader: DataLoader) -> Iterator[dict[str, Any]]:
    while True:
        yield from loader


def _init_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="INFO %(asctime)s train_xvla.py:%(lineno)d %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def _apply_policy_fields(policy_cfg: Any, policy_dict: dict[str, Any]) -> None:
    from lerobot.configs import FeatureType, PolicyFeature

    skip = {"type", "input_features", "output_features", "normalization_mapping"}
    for key, val in policy_dict.items():
        if key in skip or val is None:
            continue
        if hasattr(policy_cfg, key):
            setattr(policy_cfg, key, val)

    if "input_features" in policy_dict and policy_dict["input_features"]:
        feats = {}
        for name, spec in policy_dict["input_features"].items():
            feats[name] = PolicyFeature(type=FeatureType[spec["type"]], shape=tuple(spec["shape"]))
        policy_cfg.input_features = feats


def _build_stage2_components(
    config: dict[str, Any],
    wm_cfg: WorldModelConfig,
    ft_cfg: FineTuningConfig,
    resume_pretrained_dir: Path | None,
) -> tuple[Any, Any, Any, Any, Any, dict[str, Any]]:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: F401
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.feature_utils import dataset_to_policy_features

    ds_cfg = config["dataset"]
    ds_meta = LeRobotDatasetMetadata(
        ds_cfg["repo_id"], root=ds_cfg.get("root"), revision=ds_cfg.get("revision")
    )
    features = dataset_to_policy_features(ds_meta.features)
    output_features = {k: v for k, v in features.items() if v.type.name == "ACTION"}
    input_features = {k: v for k, v in features.items() if k not in output_features}

    if resume_pretrained_dir is not None:
        policy_cfg = PreTrainedConfig.from_pretrained(resume_pretrained_dir)
        policy_cfg.load_vlm_weights = False
    else:
        policy_cfg = PreTrainedConfig.get_choice_class(config["policy"]["type"])()
        policy_cfg.input_features = input_features
        policy_cfg.output_features = output_features
        _apply_policy_fields(policy_cfg, {**config["policy"], **ft_cfg.policy_overrides()})

    policy_cfg.validate_features()
    main_cam = resolve_main_camera_key(policy_cfg.image_features, wm_cfg.main_camera_key)

    delta_timestamps: dict[str, list[float]] = {}
    for key in ds_meta.features:
        if key == "action":
            delta_timestamps[key] = [i / ds_meta.fps for i in range(policy_cfg.chunk_size)]
        elif key == main_cam and wm_cfg.enabled and wm_cfg.loss_weight > 0 and wm_cfg.horizon_steps > 0:
            delta_timestamps[key] = [0.0, wm_cfg.horizon_steps / ds_meta.fps]
        elif key.startswith("observation."):
            delta_timestamps[key] = [0.0]

    dataset = LeRobotDataset(
        ds_cfg["repo_id"],
        root=ds_cfg.get("root"),
        episodes=ds_cfg.get("episodes"),
        delta_timestamps=delta_timestamps,
        revision=ds_cfg.get("revision"),
        video_backend=ds_cfg.get("video_backend"),
        return_uint8=True,
    )

    base_policy = SmolVLAPolicy(policy_cfg)
    wrapper = WorldModelSmolVLAWrapper(base_policy, wm_cfg)
    if ft_cfg.regime != "expert_only" or config.get("fine_tuning"):
        apply_fine_tuning_regime(wrapper, ft_cfg)
    if resume_pretrained_dir is not None:
        from safetensors.torch import load_file

        weights = resume_pretrained_dir / "model.safetensors"
        if weights.exists():
            load_policy_state_dict(wrapper.base_policy, load_file(str(weights), device="cpu"))
        wm_pt = resume_pretrained_dir / "world_model_head.pt"
        if wm_pt.exists() and wrapper.world_model_head is not None:
            wrapper.world_model_head.load_state_dict(
                torch.load(wm_pt, map_location="cpu", weights_only=True)["state_dict"]
            )

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=resume_pretrained_dir,
        dataset_stats=None if resume_pretrained_dir else dataset.meta.stats,
    )

    sampler = EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"],
        dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=dataset.episodes,
        drop_n_first_frames=getattr(policy_cfg, "drop_n_first_frames", 0),
        drop_n_last_frames=getattr(policy_cfg, "drop_n_last_frames", 0),
        shuffle=True,
        seed=int(config["seed"]),
        absolute_to_relative_idx=dataset.absolute_to_relative_idx,
    )
    train_cfg = config["train"]
    num_workers = int(train_cfg.get("num_workers", 2))
    dataloader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    meta_info = {"world_model": wm_cfg.__dict__, "main_camera_key": main_cam, "fine_tuning": ft_cfg.to_dict()}
    return wrapper, policy_cfg, preprocessor, postprocessor, dataloader, meta_info


def _build_stage3_components(
    config: dict[str, Any],
    wm_cfg: WorldModelConfig,
    ft_cfg: FineTuningConfig,
    resume_pretrained_dir: Path | None,
) -> tuple[Any, Any, Any, Any, Any, dict[str, Any]]:
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: F401
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    ce_cfg = config["cross_embodiment"]
    strategy = get_strategy(ce_cfg["strategy"], ce_cfg.get("strategy_overrides"))
    target_hw = tuple(ce_cfg.get("target_image_size", [256, 256]))

    if resume_pretrained_dir is not None:
        policy_cfg = PreTrainedConfig.from_pretrained(resume_pretrained_dir)
        policy_cfg.load_vlm_weights = False
    else:
        policy_cfg = PreTrainedConfig.get_choice_class(config["policy"]["type"])()
        policy_cfg.input_features = {
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, *target_hw)),
            "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, *target_hw)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        }
        policy_cfg.output_features = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        }
        # Per-robot normalization happens inside EmbodimentAdapter before scattering.
        policy_cfg.normalization_mapping = {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
        _apply_policy_fields(policy_cfg, {**config["policy"], **ft_cfg.policy_overrides()})

    policy_cfg.validate_features()

    sources: list[DatasetSource] = []
    robot_stats: dict[str, RobotStats] = {}
    robot_ratios: dict[str, float] = {str(k): float(v) for k, v in ce_cfg["robot_ratios"].items()}

    for ds_entry in config["datasets"]:
        robot = str(ds_entry["robot"])
        repo_id = str(ds_entry["repo_id"])
        local_root = ds_entry.get("root")
        revision = ds_entry.get("revision")
        ds_meta = LeRobotDatasetMetadata(repo_id, root=local_root, revision=revision)

        episodes = ds_entry.get("episodes")
        if episodes is None and ds_entry.get("task_list"):
            tl = load_task_list(ds_entry["task_list"])
            ep_tasks = dataset_episode_tasks(repo_id, revision, root=local_root, meta=ds_meta)
            episodes = select_episodes(ep_tasks, tl)["episodes"]

        delta_timestamps: dict[str, list[float]] = {}
        primary_cam = "observation.images.image" if robot == "franka" else "observation.image"
        for key in ds_meta.features:
            if key == "action":
                delta_timestamps[key] = [i / ds_meta.fps for i in range(policy_cfg.chunk_size)]
            elif key == primary_cam and wm_cfg.enabled and wm_cfg.loss_weight > 0 and wm_cfg.horizon_steps > 0:
                delta_timestamps[key] = [0.0, wm_cfg.horizon_steps / ds_meta.fps]
            elif key.startswith("observation.") and key != "observation.environment_state":
                delta_timestamps[key] = [0.0]

        ds = LeRobotDataset(
            repo_id,
            root=local_root,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
            revision=revision,
            video_backend=ds_entry.get("video_backend"),
            return_uint8=True,
        )
        stats = RobotStats.from_lerobot_stats(ds_meta.stats, robot)
        if robot not in robot_stats or ds_entry.get("stats_owner", False):
            robot_stats[robot] = stats
        sources.append(
            DatasetSource(
                name=str(ds_entry.get("name", repo_id)),
                robot=robot,
                dataset=ds,
                stats=robot_stats[robot],
                source_weight=float(ds_entry.get("source_weight", 1.0)),
            )
        )

    mixed_ds = MixedEmbodimentDataset(
        sources=sources,
        layout=strategy.layout,
        use_robot_tag=strategy.use_robot_tag,
        target_image_size=target_hw,
    )
    sampler = make_mixed_sampler(
        mixed_ds,
        robot_ratios=robot_ratios,
        num_samples=int(config["train"]["steps"]) * int(config["train"]["batch_size"]),
        seed=int(config["seed"]),
    )

    train_cfg = config["train"]
    dataloader = DataLoader(
        mixed_ds,
        batch_size=int(train_cfg["batch_size"]),
        sampler=sampler,
        num_workers=int(train_cfg.get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    base_policy = SmolVLAPolicy(policy_cfg)
    wrapper = CrossEmbodimentSmolVLAWrapper(base_policy, strategy=strategy, wm_config=wm_cfg)
    if ft_cfg.regime != "expert_only" or config.get("fine_tuning"):
        apply_fine_tuning_regime(wrapper, ft_cfg)
    if resume_pretrained_dir is not None:
        from safetensors.torch import load_file

        weights = resume_pretrained_dir / "model.safetensors"
        if weights.exists():
            load_policy_state_dict(wrapper.base_policy, load_file(str(weights), device="cpu"))
        wm_pt = resume_pretrained_dir / "world_model_head.pt"
        if wm_pt.exists() and wrapper.world_model_head is not None:
            wrapper.world_model_head.load_state_dict(
                torch.load(wm_pt, map_location="cpu", weights_only=True)["state_dict"]
            )

    identity_stats = {
        "observation.state": {"mean": torch.zeros(8), "std": torch.ones(8)},
        "action": {"mean": torch.zeros(7), "std": torch.ones(7)},
    }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=resume_pretrained_dir,
        dataset_stats=None if resume_pretrained_dir else identity_stats,
    )

    meta_info = {
        "world_model": wm_cfg.__dict__,
        "fine_tuning": ft_cfg.to_dict(),
        "cross_embodiment": {
            "strategy": strategy.name,
            "strategy_overrides": ce_cfg.get("strategy_overrides"),
            "layout": strategy.layout,
            "use_robot_tag": strategy.use_robot_tag,
            "per_robot_heads": strategy.per_robot_heads,
            "robot_ratios": robot_ratios,
            "target_image_size": list(target_hw),
            "robot_stats": {name: st.to_dict() for name, st in robot_stats.items()},
        },
    }
    return wrapper, policy_cfg, preprocessor, postprocessor, dataloader, meta_info


def _save_xvla_checkpoint(
    *,
    output_dir: Path,
    step: int,
    total_steps: int,
    wrapper: Any,
    preprocessor: Any,
    postprocessor: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    accelerator: Any,
    meta_info: dict[str, Any],
) -> Path:
    step_id = f"{step:0{max(6, len(str(total_steps)))}d}"
    ckpt_dir = output_dir / "checkpoints" / step_id
    pretrained_dir = ckpt_dir / "pretrained_model"
    state_dir = ckpt_dir / "training_state"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    unwrapped = accelerator.unwrap_model(wrapper)
    unwrapped.save_pretrained(pretrained_dir)
    preprocessor.save_pretrained(pretrained_dir)
    postprocessor.save_pretrained(pretrained_dir)
    write_json(pretrained_dir / "xvla_meta.json", meta_info)

    torch.save(optimizer.state_dict(), state_dir / "optimizer.pt")
    torch.save(scheduler.state_dict(), state_dir / "scheduler.pt")
    if accelerator.scaler is not None:
        torch.save(accelerator.scaler.state_dict(), state_dir / "scaler.pt")
    torch.save(
        {
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        state_dir / "rng_state.pt",
    )
    write_json(
        state_dir / "training_step.json",
        {
            "step": step,
            "dp_world_size": 1,
            "batch_size": None,
            "mixed_precision": accelerator.mixed_precision,
        },
    )

    last_link = output_dir / "checkpoints" / "last"
    tmp_link = output_dir / "checkpoints" / ".last.tmp"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    tmp_link.symlink_to(ckpt_dir.name)
    tmp_link.replace(last_link)
    return ckpt_dir


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    decay_steps: int,
    peak_lr: float,
    decay_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    alpha = decay_lr / peak_lr if peak_lr > 0 else 0.0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if decay_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return alpha + (1.0 - alpha) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def main() -> int:
    _init_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    opts = parser.parse_args()

    config = read_json(opts.config)
    set_seed(int(config["seed"]))

    from accelerate import Accelerator

    mixed_precision = str(config["train"].get("accelerator", {}).get("mixed_precision", "no"))
    accelerator = Accelerator(mixed_precision=mixed_precision)

    resume_pretrained_dir: Path | None = None
    resume_state_dir: Path | None = None
    start_step = 0
    if opts.resume:
        last_ckpt = opts.output_dir / "checkpoints" / "last"
        if not last_ckpt.exists():
            raise SystemExit(f"Cannot resume: {last_ckpt} does not exist")
        resolved_ckpt = last_ckpt.resolve()
        resume_pretrained_dir = resolved_ckpt / "pretrained_model"
        resume_state_dir = resolved_ckpt / "training_state"
        start_step = int(read_json(resume_state_dir / "training_step.json")["step"])

    wm_cfg = WorldModelConfig.from_dict(config.get("world_model"))
    ft_cfg = FineTuningConfig.from_dict(config.get("fine_tuning"))
    if config.get("cross_embodiment") or config.get("datasets"):
        wrapper, policy_cfg, preprocessor, postprocessor, dataloader, meta_info = _build_stage3_components(
            config, wm_cfg, ft_cfg, resume_pretrained_dir
        )
    else:
        wrapper, policy_cfg, preprocessor, postprocessor, dataloader, meta_info = _build_stage2_components(
            config, wm_cfg, ft_cfg, resume_pretrained_dir
        )

    trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
    num_total = sum(p.numel() for p in wrapper.parameters())
    num_learnable = sum(p.numel() for p in trainable_params)

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(policy_cfg.optimizer_lr),
        betas=tuple(policy_cfg.optimizer_betas),
        eps=float(policy_cfg.optimizer_eps),
        weight_decay=float(policy_cfg.optimizer_weight_decay),
    )
    scheduler = _build_scheduler(
        optimizer,
        warmup_steps=int(policy_cfg.scheduler_warmup_steps),
        decay_steps=int(policy_cfg.scheduler_decay_steps),
        peak_lr=float(policy_cfg.optimizer_lr),
        decay_lr=float(policy_cfg.scheduler_decay_lr),
    )

    wrapper, optimizer, dataloader, scheduler = accelerator.prepare(
        wrapper, optimizer, dataloader, scheduler
    )
    if resume_state_dir is not None:
        optimizer.load_state_dict(torch.load(resume_state_dir / "optimizer.pt", map_location="cpu"))
        scheduler.load_state_dict(torch.load(resume_state_dir / "scheduler.pt", map_location="cpu"))
        scaler_path = resume_state_dir / "scaler.pt"
        if accelerator.scaler is not None and scaler_path.exists():
            accelerator.scaler.load_state_dict(torch.load(scaler_path, map_location="cpu"))

    dataset = dataloader.dataset
    num_frames = int(getattr(dataset, "num_frames", len(dataset)))
    num_episodes = int(getattr(dataset, "num_episodes", 1))
    logging.info(f"dataset.num_frames={num_frames}")
    logging.info(f"dataset.num_episodes={num_episodes}")
    logging.info(f"num_learnable_params={num_learnable}")
    logging.info(f"num_total_params={num_total}")

    total_steps = int(config["train"]["steps"])
    log_freq = int(config["train"].get("log_freq", 50))
    save_freq = int(config["train"].get("save_freq", 1000))
    save_checkpoint = bool(config["train"].get("save_checkpoint", True))
    grad_clip = float(policy_cfg.optimizer_grad_clip_norm)
    batch_size = int(config["train"]["batch_size"])

    dl_iter = _cycle(dataloader)
    wrapper.train()
    window: dict[str, list[float]] = {}
    device = accelerator.device

    main_cam = meta_info.get("main_camera_key", "observation.images.image")
    camera_keys = list(policy_cfg.image_features.keys())
    for step in range(start_step + 1, total_steps + 1):
        t0 = time.perf_counter()
        raw_batch = next(dl_iter)
        t_data = time.perf_counter() - t0

        t_prep0 = time.perf_counter()
        raw_batch, future_img, future_valid = split_current_and_future_frames(raw_batch, main_cam)
        if future_img is not None:
            if future_img.dtype == torch.uint8:
                future_img = future_img.to(torch.float32) / 255.0
            raw_batch["world_model_target_image"] = future_img
            if future_valid is not None:
                raw_batch["world_model_target_valid"] = future_valid
        for cam_key in camera_keys:
            if cam_key in raw_batch and isinstance(raw_batch[cam_key], torch.Tensor) and raw_batch[cam_key].dtype == torch.uint8:
                raw_batch[cam_key] = raw_batch[cam_key].to(torch.float32) / 255.0
        batch = preserve_extra_batch_keys(preprocessor, raw_batch, device=device)
        t_prep = time.perf_counter() - t_prep0

        t_up0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        optimizer.zero_grad(set_to_none=True)
        with accelerator.autocast():
            loss, metrics = wrapper(batch)
        accelerator.backward(loss)
        grad_norm = (
            accelerator.clip_grad_norm_(trainable_params, grad_clip) if grad_clip > 0 else torch.tensor(0.0)
        )
        optimizer.step()
        scheduler.step()
        t_up = time.perf_counter() - t_up0
        t_step = time.perf_counter() - t0

        window.setdefault("loss", []).append(float(loss.detach().item()))
        window.setdefault("grdn", []).append(float(grad_norm.detach().item()) if torch.isfinite(grad_norm) else 0.0)
        window.setdefault("data_s", []).append(t_data)
        window.setdefault("prep_s", []).append(t_prep)
        window.setdefault("updt_s", []).append(t_up)
        window.setdefault("step_s", []).append(t_step)
        if torch.cuda.is_available():
            window.setdefault("mem_gb", []).append(torch.cuda.max_memory_allocated() / (1024**3))
        for k, v in metrics.items():
            if k != "loss" and isinstance(v, (int, float)) and not isinstance(v, bool):
                window.setdefault(k, []).append(float(v))

        if log_freq > 0 and step % log_freq == 0:
            smpl = step * batch_size
            ep = smpl / max(1.0, num_frames / max(1, num_episodes))
            epch = smpl / max(1, num_frames)
            lr_val = optimizer.param_groups[0]["lr"]
            mean_step = sum(window["step_s"]) / len(window["step_s"])
            smp_s = batch_size / max(mean_step, 1e-6)
            parts = [
                f"step:{step}",
                f"smpl:{smpl}",
                f"ep:{ep:.1f}",
                f"epch:{epch:.2f}",
                f"loss:{sum(window['loss']) / len(window['loss']):.3f}",
                f"grdn:{sum(window['grdn']) / len(window['grdn']):.3f}",
                f"lr:{lr_val:0.1e}",
                f"data_s:{sum(window['data_s']) / len(window['data_s']):.3f}",
                f"prep_s:{sum(window['prep_s']) / len(window['prep_s']):.3f}",
                f"updt_s:{sum(window['updt_s']) / len(window['updt_s']):.3f}",
                f"step_s:{mean_step:.3f}",
                f"smp/s:{smp_s:.0f}",
            ]
            if "mem_gb" in window:
                parts.append(f"mem_gb:{max(window['mem_gb']):.2f}")
            for extra_key in (
                "action_loss",
                "world_model_loss",
                "world_model_cosine",
                "loss_franka",
                "loss_sawyer",
                "frac_franka",
                "frac_sawyer",
            ):
                if extra_key in window:
                    parts.append(f"{extra_key}:{sum(window[extra_key]) / len(window[extra_key]):.3f}")
            logging.info(" ".join(parts))
            window.clear()

        if save_checkpoint and ((save_freq > 0 and step % save_freq == 0) or step == total_steps):
            _save_xvla_checkpoint(
                output_dir=opts.output_dir,
                step=step,
                total_steps=total_steps,
                wrapper=wrapper,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                optimizer=optimizer,
                scheduler=scheduler,
                accelerator=accelerator,
                meta_info=meta_info,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
