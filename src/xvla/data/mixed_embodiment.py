"""Two-robot data handling, per-robot normalization, unified schema, and weighted sampling.

Stage 0:
- `RobotSpec` for the two robots (`FRANKA`, `SAWYER`), read from dataset metadata and simulator wrappers.
- Mapping of each robot's own action and state vectors into one shared layout
  (7-D action, 8-D state), the inverse mapping, and per-dimension masks (`"aligned"` vs `"naive"`).

Stage 3:
- `RobotStats`: per-robot mean/std normalization (applied before scattering into the unified layout)
  and inverse unnormalization after extracting a robot's action vector.
- `EmbodimentAdapter`: maps raw LIBERO and Meta-World samples to one shared batch schema
  (`observation.images.image`, `observation.images.image2` + `_padding_mask`, `observation.state`,
  `state_mask`, `action`, `action_mask`, `robot_id`, `task`).
- `MixedEmbodimentDataset` and `make_mixed_sampler`: combine multiple datasets with configurable
  robot sampling ratios (1:1, 3:1, 1:3) and extra scripted Meta-World episode weights (0, 0.5, 1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

UNIFIED_ACTION_DIM = 7
UNIFIED_STATE_DIM = 8

Layout = Literal["aligned", "naive"]
LAYOUTS: tuple[str, ...] = ("aligned", "naive")


@dataclass(frozen=True)
class RobotSpec:
    """What one robot's data looks like and where its numbers go in the shared layout."""

    name: str
    benchmark: str
    dataset_repo_id: str
    action_names: tuple[str, ...]
    state_names: tuple[str, ...]
    action_slots: dict[str, tuple[int, ...]]
    state_slots: dict[str, tuple[int, ...]]
    camera_keys: tuple[str, ...]

    @property
    def action_dim(self) -> int:
        return len(self.action_names)

    @property
    def state_dim(self) -> int:
        return len(self.state_names)


# LIBERO, Franka Panda. Action: end-effector delta position (3), delta rotation as axis-angle (3),
# gripper (-1 open, +1 close). State: end-effector position (3), orientation as axis-angle (3),
# two gripper finger positions (2). Cameras: agent view ("image") and wrist ("image2").
FRANKA = RobotSpec(
    name="franka",
    benchmark="libero",
    dataset_repo_id="lerobot/libero",
    action_names=("eef_dx", "eef_dy", "eef_dz", "eef_drx", "eef_dry", "eef_drz", "gripper"),
    state_names=("eef_x", "eef_y", "eef_z", "eef_rx", "eef_ry", "eef_rz", "finger_left", "finger_right"),
    action_slots={"aligned": (0, 1, 2, 3, 4, 5, 6), "naive": (0, 1, 2, 3, 4, 5, 6)},
    state_slots={"aligned": (0, 1, 2, 3, 4, 5, 6, 7), "naive": (0, 1, 2, 3, 4, 5, 6, 7)},
    camera_keys=("observation.images.image", "observation.images.image2"),
)

# Meta-World, Sawyer. Action: end-effector delta position (3) and a gripper effort (positive
# closes). State: end-effector position (3) and gripper opening (1.0 when fully open).
# One camera ("corner2"), stored as "observation.image".
SAWYER = RobotSpec(
    name="sawyer",
    benchmark="metaworld",
    dataset_repo_id="lerobot/metaworld_mt50",
    action_names=("eef_dx", "eef_dy", "eef_dz", "gripper"),
    state_names=("eef_x", "eef_y", "eef_z", "gripper_opening"),
    action_slots={"aligned": (0, 1, 2, 6), "naive": (0, 1, 2, 3)},
    state_slots={"aligned": (0, 1, 2, 6), "naive": (0, 1, 2, 3)},
    camera_keys=("observation.image",),
)

ROBOTS: dict[str, RobotSpec] = {FRANKA.name: FRANKA, SAWYER.name: SAWYER}
ROBOT_IDS: dict[str, int] = {FRANKA.name: 0, SAWYER.name: 1}
ID_TO_ROBOT: dict[int, str] = {idx: name for name, idx in ROBOT_IDS.items()}


def get_robot(robot: str | RobotSpec) -> RobotSpec:
    if isinstance(robot, RobotSpec):
        return robot
    try:
        return ROBOTS[robot]
    except KeyError as err:
        raise ValueError(f"Unknown robot {robot!r}; expected one of {sorted(ROBOTS)}") from err


def robot_id_for(robot: str | RobotSpec) -> int:
    spec = get_robot(robot)
    return ROBOT_IDS[spec.name]


def _check_layout(layout: str) -> None:
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown layout {layout!r}; expected one of {LAYOUTS}")


def _new_zeros(like: Any, last_dim: int) -> Any:
    """Zeros with the same leading shape, dtype and device as `like`, and a new last dimension."""
    shape = (*like.shape[:-1], last_dim)
    if hasattr(like, "new_zeros"):  # torch.Tensor
        return like.new_zeros(shape)
    return np.zeros(shape, dtype=np.asarray(like).dtype)


def _scatter(x: Any, slots: tuple[int, ...], unified_dim: int) -> Any:
    if x.shape[-1] != len(slots):
        raise ValueError(f"Expected last dimension {len(slots)}, got {x.shape[-1]}")
    out = _new_zeros(x, unified_dim)
    out[..., list(slots)] = x
    return out


def _gather(x: Any, slots: tuple[int, ...], unified_dim: int) -> Any:
    if x.shape[-1] != unified_dim:
        raise ValueError(f"Expected last dimension {unified_dim}, got {x.shape[-1]}")
    return x[..., list(slots)]


def _mask(slots: tuple[int, ...], unified_dim: int) -> np.ndarray:
    mask = np.zeros(unified_dim, dtype=bool)
    mask[list(slots)] = True
    return mask


def action_to_unified(action: Any, robot: str | RobotSpec, layout: Layout = "aligned") -> Any:
    """Place a robot's own action vector(s) into the shared 7-D layout. Unused slots are 0."""
    _check_layout(layout)
    spec = get_robot(robot)
    return _scatter(action, spec.action_slots[layout], UNIFIED_ACTION_DIM)


def action_from_unified(action: Any, robot: str | RobotSpec, layout: Layout = "aligned") -> Any:
    """Read a robot's own action vector(s) back out of the shared 7-D layout."""
    _check_layout(layout)
    spec = get_robot(robot)
    return _gather(action, spec.action_slots[layout], UNIFIED_ACTION_DIM)


def action_mask(robot: str | RobotSpec, layout: Layout = "aligned") -> np.ndarray:
    """Boolean mask over the 7 shared action slots: True where this robot has a real value."""
    _check_layout(layout)
    return _mask(get_robot(robot).action_slots[layout], UNIFIED_ACTION_DIM)


def state_to_unified(state: Any, robot: str | RobotSpec, layout: Layout = "aligned") -> Any:
    """Place a robot's own state vector(s) into the shared 8-D layout. Unused slots are 0."""
    _check_layout(layout)
    spec = get_robot(robot)
    return _scatter(state, spec.state_slots[layout], UNIFIED_STATE_DIM)


def state_from_unified(state: Any, robot: str | RobotSpec, layout: Layout = "aligned") -> Any:
    _check_layout(layout)
    spec = get_robot(robot)
    return _gather(state, spec.state_slots[layout], UNIFIED_STATE_DIM)


def state_mask(robot: str | RobotSpec, layout: Layout = "aligned") -> np.ndarray:
    """Boolean mask over the 8 shared state slots: True where this robot has a real value."""
    _check_layout(layout)
    return _mask(get_robot(robot).state_slots[layout], UNIFIED_STATE_DIM)


def slot_names(layout: Layout = "aligned") -> list[list[str]]:
    """For each shared action slot, the names of the robot dimensions that land there."""
    _check_layout(layout)
    names: list[list[str]] = [[] for _ in range(UNIFIED_ACTION_DIM)]
    for spec in ROBOTS.values():
        for name, slot in zip(spec.action_names, spec.action_slots[layout], strict=True):
            names[slot].append(f"{spec.name}.{name}")
    return names


# ------------------------------------------------------------------ Stage 3: stats, adapter, mixed dataset


def format_instruction(task: str, robot: str | RobotSpec, use_robot_tag: bool = False) -> str:
    """Optionally prepend ``robot: <name> | `` so the VLM knows which embodiment is active."""
    text = str(task).strip()
    if not use_robot_tag:
        return text
    spec = get_robot(robot)
    prefix = f"robot: {spec.name} | "
    return text if text.startswith(f"robot: {spec.name}") else prefix + text


@dataclass(frozen=True)
class RobotStats:
    """Per-robot mean/std statistics for state and action normalization."""

    robot: str
    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    eps: float = 1e-8

    def __post_init__(self) -> None:
        spec = get_robot(self.robot)
        object.__setattr__(self, "state_mean", np.asarray(self.state_mean, dtype=np.float32).reshape(-1))
        object.__setattr__(self, "state_std", np.asarray(self.state_std, dtype=np.float32).reshape(-1))
        object.__setattr__(self, "action_mean", np.asarray(self.action_mean, dtype=np.float32).reshape(-1))
        object.__setattr__(self, "action_std", np.asarray(self.action_std, dtype=np.float32).reshape(-1))
        if self.state_mean.shape != (spec.state_dim,) or self.state_std.shape != (spec.state_dim,):
            raise ValueError(f"{spec.name}: expected state stats shape {(spec.state_dim,)}")
        if self.action_mean.shape != (spec.action_dim,) or self.action_std.shape != (spec.action_dim,):
            raise ValueError(f"{spec.name}: expected action stats shape {(spec.action_dim,)}")

    @classmethod
    def from_lerobot_stats(cls, stats: dict[str, dict[str, Any]], robot: str | RobotSpec) -> RobotStats:
        spec = get_robot(robot)
        return cls(
            robot=spec.name,
            state_mean=np.asarray(stats["observation.state"]["mean"], dtype=np.float32),
            state_std=np.asarray(stats["observation.state"]["std"], dtype=np.float32),
            action_mean=np.asarray(stats["action"]["mean"], dtype=np.float32),
            action_std=np.asarray(stats["action"]["std"], dtype=np.float32),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot": self.robot,
            "eps": self.eps,
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RobotStats:
        return cls(
            robot=data["robot"],
            state_mean=np.asarray(data["state_mean"], dtype=np.float32),
            state_std=np.asarray(data["state_std"], dtype=np.float32),
            action_mean=np.asarray(data["action_mean"], dtype=np.float32),
            action_std=np.asarray(data["action_std"], dtype=np.float32),
            eps=float(data.get("eps", 1e-8)),
        )

    def _apply_norm(self, x: Any, mean: np.ndarray, std: np.ndarray, inverse: bool = False) -> Any:
        if hasattr(x, "device"):  # torch.Tensor
            import torch

            m = torch.as_tensor(mean, dtype=torch.float32, device=x.device)
            s = torch.as_tensor(std, dtype=torch.float32, device=x.device).clamp_min(self.eps)
            x_f = x.to(torch.float32)
            return x_f * s + m if inverse else (x_f - m) / s
        arr = np.asarray(x, dtype=np.float32)
        s = np.maximum(std, self.eps)
        return arr * s + mean if inverse else (arr - mean) / s

    def normalize_state(self, state: Any) -> Any:
        return self._apply_norm(state, self.state_mean, self.state_std, inverse=False)

    def normalize_action(self, action: Any) -> Any:
        return self._apply_norm(action, self.action_mean, self.action_std, inverse=False)

    def unnormalize_action(self, action: Any) -> Any:
        return self._apply_norm(action, self.action_mean, self.action_std, inverse=True)


def _resize_image_tensor(img: Any, size_hw: tuple[int, int] | None) -> Any:
    import torch
    import torch.nn.functional as F  # noqa: N812

    tensor = torch.as_tensor(img)
    if tensor.ndim == 3 and tensor.shape[0] not in (1, 3) and tensor.shape[-1] in (1, 3):
        tensor = tensor.permute(2, 0, 1)
    if tensor.dtype == torch.uint8:
        tensor = tensor.to(torch.float32) / 255.0
    else:
        tensor = tensor.to(torch.float32)
    if size_hw is not None and tuple(tensor.shape[-2:]) != tuple(size_hw):
        tensor = F.interpolate(tensor.unsqueeze(0), size=size_hw, mode="bilinear", align_corners=False).squeeze(0)
    return tensor.contiguous()


class EmbodimentAdapter:
    """Convert one robot's dataset item into the unified two-robot schema."""

    def __init__(
        self,
        robot: str | RobotSpec,
        layout: Layout = "aligned",
        use_robot_tag: bool = False,
        stats: RobotStats | None = None,
        target_image_size: tuple[int, int] | None = (256, 256),
    ) -> None:
        _check_layout(layout)
        self.spec = get_robot(robot)
        self.layout: Layout = layout
        self.use_robot_tag = bool(use_robot_tag)
        self.stats = stats
        self.target_image_size = target_image_size
        self._action_mask = action_mask(self.spec, layout)
        self._state_mask = state_mask(self.spec, layout)
        self._robot_id = robot_id_for(self.spec)

    def adapt_sample(self, raw: dict[str, Any]) -> dict[str, Any]:
        import torch

        primary_key = self.spec.camera_keys[0]
        primary_raw = torch.as_tensor(raw[primary_key])
        future_image = None
        future_valid = None
        if primary_raw.ndim == 4:
            # delta_timestamps=[0, H/fps] gives [T, C, H, W] per sample.
            current_raw = primary_raw[0]
            if primary_raw.shape[0] >= 2:
                future_image = _resize_image_tensor(primary_raw[-1], self.target_image_size)
                pad = raw.get(f"{primary_key}_is_pad")
                if pad is not None:
                    pad_t = torch.as_tensor(pad).bool().reshape(-1)
                    future_valid = ~pad_t[-1]
                else:
                    future_valid = torch.tensor(True, dtype=torch.bool)
        else:
            current_raw = primary_raw

        image = _resize_image_tensor(current_raw, self.target_image_size)
        c, h, w = image.shape

        if len(self.spec.camera_keys) > 1 and self.spec.camera_keys[1] in raw:
            wrist_raw = torch.as_tensor(raw[self.spec.camera_keys[1]])
            if wrist_raw.ndim == 4:
                wrist_raw = wrist_raw[0]
            wrist_image = _resize_image_tensor(wrist_raw, (h, w))
            wrist_mask = torch.tensor(True, dtype=torch.bool)
        else:
            wrist_image = torch.zeros((c, h, w), dtype=torch.float32)
            wrist_mask = torch.tensor(False, dtype=torch.bool)

        state = torch.as_tensor(raw["observation.state"], dtype=torch.float32)
        if state.ndim == 2:
            state = state[-1]
        if self.stats is not None:
            state = self.stats.normalize_state(state)
        unified_state = state_to_unified(state, self.spec, self.layout)

        action = torch.as_tensor(raw["action"], dtype=torch.float32)
        if self.stats is not None:
            action = self.stats.normalize_action(action)
        unified_action = action_to_unified(action, self.spec, self.layout)

        out: dict[str, Any] = {
            "observation.images.image": image,
            "observation.images.image_padding_mask": torch.tensor(True, dtype=torch.bool),
            "observation.images.image2": wrist_image,
            "observation.images.image2_padding_mask": wrist_mask,
            "observation.state": unified_state,
            "state_mask": torch.as_tensor(self._state_mask, dtype=torch.bool),
            "action": unified_action,
            "action_mask": torch.as_tensor(self._action_mask, dtype=torch.bool),
            "robot_id": torch.tensor(self._robot_id, dtype=torch.long),
            "task": format_instruction(raw.get("task", ""), self.spec, use_robot_tag=self.use_robot_tag),
        }
        if "action_is_pad" in raw:
            out["action_is_pad"] = torch.as_tensor(raw["action_is_pad"], dtype=torch.bool)
        if future_image is not None and future_valid is not None:
            out["world_model_target_image"] = future_image
            out["world_model_target_valid"] = future_valid
        return out


@dataclass(frozen=True)
class DatasetSource:
    """One dataset source wrapped inside ``MixedEmbodimentDataset``."""

    name: str
    robot: str
    dataset: Any
    stats: RobotStats | None = None
    source_weight: float = 1.0

    def __post_init__(self) -> None:
        get_robot(self.robot)
        if self.source_weight < 0:
            raise ValueError(f"{self.name}: source_weight must be >= 0, got {self.source_weight}")


class MixedEmbodimentDataset:
    """Concatenate multiple robot datasets and map every item to the shared schema."""

    def __init__(
        self,
        sources: Sequence[DatasetSource],
        layout: Layout = "aligned",
        use_robot_tag: bool = False,
        target_image_size: tuple[int, int] | None = (256, 256),
    ) -> None:
        if not sources:
            raise ValueError("MixedEmbodimentDataset requires at least one DatasetSource")
        _check_layout(layout)
        self.sources = list(sources)
        self.layout: Layout = layout
        self.use_robot_tag = bool(use_robot_tag)
        self.adapters = [
            EmbodimentAdapter(
                robot=src.robot,
                layout=layout,
                use_robot_tag=use_robot_tag,
                stats=src.stats,
                target_image_size=target_image_size,
            )
            for src in self.sources
        ]
        self.lengths = [len(src.dataset) for src in self.sources]
        self.offsets = np.cumsum([0, *self.lengths[:-1]]).tolist()
        self.total_frames = int(sum(self.lengths))

    def __len__(self) -> int:
        return self.total_frames

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += self.total_frames
        if not 0 <= index < self.total_frames:
            raise IndexError(f"Index {index} out of range for dataset of length {self.total_frames}")
        for src_idx in range(len(self.sources) - 1, -1, -1):
            offset = self.offsets[src_idx]
            if index >= offset:
                return src_idx, index - offset
        raise IndexError(index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        src_idx, local_idx = self._locate(index)
        raw = self.sources[src_idx].dataset[local_idx]
        return self.adapters[src_idx].adapt_sample(raw)

    @property
    def num_frames(self) -> int:
        return self.total_frames

    @property
    def num_episodes(self) -> int:
        total = 0
        for src in self.sources:
            ds = src.dataset
            total += int(getattr(ds, "num_episodes", 1))
        return total

    def sample_weights(self, robot_ratios: dict[str, float]) -> np.ndarray:
        """Compute per-frame sampling weights for ``WeightedRandomSampler``.

        First divides each robot's budget across its sources in proportion to
        ``len(source) * source.source_weight`` (so e.g. ``source_weight=0.5`` gives each scripted
        frame half the weight of a base frame, and ``0.0`` excludes it completely), then scales
        each robot's total mass to match ``robot_ratios[robot]``.
        """
        robot_mass: dict[str, float] = {}
        raw_source_masses: list[float] = []
        for src, length in zip(self.sources, self.lengths, strict=True):
            if src.robot not in robot_ratios:
                raise ValueError(f"Missing sampling ratio for robot {src.robot!r} in {robot_ratios}")
            if robot_ratios[src.robot] < 0:
                raise ValueError(f"robot_ratios[{src.robot!r}] must be >= 0")
            mass = float(length) * float(src.source_weight)
            raw_source_masses.append(mass)
            robot_mass[src.robot] = robot_mass.get(src.robot, 0.0) + mass

        weights = np.zeros(self.total_frames, dtype=np.float64)
        for src, offset, length, raw_mass in zip(
            self.sources, self.offsets, self.lengths, raw_source_masses, strict=True
        ):
            if length == 0 or raw_mass == 0.0 or robot_ratios[src.robot] == 0.0:
                continue
            target_robot_mass = float(robot_ratios[src.robot])
            per_sample = (target_robot_mass * (raw_mass / robot_mass[src.robot])) / float(length)
            weights[offset : offset + length] = per_sample

        if weights.sum() <= 0:
            raise ValueError("All sample weights are zero; check robot_ratios and source_weight")
        return weights


def make_mixed_sampler(
    dataset: MixedEmbodimentDataset,
    robot_ratios: dict[str, float],
    num_samples: int | None = None,
    seed: int = 0,
):
    """Build a seeded ``torch.utils.data.WeightedRandomSampler`` for ``dataset``."""
    import torch
    from torch.utils.data import WeightedRandomSampler

    weights = torch.as_tensor(dataset.sample_weights(robot_ratios), dtype=torch.double)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=weights,
        num_samples=int(num_samples if num_samples is not None else len(dataset)),
        replacement=True,
        generator=generator,
    )
