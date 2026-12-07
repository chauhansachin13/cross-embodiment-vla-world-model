"""Two-robot data handling.

Done in Stage 0:
- `RobotSpec` for the two robots, read from the datasets' `meta/info.json` and the simulator wrappers.
- Mapping of each robot's own action and state vectors into one shared layout
  (7-D action, 8-D state), the inverse mapping, and per-dimension masks.

Two layouts are supported, because Stage 3 compares them:
- "aligned": dimensions with the same meaning share a slot. Meta-World's end-effector deltas go
  to slots 0-2 and its gripper to slot 6, exactly where LIBERO keeps them. The rotation slots 3-5
  have no Meta-World counterpart and are masked.
- "naive": plain zero-padding at the end. Meta-World's 4 numbers go to slots 0-3, so its gripper
  lands in LIBERO's first rotation slot. This is the baseline the aligned layout must beat.

Planned for Stage 3: the two-robot dataset wrapper (camera slots, robot id, per-robot
normalization statistics) and weighted sampling of the two robots.
"""

from __future__ import annotations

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


def get_robot(robot: str | RobotSpec) -> RobotSpec:
    if isinstance(robot, RobotSpec):
        return robot
    try:
        return ROBOTS[robot]
    except KeyError as err:
        raise ValueError(f"Unknown robot {robot!r}; expected one of {sorted(ROBOTS)}") from err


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
