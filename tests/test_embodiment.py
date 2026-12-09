"""CPU-only tests for Stage 3 mixed-embodiment data, weighted sampling, loss masking, per-robot heads, and rollout."""

from collections import Counter

import numpy as np
import pytest
import torch

from xvla.data import mixed_embodiment as me
from xvla.eval.rollout import (
    adapt_env_observation,
    preserve_extra_batch_keys,
    summarize_rollout_results,
    unified_to_robot_action,
)
from xvla.models.embodiment import PerRobotLinear, get_strategy, masked_flow_matching_loss


class _TinyDataset:
    def __init__(self, robot: str, n: int, h: int, w: int, has_future: bool = False) -> None:
        self.robot = robot
        self.n = n
        self.num_episodes = max(1, n // 5)
        self.h = h
        self.w = w
        self.has_future = has_future

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(idx + (100 if self.robot == "sawyer" else 0))
        if self.robot == "franka":
            img = (rng.integers(0, 255, size=(3, self.h, self.w), dtype=np.uint8))
            wrist = (rng.integers(0, 255, size=(3, self.h, self.w), dtype=np.uint8))
            if self.has_future:
                img = np.stack([img, img], axis=0)
            return {
                "observation.images.image": torch.from_numpy(img),
                "observation.images.image2": torch.from_numpy(wrist),
                "observation.state": torch.arange(8, dtype=torch.float32) + idx,
                "action": torch.ones((5, 7), dtype=torch.float32) * (idx + 1),
                "action_is_pad": torch.tensor([False, False, False, True, True]),
                "task": f"franka task {idx}",
            }
        img = rng.integers(0, 255, size=(3, self.h, self.w), dtype=np.uint8)
        if self.has_future:
            img = np.stack([img, img], axis=0)
        return {
            "observation.image": torch.from_numpy(img),
            "observation.state": torch.tensor([1.0, 2.0, 3.0, 0.5], dtype=torch.float32),
            "action": torch.tensor([[2.0, -4.0, 6.0, 0.8]] * 5, dtype=torch.float32),
            "action_is_pad": torch.zeros(5, dtype=torch.bool),
            "task": f"sawyer task {idx}",
        }


def _make_stats(robot: str) -> me.RobotStats:
    spec = me.get_robot(robot)
    return me.RobotStats(
        robot=robot,
        state_mean=np.zeros(spec.state_dim, dtype=np.float32),
        state_std=np.full(spec.state_dim, 2.0, dtype=np.float32),
        action_mean=np.zeros(spec.action_dim, dtype=np.float32),
        action_std=np.full(spec.action_dim, 2.0, dtype=np.float32),
    )


def test_robot_stats_round_trip():
    stats = me.RobotStats(
        robot="sawyer",
        state_mean=np.array([1.0, 2.0, 3.0, 0.5]),
        state_std=np.array([2.0, 4.0, 0.0, 0.5]),
        action_mean=np.array([0.0, 1.0, -1.0, 0.2]),
        action_std=np.array([10.0, 5.0, 2.0, 0.4]),
    )
    restored = me.RobotStats.from_dict(stats.to_dict())
    raw = torch.tensor([[10.0, 6.0, 1.0, 0.6]], dtype=torch.float32)
    normed = restored.normalize_action(raw)
    unnormed = restored.unnormalize_action(normed)
    assert torch.allclose(unnormed, raw, atol=1e-5)


def test_embodiment_adapter_aligns_cameras_masks_and_tags():
    franka_stats = _make_stats("franka")
    sawyer_stats = _make_stats("sawyer")
    ds_lib = _TinyDataset("franka", 2, 256, 256, has_future=True)
    ds_mw = _TinyDataset("sawyer", 2, 480, 480, has_future=False)

    f_item = me.EmbodimentAdapter("franka", "aligned", True, franka_stats).adapt_sample(ds_lib[0])
    s_item = me.EmbodimentAdapter("sawyer", "aligned", True, sawyer_stats).adapt_sample(ds_mw[0])

    assert f_item["observation.images.image"].shape == (3, 256, 256)
    assert s_item["observation.images.image"].shape == (3, 256, 256)
    assert f_item["observation.images.image2_padding_mask"].item() is True
    assert s_item["observation.images.image2_padding_mask"].item() is False
    assert torch.all(s_item["observation.images.image2"] == 0)
    assert f_item["robot_id"].item() == 0 and s_item["robot_id"].item() == 1
    assert f_item["task"].startswith("robot: franka | ")
    assert s_item["task"].startswith("robot: sawyer | ")
    assert s_item["action_mask"].tolist() == [True, True, True, False, False, False, True]
    assert torch.allclose(s_item["action"][0, 6], torch.tensor(0.4))  # 0.8 / std=2.0
    assert "world_model_target_image" in f_item


def test_mixed_sampler_respects_robot_ratios_and_scripted_weights():
    ds_f = _TinyDataset("franka", 90, 32, 32)
    ds_mw = _TinyDataset("sawyer", 10, 32, 32)
    ds_mw_extra = _TinyDataset("sawyer", 20, 32, 32)

    mixed_w0 = me.MixedEmbodimentDataset(
        [
            me.DatasetSource("libero", "franka", ds_f, source_weight=1.0),
            me.DatasetSource("mw_base", "sawyer", ds_mw, source_weight=1.0),
            me.DatasetSource("mw_scripted", "sawyer", ds_mw_extra, source_weight=0.0),
        ]
    )
    w0 = mixed_w0.sample_weights({"franka": 1.0, "sawyer": 1.0})
    assert np.all(w0[100:] == 0.0)
    assert w0[:90].sum() == pytest.approx(w0[90:100].sum())

    mixed_3_1 = me.MixedEmbodimentDataset(
        [
            me.DatasetSource("libero", "franka", ds_f, source_weight=1.0),
            me.DatasetSource("mw_base", "sawyer", ds_mw, source_weight=1.0),
            me.DatasetSource("mw_scripted", "sawyer", ds_mw_extra, source_weight=0.5),
        ]
    )
    sampler = me.make_mixed_sampler(mixed_3_1, {"franka": 3.0, "sawyer": 1.0}, num_samples=4000, seed=42)
    counts = Counter(int(mixed_3_1[i]["robot_id"]) for i in list(sampler))
    franka_frac = counts[0] / 4000.0
    assert 0.72 <= franka_frac <= 0.78


def test_masked_flow_matching_loss_blocks_gradients_on_unused_sawyer_slots():
    pred = torch.zeros((2, 4, 32), requires_grad=True)
    target = torch.tensor(
        [
            [[1, 1, 1, 1, 1, 1, 1] + [100] * 25] * 4,  # Franka: all 7 slots active
            [[1, 1, 1, 999, 999, 999, 1] + [100] * 25] * 4,  # Sawyer: slots 3..5 masked
        ],
        dtype=torch.float32,
    )
    raw_losses = (pred - target) ** 2
    masks = torch.from_numpy(
        np.stack([me.action_mask("franka", "aligned"), me.action_mask("sawyer", "aligned")])
    )

    loss = masked_flow_matching_loss(raw_losses, action_mask=masks)
    # 7*4 active slots for Franka + 4*4 active slots for Sawyer = 44 active entries, each error=1.0
    assert loss.item() == pytest.approx(1.0, abs=1e-5)
    loss.backward()
    # Masked Sawyer rotation slots 3..5 and padding dims 7..31 must have exact zero grad.
    assert torch.all(pred.grad[1, :, 3:6] == 0)
    assert torch.all(pred.grad[:, :, 7:] == 0)
    assert torch.all(pred.grad[1, :, [0, 1, 2, 6]] != 0)


def test_per_robot_linear_isolates_gradients_by_robot_id():
    layer = PerRobotLinear(in_features=4, out_features=7, num_robots=2)
    x = torch.randn(4, 5, 4)
    robot_ids = torch.tensor([0, 0, 0, 0])
    out = layer(x, robot_ids=robot_ids)
    out.sum().backward()
    assert layer.heads[0].weight.grad is not None and layer.heads[0].weight.grad.abs().sum() > 0
    assert layer.heads[1].weight.grad is None

    layer.zero_grad()
    mixed_ids = torch.tensor([0, 1, 0, 1])
    out_mixed = layer(x, robot_ids=mixed_ids)
    # Only supervise robot 1 elements
    (out_mixed[[1, 3]] ** 2).sum().backward()
    assert layer.heads[1].weight.grad.abs().sum() > 0
    assert torch.all(layer.heads[0].weight.grad == 0)


def test_rollout_adapters_and_extra_key_preservation():
    mw_stats = _make_stats("sawyer")
    obs = {
        "observation.image": torch.rand(2, 3, 480, 480),
        "observation.state": torch.tensor([[2.0, 4.0, 6.0, 1.0], [0.0, 0.0, 0.0, 0.0]]),
        "observation.environment_state": torch.zeros(2, 39),
    }
    adapted = adapt_env_observation(
        obs,
        robot="sawyer",
        layout="aligned",
        use_robot_tag=True,
        stats=mw_stats,
        task_descriptions=["Open a drawer", "Press a button"],
        target_image_size=(256, 256),
    )
    assert "observation.environment_state" not in adapted
    assert adapted["observation.images.image"].shape == (2, 3, 256, 256)
    assert adapted["observation.images.image2_padding_mask"].tolist() == [False, False]
    assert adapted["observation.state"].shape == (2, 8)
    assert adapted["observation.state"][0, 6].item() == pytest.approx(0.5)
    assert adapted["task"][0] == "robot: sawyer | Open a drawer"

    unified_act = torch.tensor([[1.0, 2.0, 3.0, 99.0, 99.0, 99.0, 0.5]])
    native = unified_to_robot_action(unified_act, robot="sawyer", layout="aligned", stats=mw_stats)
    np.testing.assert_allclose(native, np.array([[2.0, 4.0, 6.0, 1.0]], dtype=np.float32))

    # Preprocessor stub that strips custom keys, mimicking LeRobot's PolicyProcessorPipeline
    def stripping_preprocessor(batch):
        return {"observation.state": batch["observation.state"]}

    preserved = preserve_extra_batch_keys(stripping_preprocessor, adapted, device="cpu")
    assert "robot_id" in preserved and "observation.images.image2_padding_mask" in preserved

    summary = summarize_rollout_results(
        [{"task_group": "g", "task_id": 0, "n_success": 3, "n_episodes": 10, "pc_success": 30.0, "avg_sum_reward": 1.0}],
        eval_s=12.5,
    )
    assert summary["overall"]["pc_success"] == pytest.approx(30.0)
    assert get_strategy("per_robot_heads").per_robot_heads is True
