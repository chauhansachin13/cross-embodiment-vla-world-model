"""CPU-only tests for Stage 2 latent world-model head, cosine loss, and frame splitting."""

import pytest
import torch

from xvla.models.world_model_head import (
    LatentWorldModelLoss,
    WorldModelConfig,
    WorldModelHead,
    compute_world_model_loss,
    split_current_and_future_frames,
)


def test_world_model_head_mlp_and_query_shapes():
    expert_hidden = torch.randn(4, 50, 720)
    for head_type in ("mlp", "query"):
        head = WorldModelHead(expert_hidden_size=720, target_dim=960, head_type=head_type)
        pred = head(expert_hidden)
        assert pred.shape == (4, 960)
        assert torch.isfinite(pred).all()

    mlp_2d = WorldModelHead(expert_hidden_size=720, target_dim=960, head_type="mlp")
    assert mlp_2d(torch.randn(4, 720)).shape == (4, 960)


def test_cosine_loss_values_and_stop_gradient():
    target = torch.randn(3, 16, 64, requires_grad=True)
    pooled_target = target.detach().mean(dim=1)

    identical = pooled_target.clone().requires_grad_(True)
    loss_same, metrics_same = compute_world_model_loss(identical, target)
    assert loss_same.item() == pytest.approx(0.0, abs=1e-5)
    assert metrics_same["world_model_cosine"] == pytest.approx(1.0, abs=1e-5)

    opposite = (-pooled_target).clone().requires_grad_(True)
    loss_opp, _ = compute_world_model_loss(opposite, target)
    assert loss_opp.item() == pytest.approx(2.0, abs=1e-5)

    # Gradients must flow to pred_z only, never to target_z.
    pred = torch.randn(3, 64, requires_grad=True)
    loss, _ = compute_world_model_loss(pred, target)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert target.grad is None


def test_valid_mask_handles_partial_and_all_padded_targets():
    pred = torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])  # sample 0 matches (loss 0), sample 1 opposite (loss 2)

    loss_valid, metrics = compute_world_model_loss(pred, target, valid_mask=torch.tensor([True, False]))
    assert loss_valid.item() == pytest.approx(0.0, abs=1e-6)
    assert metrics["world_model_valid_frac"] == pytest.approx(0.5)

    loss_none, metrics_none = compute_world_model_loss(pred, target, valid_mask=torch.tensor([False, False]))
    assert loss_none.item() == pytest.approx(0.0, abs=1e-6)
    assert metrics_none["world_model_valid_frac"] == pytest.approx(0.0)
    loss_none.backward()
    assert pred.grad is not None and torch.all(pred.grad == 0)


def test_latent_world_model_loss_composition():
    head = WorldModelHead(expert_hidden_size=32, target_dim=16, head_type="mlp")
    criterion = LatentWorldModelLoss(head, loss_weight=0.5)
    action_loss = torch.tensor(1.25, requires_grad=True)
    expert_hidden = torch.randn(2, 10, 32, requires_grad=True)
    target = torch.randn(2, 16)

    total, metrics = criterion(action_loss, expert_hidden, target)
    assert total.item() == pytest.approx(1.25 + 0.5 * metrics["world_model_loss"], abs=1e-5)
    total.backward()
    assert action_loss.grad.item() == pytest.approx(1.0)
    assert expert_hidden.grad is not None and expert_hidden.grad.abs().sum() > 0


def test_split_current_and_future_frames_never_leaks_future():
    cur_main = torch.full((2, 3, 8, 8), 0.1)
    fut_main = torch.full((2, 3, 8, 8), 0.9)
    cam_seq = torch.stack([cur_main, fut_main], dim=1)  # (B=2, T=2, C, H, W)
    wrist = torch.full((2, 1, 3, 8, 8), 0.5)
    batch = {
        "observation.images.image": cam_seq,
        "observation.images.image_is_pad": torch.tensor([[False, False], [False, True]]),
        "observation.images.image2": wrist,
        "observation.state": torch.zeros(2, 8),
    }

    policy_batch, future_img, future_valid = split_current_and_future_frames(
        batch, main_camera_key="observation.images.image"
    )
    assert policy_batch["observation.images.image"].shape == (2, 3, 8, 8)
    assert torch.allclose(policy_batch["observation.images.image"], cur_main)
    assert policy_batch["observation.images.image2"].shape == (2, 3, 8, 8)
    assert future_img is not None and torch.allclose(future_img, fut_main)
    assert future_valid is not None and future_valid.tolist() == [True, False]


def test_world_model_config_validation():
    cfg = WorldModelConfig.from_dict({"loss_weight": 0.1, "horizon_steps": 50, "head_type": "query"})
    assert cfg.enabled is True
    assert cfg.head_type == "query"
