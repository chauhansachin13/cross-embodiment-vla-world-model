"""Cross-embodiment conditioning strategies, masked loss, and per-robot heads (PLAN.md, Stage 3).

Supports the four strategies compared in Stage 3:
- ``naive``: naive zero-padding (`layout="naive"`), unmasked flow-matching loss, no robot tag.
- ``aligned_masked``: aligned 7-D layout (`layout="aligned"`), per-sample `action_mask` in loss.
- ``aligned_masked_tag``: aligned + masked + `robot: franka` / `robot: sawyer` tag in instruction.
- ``per_robot_heads`` (stretch goal): aligned + masked + tag + separate per-robot
  `action_in_proj` and `action_out_proj` layers indexed by `robot_id`.

Pure PyTorch helpers (`ConditioningStrategy`, `masked_flow_matching_loss`, `PerRobotLinear`) run on
CPU without LeRobot installed; `CrossEmbodimentSmolVLAWrapper` imports `lerobot` lazily at runtime.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from xvla.data.mixed_embodiment import ROBOT_IDS, UNIFIED_ACTION_DIM, Layout
from xvla.models.world_model_head import (
    LatentWorldModelLoss,
    WorldModelConfig,
    WorldModelHead,
    pool_target_embedding,
    preprocess_image_for_siglip,
    resolve_main_camera_key,
    split_current_and_future_frames,
)


@dataclass(frozen=True)
class ConditioningStrategy:
    name: str
    layout: Layout
    mask_action_loss: bool
    use_robot_tag: bool
    per_robot_heads: bool = False


STRATEGIES: dict[str, ConditioningStrategy] = {
    "naive": ConditioningStrategy(
        name="naive",
        layout="naive",
        mask_action_loss=False,
        use_robot_tag=False,
        per_robot_heads=False,
    ),
    "aligned_masked": ConditioningStrategy(
        name="aligned_masked",
        layout="aligned",
        mask_action_loss=True,
        use_robot_tag=False,
        per_robot_heads=False,
    ),
    "aligned_masked_tag": ConditioningStrategy(
        name="aligned_masked_tag",
        layout="aligned",
        mask_action_loss=True,
        use_robot_tag=True,
        per_robot_heads=False,
    ),
    "per_robot_heads": ConditioningStrategy(
        name="per_robot_heads",
        layout="aligned",
        mask_action_loss=True,
        use_robot_tag=True,
        per_robot_heads=True,
    ),
}


def get_strategy(name: str, overrides: dict[str, Any] | None = None) -> ConditioningStrategy:
    try:
        base = STRATEGIES[name]
    except KeyError as err:
        raise ValueError(f"Unknown strategy {name!r}; expected one of {sorted(STRATEGIES)}") from err
    if not overrides:
        return base
    return ConditioningStrategy(
        name=base.name,
        layout=overrides.get("layout", base.layout),
        mask_action_loss=bool(overrides.get("mask_action_loss", base.mask_action_loss)),
        use_robot_tag=bool(overrides.get("use_robot_tag", base.use_robot_tag)),
        per_robot_heads=bool(overrides.get("per_robot_heads", base.per_robot_heads)),
    )


def masked_flow_matching_loss(
    losses: Tensor,
    action_mask: Tensor | None = None,
    action_is_pad: Tensor | None = None,
    active_action_dim: int = UNIFIED_ACTION_DIM,
    reduction: str = "mean",
) -> Tensor:
    """Apply per-robot `action_mask` and episode-boundary `action_is_pad` to flow-matching MSE.

    Args:
        losses: Elementwise MSE tensor of shape ``(B, chunk_size, max_action_dim)``.
        action_mask: Boolean/float mask of shape ``(B, active_action_dim)`` or ``(B, T, active_action_dim)``.
        action_is_pad: Optional boolean tensor ``(B, chunk_size)`` where True marks padded frames.
        active_action_dim: Number of shared layout dimensions (default 7).
        reduction: ``"mean"`` for scalar loss or ``"none"`` for per-sample ``(B,)`` loss.
    """
    if losses.ndim != 3:
        raise ValueError(f"Expected 3D losses (B, T, D), got shape {tuple(losses.shape)}")
    active = losses[:, :, :active_action_dim].float()
    weight = torch.ones_like(active, dtype=torch.float32)

    if action_mask is not None:
        am = action_mask.to(device=active.device, dtype=torch.float32)
        if am.ndim == 2:
            am = am[:, None, :]
        elif am.ndim != 3:
            raise ValueError(f"Expected 2D or 3D action_mask, got shape {tuple(action_mask.shape)}")
        if am.shape[-1] < active_action_dim:
            raise ValueError(f"action_mask dim {am.shape[-1]} < active_action_dim {active_action_dim}")
        weight = weight * am[:, :, :active_action_dim]

    if action_is_pad is not None:
        pad = (~action_is_pad.bool()).to(device=active.device, dtype=torch.float32)
        if pad.ndim != 2:
            raise ValueError(f"Expected 2D action_is_pad (B, T), got shape {tuple(action_is_pad.shape)}")
        weight = weight * pad[:, :, None]

    weighted = active * weight
    if reduction == "none":
        denom = weight.sum(dim=(1, 2))
        safe_denom = denom.clamp_min(1.0)
        per_sample = weighted.sum(dim=(1, 2)) / safe_denom
        return torch.where(denom > 0, per_sample, weighted.sum(dim=(1, 2)) * 0.0)

    if reduction != "mean":
        raise ValueError(f"Unsupported reduction {reduction!r}; expected 'mean' or 'none'")

    denom = weight.sum()
    if float(denom.detach().item()) > 0.0:
        return weighted.sum() / denom
    return weighted.sum() * 0.0


class PerRobotLinear(nn.Module):
    """Per-robot linear layer routing each sample in a batch via its `robot_id`.

    Copies weights from `template` (if given) so all robots start from the same initialization.
    During mixed-batch forward passes, gradients for sample `i` flow strictly to `heads[robot_id[i]]`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_robots: int = len(ROBOT_IDS),
        bias: bool = True,
        template: nn.Linear | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_robots = int(num_robots)
        if template is not None:
            self.heads = nn.ModuleList([copy.deepcopy(template) for _ in range(self.num_robots)])
        else:
            self.heads = nn.ModuleList(
                [nn.Linear(self.in_features, self.out_features, bias=bias) for _ in range(self.num_robots)]
            )
        self._active_robot_ids: Tensor | None = None

    def set_active_robot_ids(self, robot_ids: Tensor | None) -> None:
        self._active_robot_ids = robot_ids

    def forward(self, x: Tensor, robot_ids: Tensor | None = None) -> Tensor:
        ids = robot_ids if robot_ids is not None else self._active_robot_ids
        if ids is None:
            raise RuntimeError("PerRobotLinear requires robot_ids or set_active_robot_ids() before forward")
        ids_1d = ids.to(device=x.device, dtype=torch.long).reshape(-1)
        if ids_1d.shape[0] == 1 and x.shape[0] > 1:
            ids_1d = ids_1d.expand(x.shape[0])
        if ids_1d.shape[0] != x.shape[0]:
            raise ValueError(f"robot_ids batch length {ids_1d.shape[0]} != input batch {x.shape[0]}")

        first = int(ids_1d[0].item())
        if bool((ids_1d == first).all().item()):
            return self.heads[first](x)

        sample_out = self.heads[0](x[:1])
        out = x.new_zeros((*x.shape[:-1], self.out_features), dtype=sample_out.dtype)
        for r_idx in range(self.num_robots):
            mask = ids_1d == r_idx
            if bool(mask.any().item()):
                out[mask] = self.heads[r_idx](x[mask]).to(dtype=out.dtype)
        return out


class CrossEmbodimentSmolVLAWrapper(nn.Module):
    """Wrap LeRobot's ``SmolVLAPolicy`` for Stage 3 cross-embodiment training (and optional Stage 2 WM).

    Features:
    - Applies per-sample ``action_mask`` inside the flow-matching loss without modifying LeRobot.
    - Optionally swaps ``action_in_proj`` and ``action_out_proj`` for ``PerRobotLinear`` layers.
    - Optionally computes the Stage 2 FLARE-style latent world-model loss on the main camera.
    - Logs per-robot loss breakdown (``loss_franka``, ``loss_sawyer``) alongside total ``loss``.
    """

    def __init__(
        self,
        base_policy: Any,
        strategy: ConditioningStrategy,
        wm_config: WorldModelConfig | None = None,
        active_action_dim: int = UNIFIED_ACTION_DIM,
    ) -> None:
        super().__init__()
        self.base_policy = base_policy
        self.strategy = strategy
        self.config = base_policy.config
        self.active_action_dim = int(active_action_dim)
        self.wm_config = wm_config if wm_config is not None else WorldModelConfig()

        self.per_robot_in: PerRobotLinear | None = None
        self.per_robot_out: PerRobotLinear | None = None
        if strategy.per_robot_heads:
            old_in = base_policy.model.action_in_proj
            old_out = base_policy.model.action_out_proj
            self.per_robot_in = PerRobotLinear(
                old_in.in_features, old_in.out_features, template=old_in
            )
            self.per_robot_out = PerRobotLinear(
                old_out.in_features, old_out.out_features, template=old_out
            )
            base_policy.model.action_in_proj = self.per_robot_in
            base_policy.model.action_out_proj = self.per_robot_out

        self.world_model_head: WorldModelHead | None = None
        self.wm_loss_fn: LatentWorldModelLoss | None = None
        self._captured_expert_hidden: Tensor | None = None
        self._hook_handle = None
        if self.wm_config.enabled and self.wm_config.loss_weight > 0:
            vlm_with_expert = base_policy.model.vlm_with_expert
            self.main_camera_key = resolve_main_camera_key(
                base_policy.config.image_features, self.wm_config.main_camera_key
            )
            self.world_model_head = WorldModelHead(
                expert_hidden_size=int(vlm_with_expert.expert_hidden_size),
                target_dim=int(vlm_with_expert.config.text_config.hidden_size),
                hidden_dim=self.wm_config.hidden_dim,
                head_type=self.wm_config.head_type,
                dropout=self.wm_config.dropout,
            )
            self.wm_loss_fn = LatentWorldModelLoss(self.world_model_head, self.wm_config.loss_weight)
            self._hook_handle = base_policy.model.action_out_proj.register_forward_pre_hook(
                self._capture_expert_hidden
            )
        else:
            self.main_camera_key = "observation.images.image"

    def _capture_expert_hidden(self, _module: nn.Module, inputs: tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], Tensor):
            self._captured_expert_hidden = inputs[0]

    def _set_robot_ids(self, robot_ids: Tensor | None) -> None:
        if self.per_robot_in is not None:
            self.per_robot_in.set_active_robot_ids(robot_ids)
        if self.per_robot_out is not None:
            self.per_robot_out.set_active_robot_ids(robot_ids)

    @torch.no_grad()
    def encode_future_target(self, future_image: Tensor) -> Tensor:
        img = preprocess_image_for_siglip(future_image, self.config.resize_imgs_with_padding)
        emb = self.base_policy.model.vlm_with_expert.embed_image(img)
        emb_dim = emb.shape[-1]
        emb = emb * torch.tensor(emb_dim**0.5, dtype=emb.dtype, device=emb.device)
        return pool_target_embedding(emb)

    def forward(
        self,
        batch: dict[str, Any],
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        policy_batch, future_image, future_valid = split_current_and_future_frames(
            batch, self.main_camera_key
        )
        robot_ids = policy_batch.get("robot_id")
        self._captured_expert_hidden = None
        self._set_robot_ids(robot_ids)
        try:
            images, img_masks = self.base_policy.prepare_images(policy_batch)
            state = self.base_policy.prepare_state(policy_batch)
            lang_tokens = policy_batch[OBS_LANGUAGE_TOKENS]
            lang_masks = policy_batch[OBS_LANGUAGE_ATTENTION_MASK]
            actions = self.base_policy.prepare_action(policy_batch)
            raw_losses = self.base_policy.model.forward(
                images, img_masks, lang_tokens, lang_masks, state, actions, noise, time
            )
        finally:
            self._set_robot_ids(None)

        action_mask = policy_batch.get("action_mask") if self.strategy.mask_action_loss else None
        action_is_pad = policy_batch.get("action_is_pad")
        action_loss = masked_flow_matching_loss(
            raw_losses,
            action_mask=action_mask,
            action_is_pad=action_is_pad,
            active_action_dim=self.active_action_dim,
            reduction="mean",
        )
        loss_dict: dict[str, float] = {"action_loss": float(action_loss.detach().item())}

        if isinstance(robot_ids, Tensor):
            with torch.no_grad():
                per_sample = masked_flow_matching_loss(
                    raw_losses,
                    action_mask=action_mask,
                    action_is_pad=action_is_pad,
                    active_action_dim=self.active_action_dim,
                    reduction="none",
                )
                ids_1d = robot_ids.reshape(-1)
                for name, rid in ROBOT_IDS.items():
                    rmask = ids_1d == rid
                    loss_dict[f"frac_{name}"] = float(rmask.float().mean().item())
                    if bool(rmask.any().item()):
                        loss_dict[f"loss_{name}"] = float(per_sample[rmask].mean().item())

        total_loss = action_loss
        if self.wm_loss_fn is not None:
            if future_image is None:
                raise ValueError("World-model loss enabled, but batch has no future target image")
            if self._captured_expert_hidden is None:
                raise RuntimeError("Forward hook did not capture action-expert hidden states")
            target_z = self.encode_future_target(future_image)
            total_loss, wm_metrics = self.wm_loss_fn(
                action_loss=action_loss,
                expert_hidden=self._captured_expert_hidden,
                target_embedding=target_z,
                valid_mask=future_valid,
            )
            loss_dict.update(wm_metrics)

        loss_dict["loss"] = float(total_loss.detach().item())
        return total_loss, loss_dict

    def reset(self) -> None:
        self.base_policy.reset()

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        self._set_robot_ids(batch.get("robot_id"))
        try:
            return self.base_policy.select_action(batch, **kwargs)
        finally:
            self._set_robot_ids(None)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        self._set_robot_ids(batch.get("robot_id"))
        try:
            return self.base_policy.predict_action_chunk(batch, **kwargs)
        finally:
            self._set_robot_ids(None)

    def save_pretrained(self, save_directory: Any) -> None:
        from pathlib import Path

        out = Path(save_directory)
        self.base_policy.save_pretrained(out)
        if self.world_model_head is not None:
            torch.save(
                {
                    "world_model_config": self.wm_config.__dict__,
                    "main_camera_key": self.main_camera_key,
                    "state_dict": self.world_model_head.state_dict(),
                },
                out / "world_model_head.pt",
            )
