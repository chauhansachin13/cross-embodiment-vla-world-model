"""Latent world-model head, cosine objective, and SmolVLA wrapper (PLAN.md, Stage 2).

Follows FLARE (Zheng et al., CoRL 2025): a lightweight prediction head reads the action expert's
hidden states and predicts the frozen SmolVLM2 vision-encoder embedding of the main camera frame
at time t + H. Total loss = flow-matching action loss + lambda * (1 - cos(z_hat, stop_grad(z))).

Pure PyTorch modules (`WorldModelHead`, `compute_world_model_loss`, `LatentWorldModelLoss`,
`split_current_and_future_frames`) import only `torch` so CPU unit tests need no LeRobot install.
The LeRobot policy wrapper (`WorldModelSmolVLAWrapper`) imports `lerobot` lazily at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

HeadType = Literal["mlp", "query"]
HEAD_TYPES: tuple[str, ...] = ("mlp", "query")


@dataclass(frozen=True)
class WorldModelConfig:
    """Configuration for the Stage 2 auxiliary latent world-model objective."""

    enabled: bool = False
    loss_weight: float = 0.0
    horizon_steps: int = 50
    head_type: HeadType = "mlp"
    hidden_dim: int | None = None
    dropout: float = 0.0
    main_camera_key: str | None = None

    def __post_init__(self) -> None:
        if self.loss_weight < 0:
            raise ValueError(f"loss_weight must be non-negative, got {self.loss_weight}")
        if self.horizon_steps < 0:
            raise ValueError(f"horizon_steps must be non-negative, got {self.horizon_steps}")
        if self.head_type not in HEAD_TYPES:
            raise ValueError(f"Unknown head_type {self.head_type!r}; expected one of {HEAD_TYPES}")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> WorldModelConfig:
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", data.get("loss_weight", 0.0) > 0)),
            loss_weight=float(data.get("loss_weight", 0.0)),
            horizon_steps=int(data.get("horizon_steps", 50)),
            head_type=data.get("head_type", "mlp"),
            hidden_dim=int(data["hidden_dim"]) if data.get("hidden_dim") is not None else None,
            dropout=float(data.get("dropout", 0.0)),
            main_camera_key=data.get("main_camera_key"),
        )


def _pick_num_heads(dim: int, max_heads: int = 8) -> int:
    for heads in range(min(max_heads, dim), 0, -1):
        if dim % heads == 0:
            return heads
    return 1


class WorldModelHead(nn.Module):
    """Predict the pooled future visual embedding z_{t+H} from action-expert hidden states.

    Supports:
    - ``"mlp"``: mean-pool the expert sequence ``(B, chunk_size, D_expert)`` and map through a
      LayerNorm + 2-layer SiLU MLP to ``D_target``.
    - ``"query"``: attend a learned future-query token over the expert sequence before the MLP.
    """

    def __init__(
        self,
        expert_hidden_size: int,
        target_dim: int,
        hidden_dim: int | None = None,
        head_type: HeadType = "mlp",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if head_type not in HEAD_TYPES:
            raise ValueError(f"Unknown head_type {head_type!r}; expected one of {HEAD_TYPES}")
        self.expert_hidden_size = int(expert_hidden_size)
        self.target_dim = int(target_dim)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else self.expert_hidden_size
        self.head_type = head_type

        self.in_norm = nn.LayerNorm(self.expert_hidden_size)
        if head_type == "query":
            self.future_query = nn.Parameter(torch.randn(1, 1, self.expert_hidden_size) * 0.02)
            self.query_attn = nn.MultiheadAttention(
                embed_dim=self.expert_hidden_size,
                num_heads=_pick_num_heads(self.expert_hidden_size),
                dropout=dropout,
                batch_first=True,
            )
        else:
            self.future_query = None
            self.query_attn = None

        self.mlp = nn.Sequential(
            nn.Linear(self.expert_hidden_size, self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.target_dim),
        )

    def pool_features(self, expert_hidden: Tensor) -> Tensor:
        """Reduce ``(B, chunk_size, D)`` (or pass through ``(B, D)``) to ``(B, D)``."""
        x = expert_hidden.float()
        if x.ndim == 2:
            return self.in_norm(x)
        if x.ndim != 3:
            raise ValueError(f"Expected 2D or 3D expert hidden states, got shape {tuple(x.shape)}")
        if self.head_type == "query":
            assert self.future_query is not None and self.query_attn is not None
            kv = self.in_norm(x)
            query = self.future_query.expand(x.shape[0], -1, -1)
            pooled, _ = self.query_attn(query, kv, kv, need_weights=False)
            return pooled.squeeze(1)
        return self.in_norm(x.mean(dim=1))

    def forward(self, expert_hidden: Tensor) -> Tensor:
        return self.mlp(self.pool_features(expert_hidden))


def pool_target_embedding(target_emb: Tensor) -> Tensor:
    """Mean-pool vision patch tokens ``(B, N, D)`` -> ``(B, D)`` and detach gradients."""
    z = target_emb.detach().float()
    if z.ndim == 3:
        z = z.mean(dim=1)
    elif z.ndim != 2:
        raise ValueError(f"Expected 2D or 3D target embedding, got shape {tuple(z.shape)}")
    return z


def compute_world_model_loss(
    pred_z: Tensor,
    target_z: Tensor,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Compute ``1 - cos(pred_z, stop_grad(target_z))`` averaged over valid samples."""
    pred = pred_z.float()
    target = pool_target_embedding(target_z)
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred_z {tuple(pred.shape)} vs target_z {tuple(target.shape)}")

    cos_sim = F.cosine_similarity(pred, target, dim=-1)
    per_sample = 1.0 - cos_sim

    if valid_mask is None:
        loss = per_sample.mean()
        mean_cos = cos_sim.mean()
        valid_frac = 1.0
    else:
        mask = valid_mask.to(device=per_sample.device, dtype=torch.float32).reshape(-1)
        if mask.shape[0] != per_sample.shape[0]:
            raise ValueError(
                f"valid_mask length {mask.shape[0]} does not match batch size {per_sample.shape[0]}"
            )
        denom = mask.sum()
        valid_frac = float(mask.mean().item())
        if float(denom.item()) > 0.0:
            loss = (per_sample * mask).sum() / denom
            mean_cos = (cos_sim * mask).sum() / denom
        else:
            # Keep graph connectivity with zero gradient when every target frame was padded.
            loss = (per_sample * 0.0).sum()
            mean_cos = per_sample.new_zeros(())

    metrics = {
        "world_model_loss": float(loss.detach().item()),
        "world_model_cosine": float(mean_cos.detach().item()),
        "world_model_valid_frac": valid_frac,
    }
    return loss, metrics


class LatentWorldModelLoss(nn.Module):
    """Combine flow-matching action loss with weighted latent world-model cosine loss."""

    def __init__(self, head: WorldModelHead, loss_weight: float) -> None:
        super().__init__()
        if loss_weight < 0:
            raise ValueError(f"loss_weight must be non-negative, got {loss_weight}")
        self.head = head
        self.loss_weight = float(loss_weight)

    def forward(
        self,
        action_loss: Tensor,
        expert_hidden: Tensor,
        target_embedding: Tensor,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        pred_z = self.head(expert_hidden)
        wm_loss, metrics = compute_world_model_loss(pred_z, target_embedding, valid_mask=valid_mask)
        total_loss = action_loss + self.loss_weight * wm_loss
        metrics["action_loss"] = float(action_loss.detach().item())
        metrics["world_model_weight"] = self.loss_weight
        metrics["loss"] = float(total_loss.detach().item())
        return total_loss, metrics


def split_current_and_future_frames(
    batch: dict[str, Any],
    main_camera_key: str,
) -> tuple[dict[str, Any], Tensor | None, Tensor | None]:
    """Separate current observations (index 0) from future target frame (index -1).

    LeRobot's ``SmolVLAPolicy.prepare_images`` reads ``batch[key][:, -1]`` when a camera has a time
    dimension. When ``image_observation_delta_indices = [0, H]``, index ``-1`` is frame ``t + H``;
    passing it directly to ``SmolVLAPolicy`` would leak the future frame into the policy input.
    This helper replaces every 5D image tensor in the policy batch with its ``[:, 0]`` slice and
    returns ``(policy_batch, future_image, future_valid_mask)``.
    """
    policy_batch = dict(batch)
    future_image: Tensor | None = None
    future_valid: Tensor | None = None

    for key, value in list(batch.items()):
        if not isinstance(value, Tensor) or value.ndim != 5:
            continue
        if value.shape[1] < 2:
            policy_batch[key] = value[:, 0]
            continue
        policy_batch[key] = value[:, 0]
        if key == main_camera_key:
            future_image = value[:, -1]
            pad_key = f"{key}_is_pad"
            pad = batch.get(pad_key)
            if isinstance(pad, Tensor) and pad.ndim == 2 and pad.shape[1] >= 2:
                future_valid = ~pad[:, -1].bool()
        pad_key = f"{key}_is_pad"
        if pad_key in batch and isinstance(batch[pad_key], Tensor) and batch[pad_key].ndim == 2:
            policy_batch[pad_key] = batch[pad_key][:, 0]

    # Support explicit target tensor attached by Stage 3 MixedEmbodimentDataset.
    if future_image is None and isinstance(batch.get("world_model_target_image"), Tensor):
        future_image = batch["world_model_target_image"]
        if isinstance(batch.get("world_model_target_valid"), Tensor):
            future_valid = batch["world_model_target_valid"].bool()

    return policy_batch, future_image, future_valid


def preprocess_image_for_siglip(
    image: Tensor,
    resize_imgs_with_padding: tuple[int, int] | None,
) -> Tensor:
    """Match SmolVLAPolicy.prepare_images preprocessing (float [0,1] -> resize_with_pad -> [-1,1])."""
    from lerobot.policies.common.vla_utils import resize_with_pad

    img = image
    if img.dtype == torch.uint8:
        img = img.to(torch.float32) / 255.0
    if resize_imgs_with_padding is not None:
        img = resize_with_pad(
            img,
            resize_imgs_with_padding[1],
            resize_imgs_with_padding[0],
            pad_value=0,
        )
    return img * 2.0 - 1.0


def resolve_main_camera_key(image_features: dict[str, Any], configured: str | None = None) -> str:
    """Pick the main third-person camera key from policy image_features."""
    if configured is not None:
        if configured not in image_features:
            raise ValueError(
                f"Configured world_model.main_camera_key={configured!r} not in {sorted(image_features)}"
            )
        return configured
    for preferred in ("observation.images.image", "observation.image"):
        if preferred in image_features:
            return preferred
    for key in sorted(image_features):
        if "empty_camera" not in key:
            return key
    raise ValueError("Cannot infer main_camera_key: no non-empty camera found in image_features")


class WorldModelSmolVLAWrapper(nn.Module):
    """Wrap a LeRobot ``SmolVLAPolicy`` with a Stage 2 ``WorldModelHead`` without editing LeRobot.

    - Uses a non-invasive forward pre-hook on ``base_policy.model.action_out_proj`` (or a custom
      action head's output layer) to capture ``suffix_out`` ``(B, chunk_size, expert_hidden_size)``.
    - Splits ``[t, t + H]`` image tensors so the policy never sees frame ``t + H``.
    - Encodes frame ``t + H`` with ``base_policy.model.vlm_with_expert.embed_image`` under
      ``torch.no_grad()`` as the stop-gradient latent target.
    - Forwards ``select_action``, ``predict_action_chunk``, ``reset``, and ``config`` directly to
      ``base_policy`` so closed-loop evaluation works identically to stock SmolVLA.
    """

    def __init__(
        self,
        base_policy: Any,
        wm_config: WorldModelConfig,
        action_out_module: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.base_policy = base_policy
        self.wm_config = wm_config
        self.config = base_policy.config
        self.main_camera_key = resolve_main_camera_key(
            base_policy.config.image_features, wm_config.main_camera_key
        )
        self.world_model_head: WorldModelHead | None = None
        self.wm_loss_fn: LatentWorldModelLoss | None = None
        self._captured_expert_hidden: Tensor | None = None
        self._hook_handle = None
        if wm_config.enabled and wm_config.loss_weight > 0:
            vlm_with_expert = base_policy.model.vlm_with_expert
            expert_dim = int(vlm_with_expert.expert_hidden_size)
            target_dim = int(vlm_with_expert.config.text_config.hidden_size)

            self.world_model_head = WorldModelHead(
                expert_hidden_size=expert_dim,
                target_dim=target_dim,
                hidden_dim=wm_config.hidden_dim,
                head_type=wm_config.head_type,
                dropout=wm_config.dropout,
            )
            self.wm_loss_fn = LatentWorldModelLoss(
                self.world_model_head, loss_weight=wm_config.loss_weight
            )
            hook_target = (
                action_out_module if action_out_module is not None else base_policy.model.action_out_proj
            )
            self._hook_handle = hook_target.register_forward_pre_hook(self._capture_expert_hidden)

    def _capture_expert_hidden(self, _module: nn.Module, inputs: tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], Tensor):
            self._captured_expert_hidden = inputs[0]

    @torch.no_grad()
    def encode_future_target(self, future_image: Tensor) -> Tensor:
        """Compute pooled frozen SmolVLM2 embedding of ``future_image``."""
        img = preprocess_image_for_siglip(future_image, self.config.resize_imgs_with_padding)
        vlm_with_expert = self.base_policy.model.vlm_with_expert
        emb = vlm_with_expert.embed_image(img)
        emb_dim = emb.shape[-1]
        emb = emb * torch.tensor(emb_dim**0.5, dtype=emb.dtype, device=emb.device)
        return pool_target_embedding(emb)

    def forward(self, batch: dict[str, Any], **kwargs: Any) -> tuple[Tensor, dict[str, float]]:
        policy_batch, future_image, future_valid = split_current_and_future_frames(
            batch, self.main_camera_key
        )
        self._captured_expert_hidden = None
        action_loss, loss_dict = self.base_policy(policy_batch, **kwargs)

        if not self.wm_config.enabled or self.wm_config.loss_weight == 0.0:
            loss_dict["action_loss"] = float(action_loss.detach().item())
            loss_dict["world_model_loss"] = 0.0
            loss_dict["world_model_weight"] = float(self.wm_config.loss_weight)
            return action_loss, loss_dict

        if future_image is None:
            raise ValueError(
                f"World-model loss is enabled (lambda={self.wm_config.loss_weight}, "
                f"H={self.wm_config.horizon_steps}), but batch has no future frame for {self.main_camera_key!r}."
            )
        if self._captured_expert_hidden is None:
            raise RuntimeError("Forward hook did not capture action-expert hidden states.")

        target_z = self.encode_future_target(future_image)
        total_loss, wm_metrics = self.wm_loss_fn(
            action_loss=action_loss,
            expert_hidden=self._captured_expert_hidden,
            target_embedding=target_z,
            valid_mask=future_valid,
        )
        loss_dict.update(wm_metrics)
        return total_loss, loss_dict

    def reset(self) -> None:
        self.base_policy.reset()

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        return self.base_policy.select_action(batch, **kwargs)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        return self.base_policy.predict_action_chunk(batch, **kwargs)

    def save_pretrained(self, save_directory: Any) -> None:
        """Save SmolVLA checkpoint and sidecar ``world_model_head.pt`` in the same folder."""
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
