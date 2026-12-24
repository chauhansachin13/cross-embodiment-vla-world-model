"""Fine-tuning regimes for Stage 4 (expert-only, VLM LoRA, and full fine-tuning).

Supports CPU-only validation of tuning configs (`FineTuningConfig`), parameter freezing/unfreezing,
dtype-preserving state dict loading (`load_policy_state_dict`), and lazy `peft` LoRA injection on
the VLM backbone (`vlm_with_expert.vlm.model.text_model`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

REGIMES = ("expert_only", "vlm_lora", "full")
DEFAULT_LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass(frozen=True)
class FineTuningConfig:
    regime: str = "expert_only"
    freeze_vision_encoder: bool = True
    train_expert_only: bool = True
    use_peft: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    lora_vision: bool = False
    gradient_checkpointing: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> FineTuningConfig:
        if not raw:
            return cls()
        regime = str(raw.get("regime", "expert_only"))
        if regime not in REGIMES:
            raise ValueError(f"Unknown fine_tuning.regime {regime!r}; expected one of {REGIMES}")

        lora_vision = bool(raw.get("lora_vision", False))
        if regime == "expert_only":
            default_freeze_vis = True
            default_expert_only = True
            default_peft = False
        elif regime == "vlm_lora":
            default_freeze_vis = not lora_vision
            # Keep text_model out of forced `.eval()` so LoRA dropout remains active while base VLM weights
            # are explicitly frozen below.
            default_expert_only = False
            default_peft = True
        else:  # full
            default_freeze_vis = False
            default_expert_only = False
            default_peft = False

        raw_targets = raw.get("lora_target_modules", DEFAULT_LORA_TARGET_MODULES)
        if isinstance(raw_targets, str):
            targets = (raw_targets,)
        else:
            targets = tuple(str(x) for x in raw_targets)
        if not targets:
            raise ValueError("fine_tuning.lora_target_modules must be non-empty")

        lora_r = int(raw.get("lora_r", 16))
        lora_alpha = int(raw.get("lora_alpha", 2 * lora_r))
        lora_dropout = float(raw.get("lora_dropout", 0.05))
        if lora_r <= 0 or lora_alpha <= 0:
            raise ValueError(f"lora_r and lora_alpha must be positive, got r={lora_r}, alpha={lora_alpha}")
        if not (0.0 <= lora_dropout < 1.0):
            raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")

        return cls(
            regime=regime,
            freeze_vision_encoder=bool(raw.get("freeze_vision_encoder", default_freeze_vis)),
            train_expert_only=bool(raw.get("train_expert_only", default_expert_only)),
            use_peft=bool(raw.get("use_peft", default_peft)),
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=targets,
            lora_vision=lora_vision,
            gradient_checkpointing=bool(raw.get("gradient_checkpointing", False)),
        )

    def policy_overrides(self) -> dict[str, Any]:
        return {
            "freeze_vision_encoder": self.freeze_vision_encoder,
            "train_expert_only": self.train_expert_only,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "freeze_vision_encoder": self.freeze_vision_encoder,
            "train_expert_only": self.train_expert_only,
            "use_peft": self.use_peft,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "lora_target_modules": list(self.lora_target_modules),
            "lora_vision": self.lora_vision,
            "gradient_checkpointing": self.gradient_checkpointing,
        }


def lora_target_pattern(num_vlm_layers: int, target_modules: Sequence[str]) -> str:
    """Regex matching VLM `text_model` attention projections while skipping the unused final layer."""
    n_active = max(1, int(num_vlm_layers) - 1) if int(num_vlm_layers) > 1 else 1
    layers_re = "|".join(str(i) for i in range(n_active))
    mods_re = "|".join(re.escape(m) for m in target_modules)
    return rf"^layers\.({layers_re})\.self_attn\.({mods_re})$"


def _set_expert_and_head_grads(wrapper: Any, base_policy: Any) -> None:
    vlm_with_expert = base_policy.model.vlm_with_expert
    for name, param in vlm_with_expert.lm_expert.named_parameters():
        param.requires_grad = "lm_head" not in name

    for attr in ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"):
        mod = getattr(base_policy.model, attr, None)
        if mod is not None:
            for param in mod.parameters():
                param.requires_grad = True

    for attr in ("world_model_head", "per_robot_in", "per_robot_out"):
        mod = getattr(wrapper, attr, None)
        if mod is not None:
            for param in mod.parameters():
                param.requires_grad = True


def apply_fine_tuning_regime(wrapper: Any, tuning: FineTuningConfig) -> dict[str, int]:
    """Configure parameter trainability and optional VLM LoRA adapters according to `tuning`."""
    base_policy = getattr(wrapper, "base_policy", wrapper)
    vlm_with_expert = base_policy.model.vlm_with_expert
    vlm_with_expert.freeze_vision_encoder = tuning.freeze_vision_encoder
    vlm_with_expert.train_expert_only = tuning.train_expert_only
    vlm_with_expert.set_requires_grad()

    if tuning.regime == "vlm_lora":
        from peft import LoraConfig, inject_adapter_in_model

        vlm_model = vlm_with_expert.get_vlm_model()
        text_model = vlm_model.text_model
        text_cfg = LoraConfig(
            r=tuning.lora_r,
            lora_alpha=tuning.lora_alpha,
            lora_dropout=tuning.lora_dropout,
            target_modules=lora_target_pattern(
                int(vlm_with_expert.num_vlm_layers), tuning.lora_target_modules
            ),
            bias="none",
        )
        inject_adapter_in_model(text_cfg, text_model)

        if tuning.lora_vision and hasattr(vlm_model, "vision_model"):
            vis_cfg = LoraConfig(
                r=tuning.lora_r,
                lora_alpha=tuning.lora_alpha,
                lora_dropout=tuning.lora_dropout,
                target_modules=list(tuning.lora_target_modules),
                bias="none",
            )
            inject_adapter_in_model(vis_cfg, vlm_model.vision_model)

        for name, param in vlm_with_expert.vlm.named_parameters():
            param.requires_grad = "lora_" in name

    _set_expert_and_head_grads(wrapper, base_policy)

    if tuning.gradient_checkpointing:
        vlm_model = vlm_with_expert.get_vlm_model()
        for sub in (getattr(vlm_model, "text_model", None), getattr(vlm_model, "vision_model", None)):
            if sub is not None and hasattr(sub, "gradient_checkpointing_enable"):
                sub.gradient_checkpointing_enable()

    lora_params = sum(
        p.numel() for n, p in wrapper.named_parameters() if p.requires_grad and "lora_" in n
    )
    if tuning.regime == "vlm_lora" and lora_params == 0:
        raise RuntimeError(
            f"vlm_lora matched 0 LoRA parameters for targets {tuning.lora_target_modules}"
        )

    total_params = sum(p.numel() for p in wrapper.parameters())
    trainable_params = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "lora_params": lora_params,
    }


def load_policy_state_dict(module: nn.Module, state_dict: dict[str, Tensor]) -> None:
    """Load `state_dict` strictly while aligning parameter dtypes (e.g. bfloat16 VLM + float32 LoRA/expert)."""
    for name, param in module.named_parameters():
        if name in state_dict and state_dict[name].dtype != param.dtype:
            param.data = param.data.to(dtype=state_dict[name].dtype)
    module.load_state_dict(state_dict, strict=True)
