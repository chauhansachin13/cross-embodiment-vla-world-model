"""CPU-only tests for Stage 4 fine-tuning regimes, LoRA target patterns, and dtype-preserving load."""

from __future__ import annotations

import re
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from xvla.models.tuning import (
    FineTuningConfig,
    apply_fine_tuning_regime,
    load_policy_state_dict,
    lora_target_pattern,
)


def _make_mock_policy(num_vlm_layers: int = 3):
    class _Attn(nn.Module):
        def __init__(self, dim: int = 8):
            super().__init__()
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

    class _Layer(nn.Module):
        def __init__(self, dim: int = 8):
            super().__init__()
            self.self_attn = _Attn(dim)

    class _VLM(nn.Module):
        def __init__(self):
            super().__init__()
            vision_model = nn.Module()
            vision_model.proj = nn.Linear(8, 8)
            text_model = nn.Module()
            text_model.layers = nn.ModuleList([_Layer(8) for _ in range(num_vlm_layers)])
            self.model = nn.Module()
            self.model.vision_model = vision_model
            self.model.text_model = text_model
            self.lm_head = nn.Linear(8, 8, bias=False)

    class _Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)
            self.lm_head = nn.Linear(8, 8, bias=False)

    class _VLMWithExpert(nn.Module):
        def __init__(self):
            super().__init__()
            self.vlm = _VLM().to(dtype=torch.bfloat16)
            self.lm_expert = _Expert()
            self.num_vlm_layers = num_vlm_layers
            self.freeze_vision_encoder = True
            self.train_expert_only = True

        def get_vlm_model(self):
            return self.vlm.model

        def set_requires_grad(self):
            if self.freeze_vision_encoder:
                for p in self.vlm.model.vision_model.parameters():
                    p.requires_grad = False
            if self.train_expert_only:
                for p in self.vlm.parameters():
                    p.requires_grad = False
            else:
                for name, p in self.vlm.named_parameters():
                    freeze = f"layers.{self.num_vlm_layers - 1}." in name or "lm_head" in name
                    if self.freeze_vision_encoder and "vision_model" in name:
                        freeze = True
                    p.requires_grad = not freeze
            for name, p in self.lm_expert.named_parameters():
                p.requires_grad = "lm_head" not in name

    model = nn.Module()
    model.vlm_with_expert = _VLMWithExpert()
    model.state_proj = nn.Linear(8, 8)
    model.action_in_proj = nn.Linear(8, 8)
    model.action_out_proj = nn.Linear(8, 8)
    model.action_time_mlp_in = nn.Linear(8, 8)
    model.action_time_mlp_out = nn.Linear(8, 8)
    return SimpleNamespace(model=model, parameters=model.parameters, named_parameters=model.named_parameters)


def test_fine_tuning_config_defaults_and_validation():
    exp = FineTuningConfig.from_dict(None)
    assert exp.regime == "expert_only"
    assert exp.policy_overrides() == {"freeze_vision_encoder": True, "train_expert_only": True}

    lora = FineTuningConfig.from_dict({"regime": "vlm_lora", "lora_r": 8})
    assert lora.use_peft is True
    assert lora.lora_alpha == 16
    assert lora.policy_overrides() == {"freeze_vision_encoder": True, "train_expert_only": False}

    full = FineTuningConfig.from_dict({"regime": "full"})
    assert full.use_peft is False
    assert full.policy_overrides() == {"freeze_vision_encoder": False, "train_expert_only": False}

    with pytest.raises(ValueError, match="regime"):
        FineTuningConfig.from_dict({"regime": "unknown"})
    with pytest.raises(ValueError, match="positive"):
        FineTuningConfig.from_dict({"regime": "vlm_lora", "lora_r": 0})


def test_lora_target_pattern_skips_final_layer():
    pattern = lora_target_pattern(16, ["q_proj", "v_proj"])
    assert re.fullmatch(pattern, "layers.0.self_attn.q_proj") is not None
    assert re.fullmatch(pattern, "layers.14.self_attn.v_proj") is not None
    assert re.fullmatch(pattern, "layers.15.self_attn.q_proj") is None
    assert re.fullmatch(pattern, "layers.0.self_attn.k_proj") is None


def test_apply_fine_tuning_expert_only_vs_full():
    policy_exp = _make_mock_policy(num_vlm_layers=3)
    stats_exp = apply_fine_tuning_regime(policy_exp, FineTuningConfig.from_dict({"regime": "expert_only"}))
    assert stats_exp["lora_params"] == 0
    assert not any(p.requires_grad for p in policy_exp.model.vlm_with_expert.vlm.parameters())
    assert policy_exp.model.action_out_proj.weight.requires_grad

    policy_full = _make_mock_policy(num_vlm_layers=3)
    stats_full = apply_fine_tuning_regime(policy_full, FineTuningConfig.from_dict({"regime": "full"}))
    assert stats_full["trainable_params"] > stats_exp["trainable_params"]
    assert policy_full.model.vlm_with_expert.vlm.model.vision_model.proj.weight.requires_grad
    assert policy_full.model.vlm_with_expert.vlm.model.text_model.layers[0].self_attn.q_proj.weight.requires_grad
    assert not policy_full.model.vlm_with_expert.vlm.model.text_model.layers[2].self_attn.q_proj.weight.requires_grad


def test_load_policy_state_dict_preserves_mixed_bfloat16_and_float32():
    mod = nn.Module()
    mod.vlm = nn.Linear(4, 4, bias=False)  # default float32 when load_vlm_weights=False
    mod.lora_A = nn.Linear(4, 2, bias=False)

    saved = {
        "vlm.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2.0,
        "lora_A.weight": torch.ones(2, 4, dtype=torch.float32) * 3.0,
    }
    load_policy_state_dict(mod, saved)
    assert mod.vlm.weight.dtype == torch.bfloat16
    assert mod.lora_A.weight.dtype == torch.float32
    assert torch.allclose(mod.vlm.weight.float(), torch.full((4, 4), 2.0))
    assert torch.allclose(mod.lora_A.weight, torch.full((2, 4), 3.0))


def test_apply_fine_tuning_vlm_lora_freezes_base_vlm_and_keeps_lora_and_expert_trainable(monkeypatch):
    captured = {}
    fake_peft = ModuleType("peft")

    class _FakeLoraConfig:
        def __init__(self, **kwargs):
            captured["lora_cfg"] = kwargs

    def _fake_inject(cfg, model):
        captured["injected_on"] = model
        layer0 = model.layers[0].self_attn
        layer0.q_proj.lora_A = nn.Linear(8, 2, bias=False)
        layer0.q_proj.lora_B = nn.Linear(2, 8, bias=False)
        return model

    fake_peft.LoraConfig = _FakeLoraConfig
    fake_peft.inject_adapter_in_model = _fake_inject
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    policy = _make_mock_policy(num_vlm_layers=3)
    wrapper = SimpleNamespace(
        base_policy=policy,
        world_model_head=nn.Linear(8, 8),
        parameters=lambda: [*policy.parameters(), *list(policy.model.parameters())],
        named_parameters=lambda: [
            *[(f"base_policy.{n}", p) for n, p in policy.named_parameters()],
        ],
    )
    ft = FineTuningConfig.from_dict(
        {"regime": "vlm_lora", "lora_r": 4, "lora_target_modules": ["q_proj", "v_proj"]}
    )
    stats = apply_fine_tuning_regime(wrapper, ft)

    assert captured["injected_on"] is policy.model.vlm_with_expert.vlm.model.text_model
    assert captured["lora_cfg"]["r"] == 4
    assert captured["lora_cfg"]["lora_alpha"] == 8
    assert captured["lora_cfg"]["target_modules"] == r"^layers\.(0|1)\.self_attn\.(q_proj|v_proj)$"
    assert stats["lora_params"] == 32
    assert policy.model.vlm_with_expert.train_expert_only is False
    assert policy.model.vlm_with_expert.freeze_vision_encoder is True
    for name, p in policy.model.vlm_with_expert.vlm.named_parameters():
        assert p.requires_grad is ("lora_" in name), name
    assert policy.model.action_out_proj.weight.requires_grad is True
    assert wrapper.world_model_head.weight.requires_grad is True


def test_action_queue_is_empty_handles_lerobot_queues_and_fallback():
    from collections import deque

    from xvla.eval.rollout import _action_queue_is_empty

    assert _action_queue_is_empty(SimpleNamespace(_queues={"action": deque()})) is True
    assert _action_queue_is_empty(SimpleNamespace(_queues={"action": deque([1])})) is False
    assert _action_queue_is_empty(SimpleNamespace(_action_queue=deque())) is True
    assert _action_queue_is_empty(SimpleNamespace()) is False
