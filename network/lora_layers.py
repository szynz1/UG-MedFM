import math
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """LoRA wrapper for an existing nn.Linear layer."""

    def __init__(self, base_layer: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}")

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.weight = nn.Parameter(base_layer.weight.detach().clone(), requires_grad=False)
        if base_layer.bias is None:
            self.bias = None
        else:
            self.bias = nn.Parameter(base_layer.bias.detach().clone(), requires_grad=False)

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Linear(self.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, self.out_features, bias=False)
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = F.linear(x, self.weight, self.bias)
        lora_output = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return base_output + lora_output


def _normalize_targets(target_substrings: Iterable[str]) -> List[str]:
    targets = [item.strip() for item in target_substrings if item and item.strip()]
    if not targets:
        raise ValueError("At least one LoRA target substring is required")
    return targets


def _matches_target(module_name: str, target_substrings: Sequence[str]) -> bool:
    return any(target in module_name for target in target_substrings)


def _is_excluded(module_name: str) -> bool:
    excluded = ("text_encoder", "prompt_encoder", "dice_loss", "bce_loss")
    return any(part in module_name for part in excluded)


def inject_lora(
    model: nn.Module,
    target_substrings: Iterable[str],
    r: int,
    alpha: float,
    dropout: float = 0.0,
) -> List[str]:
    """Replace matching nn.Linear modules with LoRALinear wrappers.

    Returns the fully qualified names of replaced modules.
    """

    targets = _normalize_targets(target_substrings)
    replacements: List[Tuple[str, nn.Module, str, nn.Linear]] = []
    matched_by_target: Dict[str, int] = defaultdict(int)

    for module_name, module in model.named_modules():
        for child_name, child in module.named_children():
            full_name = f"{module_name}.{child_name}" if module_name else child_name
            if not isinstance(child, nn.Linear):
                continue
            if _is_excluded(full_name):
                continue
            if not _matches_target(full_name, targets):
                continue
            replacements.append((full_name, module, child_name, child))
            for target in targets:
                if target in full_name:
                    matched_by_target[target] += 1

    missing_targets = [target for target in targets if matched_by_target[target] == 0]
    if missing_targets:
        raise RuntimeError(
            "No nn.Linear modules matched LoRA target(s): "
            + ", ".join(missing_targets)
            + ". Check --lora_targets against model.named_modules()."
        )
    if not replacements:
        raise RuntimeError("No nn.Linear modules were replaced by LoRA")

    replaced_names = []
    for full_name, parent, child_name, child in replacements:
        setattr(parent, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
        replaced_names.append(full_name)
    return replaced_names


def mark_only_lora_as_trainable(model: nn.Module, train_bias: bool = False) -> None:
    for name, param in model.named_parameters():
        is_lora_param = "lora_A" in name or "lora_B" in name
        is_trainable_bias = train_bias and name.endswith(".bias")
        param.requires_grad = is_lora_param or is_trainable_bias


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    state_dict = model.state_dict()
    return {
        name: tensor.detach().cpu()
        for name, tensor in state_dict.items()
        if "lora_A" in name or "lora_B" in name
    }


def load_lora_state_dict(model: nn.Module, state_dict: Dict[str, torch.Tensor], strict: bool = False):
    model_state = model.state_dict()
    compatible_state = {}
    unexpected_keys = []

    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        if clean_key in model_state:
            compatible_state[clean_key] = value
        else:
            unexpected_keys.append(key)

    missing_keys = [
        key
        for key in model_state.keys()
        if ("lora_A" in key or "lora_B" in key) and key not in compatible_state
    ]

    if strict and (missing_keys or unexpected_keys):
        raise RuntimeError(
            f"LoRA state_dict mismatch. missing={missing_keys}, unexpected={unexpected_keys}"
        )

    model.load_state_dict(compatible_state, strict=False)
    return missing_keys, unexpected_keys


def count_trainable_parameters(model: nn.Module) -> Tuple[int, int, float]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    ratio = trainable / total if total else 0.0
    return total, trainable, ratio


def apply_lora_from_checkpoint(model: nn.Module, adapter_path: str, map_location="cpu", strict: bool = False):
    checkpoint = torch.load(adapter_path, map_location=map_location)
    lora_config = checkpoint.get("lora_config", {})
    target_substrings = lora_config.get("target_substrings") or lora_config.get("targets")
    if target_substrings is None:
        raise KeyError("LoRA checkpoint does not contain lora_config.target_substrings")

    inject_lora(
        model,
        target_substrings=target_substrings,
        r=int(lora_config.get("r", lora_config.get("rank", 8))),
        alpha=float(lora_config.get("alpha", 16)),
        dropout=float(lora_config.get("dropout", 0.0)),
    )

    lora_state = checkpoint.get("lora_state_dict", checkpoint)
    missing_keys, unexpected_keys = load_lora_state_dict(model, lora_state, strict=strict)
    return {
        "lora_config": lora_config,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
    }
