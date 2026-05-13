#!/usr/bin/env python3
"""Synthetic Exp2 instrumentation gate for QwenGR00T + Qwen3.5 prep.

This script does not load datasets, checkpoints, or the real Qwen3.5 model.
It validates the Exp2 hook/checkpoint math against a small ViT-like module and
checks that a config points at the intended QwenGR00T/Qwen3.5 resources.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import torch
from torch import nn


REQUIRED_SIGNALS = (
    "grad_norm_param",
    "grad_norm_activation",
    "grad_to_weight_ratio",
    "update_to_weight_ratio",
    "representation_drift",
    "cka",
    "activation_drift",
)


@dataclass
class DryRunConfig:
    output_root: Path = Path("outputs/exp2_vit_layer_gradient")
    timestamp: str | None = None
    config: Path | None = None
    expected_framework: str = "QwenGR00T"
    expected_base_vlm: str = "/share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B"
    num_blocks: int = 6
    hidden_dim: int = 32
    batch_size: int = 2
    seq_len: int = 8
    freeze_mode: str = "last_k"
    last_k: int = 2
    band_start: int = 2
    band_end: int = 4
    optimizer_lr: float = 1e-2
    seed: int = 0


class TinyVitBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


class TinyVitLikeModel(nn.Module):
    def __init__(self, num_blocks: int, hidden_dim: int) -> None:
        super().__init__()
        self.patch_embed = nn.Linear(hidden_dim, hidden_dim)
        self.blocks = nn.ModuleList([TinyVitBlock(hidden_dim) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x.mean(dim=1)).mean()


def _load_simple_yaml(path: Path) -> dict:
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise RuntimeError("OmegaConf is required for config compatibility checks") from exc
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def _get_nested(data: dict, dotted: str):
    value = data
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def validate_config_compatibility(cfg: DryRunConfig) -> dict:
    if cfg.config is None:
        return {
            "config_check": "skipped",
            "reason": "no config path provided",
            "expected_framework": cfg.expected_framework,
            "expected_base_vlm": cfg.expected_base_vlm,
        }

    data = _load_simple_yaml(cfg.config)
    framework_name = _get_nested(data, "framework.name")
    base_vlm = _get_nested(data, "framework.qwenvl.base_vlm")
    action_model_type = _get_nested(data, "framework.action_model.action_model_type")
    output_dim = _get_nested(data, "framework.action_model.diffusion_model_cfg.output_dim")
    future_window = _get_nested(data, "framework.action_model.future_action_window_size")

    errors = []
    if framework_name != cfg.expected_framework:
        errors.append(f"framework.name={framework_name!r}, expected {cfg.expected_framework!r}")
    if base_vlm != cfg.expected_base_vlm:
        errors.append(f"framework.qwenvl.base_vlm={base_vlm!r}, expected {cfg.expected_base_vlm!r}")
    if action_model_type is None:
        errors.append("framework.action_model.action_model_type is missing")
    if output_dim is None:
        errors.append("framework.action_model.diffusion_model_cfg.output_dim is missing")
    if future_window is None:
        errors.append("framework.action_model.future_action_window_size is missing")

    return {
        "config_check": "pass" if not errors else "fail",
        "config_path": str(cfg.config),
        "framework_name": framework_name,
        "base_vlm": base_vlm,
        "action_model_type": action_model_type,
        "diffusion_output_dim": output_dim,
        "future_action_window_size": future_window,
        "errors": errors,
    }


def trainable_block_indices(num_blocks: int, mode: str, last_k: int, band_start: int, band_end: int) -> list[int]:
    if mode in {"frozen", "action_head_only"}:
        return []
    if mode == "full":
        return list(range(num_blocks))
    if mode == "last_k":
        return list(range(max(0, num_blocks - last_k), num_blocks))
    if mode == "band":
        return list(range(max(0, band_start), min(num_blocks, band_end)))
    raise ValueError(f"unknown freeze_mode={mode!r}")


def apply_freeze(model: TinyVitLikeModel, indices: Iterable[int]) -> None:
    trainable = set(indices)
    for idx, block in enumerate(model.blocks):
        for param in block.parameters():
            param.requires_grad = idx in trainable
    for param in model.patch_embed.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True


def tensor_norm(tensors: Iterable[torch.Tensor]) -> float:
    total = 0.0
    for tensor in tensors:
        total += float(torch.sum(tensor.detach().float() ** 2).item())
    return math.sqrt(total)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().float().reshape(-1, x.shape[-1])
    y = y.detach().float().reshape(-1, y.shape[-1])
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xy = torch.linalg.matrix_norm(x.T @ y) ** 2
    xx = torch.linalg.matrix_norm(x.T @ x)
    yy = torch.linalg.matrix_norm(y.T @ y)
    denom = (xx * yy).clamp_min(1e-12)
    return float((xy / denom).item())


def _assert_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise RuntimeError(f"{name} is not finite: {value}")


def run_synthetic_dryrun(cfg: DryRunConfig) -> dict:
    torch.manual_seed(cfg.seed)
    timestamp = cfg.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    dryrun_dir = cfg.output_root / timestamp / "dryrun"
    dryrun_dir.mkdir(parents=True, exist_ok=True)

    model = TinyVitLikeModel(cfg.num_blocks, cfg.hidden_dim)
    trainable_blocks = trainable_block_indices(
        cfg.num_blocks,
        cfg.freeze_mode,
        cfg.last_k,
        cfg.band_start,
        cfg.band_end,
    )
    apply_freeze(model, trainable_blocks)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=cfg.optimizer_lr)

    activations_before: dict[int, torch.Tensor] = {}
    activations_after: dict[int, torch.Tensor] = {}
    activation_grads: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_idx: int, store: dict[int, torch.Tensor]):
        def hook(_module, _inputs, output):
            store[layer_idx] = output.detach().clone()
            if output.requires_grad:
                output.register_hook(lambda grad, idx=layer_idx: activation_grads.setdefault(idx, grad.detach().clone()))
        return hook

    for idx, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(make_hook(idx, activations_before)))

    x = torch.randn(cfg.batch_size, cfg.seq_len, cfg.hidden_dim, requires_grad=True)
    loss = model(x)
    loss.backward()

    pre_step_state = {name: param.detach().clone() for name, param in model.named_parameters()}
    param_metrics = {}
    all_grad_norm = 0.0
    trainable_grad_norm = tensor_norm(p.grad for p in model.parameters() if p.requires_grad and p.grad is not None)
    for idx, block in enumerate(model.blocks):
        params = list(block.parameters())
        grads = [p.grad for p in params if p.grad is not None]
        grad_norm = tensor_norm(grads)
        weight_norm = tensor_norm(params)
        all_grad_norm += grad_norm
        param_metrics[idx] = {
            "grad_norm_param": grad_norm,
            "grad_to_weight_ratio": grad_norm / max(weight_norm, 1e-12),
            "weight_norm": weight_norm,
        }

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    for handle in handles:
        handle.remove()
    handles = []
    for idx, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(make_hook(idx, activations_after)))
    with torch.no_grad():
        _ = model(x)
    for handle in handles:
        handle.remove()

    rows = []
    update_total = 0.0
    trainable_update_total = tensor_norm(
        param.detach() - pre_step_state[name]
        for name, param in model.named_parameters()
        if param.requires_grad
    )
    for idx, block in enumerate(model.blocks):
        update_tensors = []
        params = []
        for name, param in block.named_parameters(prefix=f"blocks.{idx}"):
            params.append(param)
            update_tensors.append(param.detach() - pre_step_state[name])
        update_norm = tensor_norm(update_tensors)
        weight_norm = tensor_norm(params)
        update_total += update_norm

        activation_grad_norm = tensor_norm([activation_grads[idx]]) if idx in activation_grads else 0.0
        cka = linear_cka(activations_before[idx], activations_after[idx])
        activation_drift = float(torch.norm(activations_after[idx] - activations_before[idx]).item())
        representation_drift = 1.0 - cka

        row = {
            "layer_idx": idx,
            "layer_name": f"blocks.{idx}",
            "trainable": idx in trainable_blocks,
            "grad_norm_param": param_metrics[idx]["grad_norm_param"],
            "grad_norm_activation": activation_grad_norm,
            "grad_to_weight_ratio": param_metrics[idx]["grad_to_weight_ratio"],
            "update_to_weight_ratio": update_norm / max(weight_norm, 1e-12),
            "representation_drift": representation_drift,
            "cka": cka,
            "activation_drift": activation_drift,
        }
        for signal in REQUIRED_SIGNALS:
            _assert_finite(signal, float(row[signal]))
        rows.append(row)

    expected_trainable = sum(p.numel() for p in model.head.parameters())
    for idx in trainable_blocks:
        expected_trainable += sum(p.numel() for p in model.blocks[idx].parameters())
    actual_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    config_check = validate_config_compatibility(cfg)
    checks = {
        "status": "pass",
        "framework": cfg.expected_framework,
        "base_vlm": cfg.expected_base_vlm,
        "freeze_mode": cfg.freeze_mode,
        "trainable_blocks": trainable_blocks,
        "activation_hooks_ok": len(activations_before) == cfg.num_blocks and len(activations_after) == cfg.num_blocks,
        "activation_gradient_hooks_ok": any(v > 0 for v in (row["grad_norm_activation"] for row in rows)),
        "parameter_gradients_ok": trainable_grad_norm > 0,
        "checkpoint_diff_ok": trainable_update_total > 0,
        "fixed_probe_storage_ok": len(activations_before) == cfg.num_blocks,
        "cka_drift_ok": all(0.0 <= row["cka"] <= 1.0001 for row in rows),
        "trainable_count_ok": actual_trainable == expected_trainable,
        "expected_trainable_params": expected_trainable,
        "actual_trainable_params": actual_trainable,
        "trainable_grad_norm": trainable_grad_norm,
        "trainable_update_norm": trainable_update_total,
        "vit_block_grad_norm_total": all_grad_norm,
        "vit_block_update_norm_total": update_total,
        "required_signals": REQUIRED_SIGNALS,
        "config_compatibility": config_check,
    }
    if config_check["config_check"] == "fail":
        checks["status"] = "fail"
    failed = [key for key, value in checks.items() if key.endswith("_ok") and not value]
    if failed:
        checks["status"] = "fail"
        checks["failed_checks"] = failed

    with (dryrun_dir / "layer_map.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["layer_idx", "layer_name", "trainable"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "layer_idx": row["layer_idx"],
                    "layer_name": row["layer_name"],
                    "trainable": str(row["trainable"]).lower(),
                }
            )
    with (dryrun_dir / "dryrun_metrics.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    (dryrun_dir / "instrumentation_check.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")

    if checks["status"] != "pass":
        raise RuntimeError(f"Exp2 dry-run gate failed: {checks}")
    return checks


def parse_args() -> DryRunConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/exp2_vit_layer_gradient"))
    parser.add_argument("--timestamp")
    parser.add_argument("--freeze-mode", choices=["frozen", "action_head_only", "last_k", "full", "band"], default="last_k")
    parser.add_argument("--last-k", type=int, default=2)
    parser.add_argument("--band-start", type=int, default=2)
    parser.add_argument("--band-end", type=int, default=4)
    parser.add_argument("--num-blocks", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--expected-framework", default="QwenGR00T")
    parser.add_argument(
        "--expected-base-vlm",
        default="/share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B",
    )
    args = parser.parse_args()
    return DryRunConfig(**vars(args))


def main() -> None:
    result = run_synthetic_dryrun(parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
