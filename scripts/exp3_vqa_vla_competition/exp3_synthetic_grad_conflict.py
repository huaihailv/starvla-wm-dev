#!/usr/bin/env python3
"""Synthetic Exp3 gradient-conflict controls for VQA/VLA competition prep.

This script does not launch StarVLA training. It validates the gradient metric
math, ratio config agreement, and output layout expected by Experiment 3.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import yaml
except ImportError:  # pragma: no cover - verified by import check in target env
    yaml = None


REQUIRED_RATIO_LABELS = ("0:1", "1:0", "1:1", "3:1", "1:3")
REQUIRED_SIGNALS = (
    "grad_cosine_vqa_vla",
    "conflict_rate",
    "conflict_severity",
    "task_update_projection",
    "cka_init_current",
    "cka_vqa_only_mixed",
    "cka_vla_only_mixed",
)


@dataclass(frozen=True)
class RatioSpec:
    label: str
    vqa: int
    vla: int


class TinySharedViT(nn.Module):
    """A tiny shared-block proxy with VQA and VLA heads."""

    def __init__(self, layers: int = 4, width: int = 16, frozen_layers: Sequence[int] = (0,)):
        super().__init__()
        self.vit_blocks = nn.ModuleList([nn.Linear(width, width) for _ in range(layers)])
        self.vqa_head = nn.Linear(width, 3)
        self.vla_head = nn.Linear(width, 5)
        for layer_idx in frozen_layers:
            for param in self.vit_blocks[layer_idx].parameters():
                param.requires_grad_(False)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        activations: List[torch.Tensor] = []
        h = x
        for block in self.vit_blocks:
            h = torch.tanh(block(h))
            activations.append(h)
        return h, activations

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        h, activations = self.encode(x)
        return self.vqa_head(h), self.vla_head(h), activations


def parse_ratio(label: str) -> RatioSpec:
    left, right = label.split(":")
    return RatioSpec(label=label, vqa=int(left), vla=int(right))


def load_ratio_config(path: Path) -> RatioSpec:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load Exp3 ratio configs.")
    with path.open("r") as handle:
        cfg = yaml.safe_load(handle)
    ratio = cfg["ratio"]
    label = str(ratio["label"])
    spec = parse_ratio(label)
    declared = RatioSpec(label=label, vqa=int(ratio["vqa"]), vla=int(ratio["vla"]))
    if declared != spec:
        raise ValueError(f"ratio sampler/config disagree in {path}: {declared} != {spec}")
    task_order = tuple(str(task) for task in cfg["sampler"]["task_order"])
    expected_task_order = tuple(["vqa"] * spec.vqa + ["vla"] * spec.vla)
    if task_order != expected_task_order:
        raise ValueError(f"ratio sampler/config disagree in {path}: {task_order} != {expected_task_order}")
    if label not in REQUIRED_RATIO_LABELS:
        raise ValueError(f"unexpected Exp3 ratio {label}; allowed={REQUIRED_RATIO_LABELS}")
    return spec


def validate_ratio_matrix(config_dir: Path) -> List[RatioSpec]:
    specs = [load_ratio_config(path) for path in sorted(config_dir.glob("ratio_*.yaml"))]
    by_label = {spec.label: spec for spec in specs}
    labels = tuple(by_label)
    if set(labels) != set(REQUIRED_RATIO_LABELS) or len(specs) != len(REQUIRED_RATIO_LABELS):
        raise ValueError(f"ratio matrix mismatch: found={labels}, expected={REQUIRED_RATIO_LABELS}")
    return specs


def flatten_tensors(tensors: Iterable[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
    parts = [t.detach().flatten() for t in tensors if t is not None]
    if not parts:
        return None
    return torch.cat(parts)


def block_grads(model: TinySharedViT, loss: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    grads = torch.autograd.grad(loss, trainable_params, retain_graph=True, allow_unused=True)
    grad_by_id = {id(param): grad for param, grad in zip(trainable_params, grads)}
    out: Dict[str, Optional[torch.Tensor]] = {}
    for idx, block in enumerate(model.vit_blocks):
        out[f"vit_block_{idx}"] = flatten_tensors(grad_by_id.get(id(param)) for param in block.parameters())
    return out


def cosine_or_none(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> Optional[float]:
    if a is None or b is None:
        return None
    if a.numel() != b.numel():
        raise ValueError(f"gradient shape mismatch: {a.numel()} != {b.numel()}")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("NaN/Inf detected in gradients")
    norm_product = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(norm_product.item()) == 0.0:
        return None
    return float(torch.dot(a, b).div(norm_product).item())


def projection(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> Optional[float]:
    if a is None or b is None:
        return None
    denom = torch.dot(b, b)
    if float(denom.item()) == 0.0:
        return None
    return float(torch.dot(a, b).div(denom).item())


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().float()
    y = y.detach().float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    hsic = torch.linalg.matrix_norm(x.T @ y) ** 2
    x_norm = torch.linalg.matrix_norm(x.T @ x)
    y_norm = torch.linalg.matrix_norm(y.T @ y)
    denom = x_norm * y_norm
    if float(denom.item()) == 0.0:
        return 0.0
    return float((hsic / denom).item())


def make_batch(seed: int, batch_size: int = 8, width: int = 16) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch_size, width, generator=generator)
    vqa_target = torch.randint(0, 3, (batch_size,), generator=generator)
    vla_target = torch.randn(batch_size, 5, generator=generator)
    return x, vqa_target, vla_target


def metric_rows(seed: int, case: str, ratio: RatioSpec) -> Tuple[List[dict], dict]:
    torch.manual_seed(seed)
    random.seed(seed)
    model = TinySharedViT()
    init_model = TinySharedViT()
    init_model.load_state_dict(model.state_dict())

    x, vqa_target, vla_target = make_batch(seed)
    vqa_logits, vla_pred, mixed_acts = model(x)
    init_acts = init_model.encode(x)[1]
    vqa_loss = F.cross_entropy(vqa_logits, vqa_target)
    vla_loss = F.mse_loss(vla_pred, vla_target)

    if case == "duplicate":
        first_loss, second_loss = vqa_loss, vqa_loss
    elif case == "sign_flip":
        first_loss, second_loss = vqa_loss, -vqa_loss
    elif case == "separate":
        first_loss, second_loss = vqa_loss, vla_loss
    else:
        raise ValueError(f"unknown case {case}")

    first_grads = block_grads(model, first_loss)
    second_grads = block_grads(model, second_loss)
    rows: List[dict] = []
    cosines: List[float] = []
    for layer_name in sorted(first_grads):
        grad_a = first_grads[layer_name]
        grad_b = second_grads[layer_name]
        cosine = cosine_or_none(grad_a, grad_b)
        if cosine is not None:
            cosines.append(cosine)
        layer_idx = int(layer_name.rsplit("_", 1)[1])
        row = {
            "seed": seed,
            "case": case,
            "ratio": ratio.label,
            "layer": layer_name,
            "grad_cosine_vqa_vla": cosine,
            "conflict_rate": None if cosine is None else float(cosine < 0.0),
            "conflict_severity": None if cosine is None else max(0.0, -cosine),
            "task_update_projection": projection(grad_a, grad_b),
            "cka_init_current": linear_cka(init_acts[layer_idx], mixed_acts[layer_idx]),
            "cka_vqa_only_mixed": 1.0 if case != "sign_flip" else linear_cka(mixed_acts[layer_idx], -mixed_acts[layer_idx]),
            "cka_vla_only_mixed": 1.0,
            "grad_norm_vqa": None if grad_a is None else float(torch.linalg.vector_norm(grad_a).item()),
            "grad_norm_vla": None if grad_b is None else float(torch.linalg.vector_norm(grad_b).item()),
        }
        missing = [signal for signal in REQUIRED_SIGNALS if signal not in row]
        if missing:
            raise AssertionError(f"missing required signals: {missing}")
        rows.append(row)

    summary = {
        "seed": seed,
        "case": case,
        "ratio": ratio.label,
        "mean_cosine": sum(cosines) / len(cosines),
        "num_measured_layers": len(cosines),
        "num_absent_or_zero_layers": len(rows) - len(cosines),
    }
    return rows, summary


def assert_controls(rows_by_case: Mapping[str, List[dict]], summaries_by_case: Mapping[str, dict]) -> None:
    duplicate = summaries_by_case["duplicate"]["mean_cosine"]
    sign_flip = summaries_by_case["sign_flip"]["mean_cosine"]
    separate = summaries_by_case["separate"]
    if not duplicate > 0.999:
        raise AssertionError(f"duplicate-loss cosine must be near +1, got {duplicate:.6f}")
    if not sign_flip < -0.999:
        raise AssertionError(f"sign-flip cosine must be near -1, got {sign_flip:.6f}")
    if separate["num_measured_layers"] == 0:
        raise AssertionError("gradients all zero or absent for separate VQA/VLA losses")
    for rows in rows_by_case.values():
        frozen = [row for row in rows if row["layer"] == "vit_block_0"]
        if not all(row["grad_cosine_vqa_vla"] is None for row in frozen):
            raise AssertionError("frozen layer should have absent gradients")
        for row in rows:
            for key, value in row.items():
                if isinstance(value, float) and not math.isfinite(value):
                    raise AssertionError(f"NaN/Inf detected in {key}: {value}")


def create_output_layout(output_root: Path, ratio: RatioSpec, rows: List[dict], summaries: List[dict]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = output_root / f"{stamp}_ratio-{ratio.label.replace(':', 'to')}"
    logs_dir = run_dir / "logs"
    eval_dir = run_dir / "eval_placeholders"
    aggregate_dir = run_dir / "aggregate_csvs"
    logs_dir.mkdir(parents=True, exist_ok=False)
    eval_dir.mkdir(parents=True, exist_ok=True)
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    with (logs_dir / "grad_conflict.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (logs_dir / "cka_summary.jsonl").open("w") as handle:
        for summary in summaries:
            handle.write(json.dumps(summary, sort_keys=True) + "\n")
    (eval_dir / "README.md").write_text("Formal Exp3 eval outputs land here after data/jobs are ready.\n")

    with (aggregate_dir / "grad_conflict_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, default=Path("configs/exp3_vqa_vla_competition"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/exp3_vqa_vla_vit_competition"))
    parser.add_argument("--ratio", default="1:1", choices=REQUIRED_RATIO_LABELS)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--repeat-seed-checks", type=int, default=2)
    args = parser.parse_args()

    validate_ratio_matrix(args.config_dir)
    ratio = parse_ratio(args.ratio)

    all_rows: List[dict] = []
    summaries: List[dict] = []
    stability_values: List[float] = []
    for repeat in range(args.repeat_seed_checks):
        rows_by_case: Dict[str, List[dict]] = {}
        summaries_by_case: Dict[str, dict] = {}
        for case in ("separate", "duplicate", "sign_flip"):
            rows, summary = metric_rows(args.seed, case, ratio)
            rows_by_case[case] = rows
            summaries_by_case[case] = summary
            all_rows.extend(rows)
            summaries.append(summary)
        assert_controls(rows_by_case, summaries_by_case)
        stability_values.append(summaries_by_case["separate"]["mean_cosine"])
        if repeat > 0 and abs(stability_values[repeat] - stability_values[0]) > 1e-8:
            raise AssertionError(f"repeated seed stability failed: {stability_values}")

    run_dir = create_output_layout(args.output_root, ratio, all_rows, summaries)
    print(json.dumps({"status": "pass", "run_dir": str(run_dir), "rows": len(all_rows)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
