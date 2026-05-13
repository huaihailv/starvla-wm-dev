import csv
import json
from pathlib import Path

from scripts.exp2_vit_layer_gradient.dryrun_gate import (
    DryRunConfig,
    run_synthetic_dryrun,
)


def test_synthetic_dryrun_writes_required_outputs(tmp_path):
    cfg = DryRunConfig(
        output_root=tmp_path,
        timestamp="20260512_010203",
        num_blocks=4,
        hidden_dim=16,
        batch_size=2,
        seq_len=5,
        freeze_mode="last_k",
        last_k=2,
        optimizer_lr=0.01,
    )

    result = run_synthetic_dryrun(cfg)

    dryrun_dir = tmp_path / "20260512_010203" / "dryrun"
    assert result["status"] == "pass"
    assert (dryrun_dir / "instrumentation_check.json").is_file()
    assert (dryrun_dir / "layer_map.csv").is_file()
    assert (dryrun_dir / "dryrun_metrics.jsonl").is_file()

    instrumentation = json.loads((dryrun_dir / "instrumentation_check.json").read_text())
    assert instrumentation["activation_hooks_ok"]
    assert instrumentation["activation_gradient_hooks_ok"]
    assert instrumentation["parameter_gradients_ok"]
    assert instrumentation["checkpoint_diff_ok"]
    assert instrumentation["fixed_probe_storage_ok"]
    assert instrumentation["cka_drift_ok"]
    assert instrumentation["trainable_count_ok"]
    assert instrumentation["freeze_mode"] == "last_k"
    assert instrumentation["trainable_blocks"] == [2, 3]

    with (dryrun_dir / "layer_map.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(row["layer_idx"]) for row in rows] == [0, 1, 2, 3]
    assert [row["trainable"] for row in rows] == ["false", "false", "true", "true"]

    metrics = [
        json.loads(line)
        for line in (dryrun_dir / "dryrun_metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(metrics) == 4
    required = {
        "grad_norm_param",
        "grad_norm_activation",
        "grad_to_weight_ratio",
        "update_to_weight_ratio",
        "representation_drift",
        "cka",
        "activation_drift",
    }
    for row in metrics:
        assert required.issubset(row)
        assert all(row[key] == row[key] for key in required)


def test_frozen_vit_mode_allows_zero_block_updates_but_checks_trainable_head(tmp_path):
    cfg = DryRunConfig(
        output_root=tmp_path,
        timestamp="20260512_010204",
        num_blocks=3,
        hidden_dim=16,
        batch_size=2,
        seq_len=5,
        freeze_mode="frozen",
        optimizer_lr=0.01,
    )

    result = run_synthetic_dryrun(cfg)

    assert result["status"] == "pass"
    assert result["trainable_blocks"] == []
    assert result["parameter_gradients_ok"]
    assert result["checkpoint_diff_ok"]

    metrics = [
        json.loads(line)
        for line in (tmp_path / "20260512_010204" / "dryrun" / "dryrun_metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert all(row["grad_norm_param"] == 0.0 for row in metrics)
    assert all(row["update_to_weight_ratio"] == 0.0 for row in metrics)
