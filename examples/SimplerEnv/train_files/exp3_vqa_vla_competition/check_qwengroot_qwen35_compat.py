#!/usr/bin/env python3
"""Import/config compatibility checks for Exp3 QwenGR00T + Qwen3.5 resources.

This is intentionally lightweight: it validates config routing and imports but
does not instantiate QwenGR00T, download checkpoints, start training, or run eval.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import yaml


DISTRIBUTED_ENV_KEYS = (
    "WORLD_SIZE",
    "RANK",
    "LOCAL_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "ACCELERATE_USE_DEEPSPEED",
)


def clear_distributed_env() -> None:
    for key in DISTRIBUTED_ENV_KEYS:
        os.environ.pop(key, None)


def load_yaml(path: Path) -> dict:
    with path.open("r") as handle:
        return yaml.safe_load(handle)


def main() -> int:
    clear_distributed_env()
    script_path = Path(__file__).resolve()
    repo_root = next(
        parent
        for parent in script_path.parents
        if (parent / "starVLA").is_dir() and (parent / "results").is_dir()
    )
    wm_config_path = repo_root / "results/Checkpoints/job_dist_qwen35_two_query_short_long_multiimage_20260508_171537/config.yaml"
    exp3_config_path = script_path.with_name("qwengroot_qwen35_dryrun.yaml")

    wm_cfg = load_yaml(wm_config_path)
    exp3_cfg = load_yaml(exp3_config_path)
    wm_base = wm_cfg["framework"]["qwenvl"]["base_vlm"]

    checks = {
        "wm_reference_config": str(wm_config_path),
        "wm_reference_framework": wm_cfg["framework"]["name"],
        "wm_qwen35_base_vlm": wm_base,
        "exp3_config": str(exp3_config_path),
        "exp3_framework": exp3_cfg["framework"]["name"],
        "exp3_qwen35_base_vlm": exp3_cfg["framework"]["qwenvl"]["base_vlm"],
        "exp3_vlm_dataset_py": exp3_cfg["datasets"]["vlm_data"]["dataset_py"],
    }

    if exp3_cfg["framework"]["name"] != "QwenGR00T":
        raise AssertionError("Exp3 dry-run config must use framework.name=QwenGR00T")
    if exp3_cfg["framework"]["qwenvl"]["base_vlm"] != wm_base:
        raise AssertionError("Exp3 dry-run config must reuse the WM Qwen3.5 base_vlm path")
    if "Qwen3.5" not in wm_base:
        raise AssertionError(f"WM base_vlm does not look like a Qwen3.5 resource: {wm_base}")
    if exp3_cfg["datasets"]["vlm_data"]["dataset_py"] != "vlm_datasets_qwen35":
        raise AssertionError("Qwen3.5 VQA/VLM path should use vlm_datasets_qwen35")

    from starVLA.model.tools import FRAMEWORK_REGISTRY
    from starVLA.model.framework.QwenGR00T import Qwen_GR00T
    from starVLA.model.modules.vlm.QWen3_5 import _QWen3_5_VL_Interface

    checks["qwengroot_registered"] = "QwenGR00T" in FRAMEWORK_REGISTRY._registry
    checks["qwengroot_class_import"] = Qwen_GR00T.__name__
    checks["qwen35_wrapper_import"] = _QWen3_5_VL_Interface.__name__
    if not checks["qwengroot_registered"]:
        raise AssertionError("QwenGR00T was not registered in FRAMEWORK_REGISTRY")

    print(json.dumps(checks, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
