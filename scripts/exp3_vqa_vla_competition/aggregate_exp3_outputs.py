#!/usr/bin/env python3
"""Aggregate skeleton for Exp3 VQA/VLA ViT competition outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


REQUIRED_LOGS = ("logs/grad_conflict.jsonl", "logs/cka_summary.jsonl")


def iter_run_dirs(output_root: Path) -> Iterable[Path]:
    for child in sorted(output_root.glob("*_ratio-*")):
        if child.is_dir():
            yield child


def load_jsonl(path: Path) -> List[dict]:
    with path.open("r") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate_run_dir(run_dir: Path) -> None:
    missing = [rel for rel in REQUIRED_LOGS if not (run_dir / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"{run_dir} is missing required logs: {missing}")


def aggregate(output_root: Path, aggregate_dir: Path) -> Dict[str, int]:
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    grad_rows: List[dict] = []
    cka_rows: List[dict] = []
    for run_dir in iter_run_dirs(output_root):
        validate_run_dir(run_dir)
        run_id = run_dir.name
        for row in load_jsonl(run_dir / "logs/grad_conflict.jsonl"):
            row["run_id"] = run_id
            grad_rows.append(row)
        for row in load_jsonl(run_dir / "logs/cka_summary.jsonl"):
            row["run_id"] = run_id
            cka_rows.append(row)

    if grad_rows:
        with (aggregate_dir / "grad_conflict_all.csv").open("w", newline="") as handle:
            fieldnames = sorted({key for row in grad_rows for key in row})
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(grad_rows)
    if cka_rows:
        with (aggregate_dir / "cka_summary_all.csv").open("w", newline="") as handle:
            fieldnames = sorted({key for row in cka_rows for key in row})
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(cka_rows)
    return {"run_dirs": len(list(iter_run_dirs(output_root))), "grad_rows": len(grad_rows), "cka_rows": len(cka_rows)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("outputs/exp3_vqa_vla_vit_competition"))
    parser.add_argument("--aggregate-dir", type=Path, default=Path("outputs/exp3_vqa_vla_vit_competition/aggregate_csvs"))
    args = parser.parse_args()
    print(json.dumps(aggregate(args.output_root, args.aggregate_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
