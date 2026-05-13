# Exp3 VQA-VLA Competition Prep

Executor scope only. Formal jobs are intentionally blocked until data is ready.

## Entry Points Inspected

- Cotrain loop: `starVLA/training/train_starvla_cotrain.py`
- Dataloader factory: `starVLA/dataloader/__init__.py`
- VQA/VLM data path: `starVLA/dataloader/vlm_datasets.py`
- VLA/action data path: `starVLA/dataloader/lerobot_datasets.py`
- Reference cotrain config: `examples/CoTrainVLM/train_files/starvla_cotrain_libero.yaml`

## Prepared Scaffolding

- Ratio configs: `0:1`, `1:0`, `1:1`, `3:1`, `1:3`
- Import/config-only dry-run config for `QwenGR00T` with the WM Qwen3.5
  backbone resource at `/share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B`.
- Synthetic controls for separate VQA/VLA backwards, duplicate-loss cosine,
  sign-flip proxy, frozen-layer absent gradients, NaN/Inf checks, and repeated
  seed stability.
- Required per-block signal names are emitted in `logs/grad_conflict.jsonl`:
  `grad_cosine_vqa_vla`, `conflict_rate`, `conflict_severity`,
  `task_update_projection`, `CKA(init,current)` as `cka_init_current`,
  `CKA(VQA-only,mixed)` as `cka_vqa_only_mixed`, and
  `CKA(VLA-only,mixed)` as `cka_vla_only_mixed`.

## Output Layout

Synthetic dry-runs write:

`outputs/exp3_vqa_vla_vit_competition/YYYYMMDD-HHMMSS_ratio-.../`

with:

- `logs/grad_conflict.jsonl`
- `logs/cka_summary.jsonl`
- `eval_placeholders/README.md`
- `aggregate_csvs/grad_conflict_summary.csv`

Later formal aggregation can use:

`scripts/exp3_vqa_vla_competition/aggregate_exp3_outputs.py`

QwenGR00T + Qwen3.5 compatibility can be checked without loading the large
model via:

`scripts/exp3_vqa_vla_competition/check_qwengroot_qwen35_compat.py`

## Stop Conditions

Stop before formal runs if synthetic sanity checks fail, losses explode,
gradients are all zero, ratio config and sampler disagree, or task labels/data
paths are inconsistent.
