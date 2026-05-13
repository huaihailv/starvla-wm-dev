# Exp2 ViT Layer-Gradient Prep Status

Scope: Executor-only scaffolding for QwenGR00T + Qwen3.5 compatibility checks and synthetic instrumentation dry-runs. Formal training and evaluation runs require explicit user approval and must not be started by this scaffold.

Current resource expectation:

- Framework: `QwenGR00T`
- Qwen3.5 base VLM resource: `/share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B`
- Output root: `outputs/exp2_vit_layer_gradient`

Dry-run gate:

- Script: `scripts/exp2_vit_layer_gradient/dryrun_gate.py`
- Config placeholder: `configs/exp2_vit_layer_gradient/qwengroot_qwen35_dryrun.yaml`
- Writes: `outputs/exp2_vit_layer_gradient/YYYYMMDD_HHMMSS/dryrun/instrumentation_check.json`
- Writes: `outputs/exp2_vit_layer_gradient/YYYYMMDD_HHMMSS/dryrun/layer_map.csv`
- Writes: `outputs/exp2_vit_layer_gradient/YYYYMMDD_HHMMSS/dryrun/dryrun_metrics.jsonl`

The gate uses a tiny synthetic ViT-like model. It does not load datasets, checkpoints, or the real Qwen3.5 model. It checks activation hooks, activation-gradient hooks, parameter gradients, checkpoint/update diff logic, fixed probe activation storage, CKA/drift calculation, required per-layer metrics, and trainable parameter counts for freeze settings.

Run matrix placeholders:

- R0: frozen ViT plus trainable action head, seed 0
- R1: last-k ViT blocks unfreezed, seed 0
- R2: full ViT finetune, seed 0
- R3: early/middle/late band unfreeze placeholders, seed 0

