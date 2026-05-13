# Exp2 / Exp3 Single-Node 8-GPU Prep

Date: 2026-05-12

Executor scope only. This note records the current approved environment
constraints and the command shape to request approval for later. Do not launch
formal training from this note without coordinator/user approval.

## Approved Environment Constraint

- Project root: `/share/project/lhh/starVLA`
- Branch: `EA`
- Conda env: `source /share/project/lyx/miniconda3/bin/activate starVLA`
- Framework for Exp2/Exp3 tests: `QwenGR00T`
- Base VLM / Qwen3.5 backbone:
  `/share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B`
- Test resource target: single node, 8 GPUs
- VLM/multi-image data reference:
  `/share/project/lhh/starVLA/examples/WM/train_files/run_wm_train_qwen35_two_query_job_dist_multiimage.sh`

## Data And Config Values To Reuse From WM Script

- `GPUS_PER_NODE=8`
- `VISIBLE_GPUS=0,1,2,3,4,5,6,7`
- `NUM_MACHINES=1`
- `NODE_RANK=0`
- `MASTER_ADDR=127.0.0.1` or the current node hostname/IP
- `MASTER_PORT` must use a free port, not stale `23456` if occupied
- `MULTIIMAGE_DATA_ROOT=/share/project/hotel/lerobot_multiimage_data_1fps/event`
- `VLA_DATA_MIX=ego1_multiimage`
- `VLM_ENABLED=true`
- `VLM_DATASET_USE=all`
- `VLM_EVAL_DATASET=all`
- `VLM_MODEL_MAX_LENGTH=4096`
- `VLM_VIDEO_MAX_FRAMES=4`
- `datasets.vlm_data.dataset_py=vlm_datasets_qwen35`
- `datasets.vla_data.dataset_py=lerobot_dataset_multiimage`
- `datasets.vla_data.fixed_layout.num_query_tokens=256`
- `datasets.vla_data.fixed_layout.image_block_max_tokens=264`
- `datasets.vla_data.fixed_layout.allow_unsupervised_query_grad=false`

## Important Divergence From WM Script

The WM reference script hardcodes:

```text
Framework_name=QwenGR00TDynamic35
```

Exp2/Exp3 must override this to:

```text
--framework.name QwenGR00T
--framework.qwenvl.base_vlm /share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B
--framework.qwenvl.vl_hidden_dim 2560
--framework.action_model.diffusion_model_cfg.cross_attention_dim 2560
```

## Draft Single-Node Command Shape

This is a draft for later approval, not an executed command:

```bash
cd /share/project/lhh/starVLA
source /share/project/lyx/miniconda3/bin/activate starVLA

export MASTER_ADDR=127.0.0.1
export MASTER_PORT=<free_port>
export NODE_RANK=0
export NUM_MACHINES=1
export GPUS_PER_NODE=8
export VISIBLE_GPUS=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES=${VISIBLE_GPUS}
export WANDB_MODE=offline
export VLM_ENABLED=true
export VLM_DATASET_USE=all
export VLM_EVAL_DATASET=all
export VLM_MODEL_MAX_LENGTH=4096
export VLM_VIDEO_MAX_FRAMES=4
export VLA_DATA_MIX=ego1_multiimage
export MULTIIMAGE_DATA_ROOT=/share/project/hotel/lerobot_multiimage_data_1fps/event

accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --main_process_ip ${MASTER_ADDR} \
  --main_process_port ${MASTER_PORT} \
  --machine_rank 0 \
  --num_machines 1 \
  --num_processes 8 \
  starVLA/training/train_starvla_cotrain.py \
  --config_yaml /share/project/lhh/starVLA/examples/WM/train_files/starvla_cotrain_nfp_multiimage.yaml \
  --framework.name QwenGR00T \
  --framework.qwenvl.base_vlm /share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B \
  --framework.qwenvl.vl_hidden_dim 2560 \
  --framework.action_model.diffusion_model_cfg.cross_attention_dim 2560 \
  --framework.use_action_policy_loss False \
  --datasets.vla_data.dataset_py lerobot_dataset_multiimage \
  --datasets.vla_data.data_root_dir ${MULTIIMAGE_DATA_ROOT} \
  --datasets.vla_data.data_mix ${VLA_DATA_MIX} \
  --datasets.vla_data.per_device_batch_size 1 \
  --datasets.vlm_data.per_device_batch_size 1 \
  --datasets.vlm_data.enabled ${VLM_ENABLED} \
  --datasets.vlm_data.dataset_py vlm_datasets_qwen35 \
  --datasets.vlm_data.dataset_use ${VLM_DATASET_USE} \
  --datasets.vlm_data.eval_dataset ${VLM_EVAL_DATASET} \
  --datasets.vlm_data.model_max_length ${VLM_MODEL_MAX_LENGTH} \
  --datasets.vlm_data.video_max_frames ${VLM_VIDEO_MAX_FRAMES} \
  --datasets.vla_data.fixed_layout.enabled true \
  --datasets.vla_data.fixed_layout.num_query_tokens 256 \
  --datasets.vla_data.fixed_layout.learnable_query_tokens true \
  --datasets.vla_data.fixed_layout.allow_unsupervised_query_grad false \
  --datasets.vla_data.fixed_layout.image_block_max_tokens 264 \
  --datasets.vla_data.fixed_layout.instruction_max_tokens 192 \
  --trainer.vla_data.video_backend multiimage \
  --trainer.max_train_steps <approved_steps> \
  --trainer.logging_frequency <approved_logging_frequency> \
  --trainer.eval_interval 1000000 \
  --run_root_dir ./results/Checkpoints \
  --run_id <approved_run_id>
```

## Verified So Far

- Qwen3.5 base directory exists.
- Multi-image data root exists.
- `Qwen3_5ForConditionalGeneration` imports in the `starVLA` env.
- Exp2/Exp3 no-load compatibility checks pass with `QwenGR00T` and Qwen3.5.
- No formal training/evaluation process is running.

## Approval Gate

Before launch, report and wait for approval on:

- Exact Exp2/Exp3 run ID.
- Exact run matrix item or ratio.
- Exact `MASTER_PORT`.
- Exact `MAX_TRAIN_STEPS` for smoke test.
- Exact output directory.
- Stopping condition.
