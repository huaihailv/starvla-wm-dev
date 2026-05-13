#!/usr/bin/env bash
set -euo pipefail

# Single-node 8-GPU smoke test for QwenGR00T with the Qwen3.5 backbone.
# This is a launch/check script, not a formal experiment. Keep MAX_TRAIN_STEPS
# small unless the coordinator explicitly approves a longer run.

cd /share/project/lhh/starVLA
source /share/project/lyx/miniconda3/bin/activate starVLA
ulimit -n 1048576

export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-51317}
export NODE_RANK=0
export NUM_MACHINES=1
export GPUS_PER_NODE=8
export VISIBLE_GPUS=${VISIBLE_GPUS:-0,1,2,3,4,5,6,7}
export CUDA_VISIBLE_DEVICES=${VISIBLE_GPUS}
export TOTAL_GPUS=8

export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_100,mlx5_101,mlx5_102,mlx5_103,mlx5_104,mlx5_105,mlx5_106,mlx5_107}
export NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-7}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET,GRAPH,ENV}
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-1048576}
export TORCH_NCCL_DUMP_ON_TIMEOUT=${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-3600}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-3600}
export LIBAV_LOG_LEVEL=0
export AV_LOG_LEVEL=quiet
export WANDB_MODE=offline
export PYTHONPATH=/share/project/lhh/starVLA:
export ACCELERATE_DEEPSPEED_CONFIG_FILE=/share/project/lhh/starVLA/examples/SimplerEnv/train_files/ds_config_qwengroot_qwen35_bridge_bs16.json
export ACCELERATE_GRADIENT_ACCUMULATION_STEPS=1
export ACCELERATE_GRADIENT_CLIPPING=1.0

base_vlm=/share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B
config_yaml=/share/project/lhh/starVLA/examples/SimplerEnv/train_files/starvla_cotrain_oxe.yaml
multiimage_data_root=${VLA_DATA_ROOT:-/share/project/lhh/starVLA/playground/datasets}
data_mix=${VLA_DATA_MIX:-bridge}
vlm_enabled=${VLM_ENABLED:-true}
vlm_dataset_use=${VLM_DATASET_USE:-academic_0_30_s%1}
vlm_eval_dataset=${VLM_EVAL_DATASET:-${vlm_dataset_use}}
vlm_model_max_length=${VLM_MODEL_MAX_LENGTH:-4096}
vlm_video_max_frames=${VLM_VIDEO_MAX_FRAMES:-4}
max_train_steps=${MAX_TRAIN_STEPS:-5000}
logging_frequency=${LOGGING_FREQUENCY:-1}
vlm_loss_scale=${VLM_LOSS_SCALE:-0.4}
freeze_modules=${FREEZE_MODULES:-qwen_vl_interface.model.model.visual}
run_root_dir=./results/Checkpoints
run_id=${RUN_ID:-qwengroot_qwen35_bridge_cotrain_full_$(date +%Y%m%d_%H%M%S)}
output_dir=${run_root_dir}/${run_id}
log_dir=${output_dir}/logs
mkdir -p "${log_dir}"
node_log_file=${log_dir}/node_0.log

cp "$0" "${output_dir}/"

echo "============================================================================="
echo "QwenGR00T + Qwen3.5 bridge co-train experiment"
echo "============================================================================="
echo "run_id: ${run_id}"
echo "output_dir: ${output_dir}"
echo "base_vlm: ${base_vlm}"
echo "config_yaml: ${config_yaml}"
echo "multiimage_data_root: ${multiimage_data_root}"
echo "data_mix: ${data_mix}"
echo "VLM_DATASET_USE: ${vlm_dataset_use}"
echo "MAX_TRAIN_STEPS: ${max_train_steps}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "MASTER_ADDR: ${MASTER_ADDR}"
echo "MASTER_PORT: ${MASTER_PORT}"
echo "launcher: torchrun --standalone"
echo "freeze_modules: ${freeze_modules}"
echo "trainer.loss_scale.vlm: ${vlm_loss_scale}"
echo "============================================================================="

torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  starVLA/training/train_starvla_cotrain.py \
  --config_yaml ${config_yaml} \
  --framework.name QwenGR00T \
  --framework.qwenvl.vl_hidden_dim 2560 \
  --framework.action_model.diffusion_model_cfg.cross_attention_dim 2560 \
  --framework.use_action_policy_loss False \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --datasets.vla_data.dataset_py lerobot_datasets \
  --datasets.vla_data.data_root_dir ${multiimage_data_root} \
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.future_offset 8 \
  --datasets.vla_data.load_all_data_for_training false \
  --datasets.vla_data.process_data_before_model true \
  --datasets.vla_data.text_first false \
  --datasets.vla_data.fixed_layout.enabled true \
  --datasets.vla_data.fixed_layout.num_query_tokens ${VLA_NUM_QUERY_TOKENS:-64} \
  --datasets.vla_data.fixed_layout.learnable_query_tokens true \
  --datasets.vla_data.fixed_layout.allow_unsupervised_query_grad false \
  --datasets.vla_data.fixed_layout.instruction_max_tokens 192 \
  --datasets.vla_data.per_device_batch_size ${VLA_PER_DEVICE_BATCH_SIZE:-16} \
  --datasets.vlm_data.per_device_batch_size 1 \
  --datasets.vlm_data.enabled ${vlm_enabled} \
  --datasets.vlm_data.dataset_py vlm_datasets_qwen35 \
  --datasets.vlm_data.dataset_use ${vlm_dataset_use} \
  --datasets.vlm_data.eval_dataset ${vlm_eval_dataset} \
  --datasets.vlm_data.build_eval_dataset false \
  --datasets.vlm_data.model_max_length ${vlm_model_max_length} \
  --datasets.vlm_data.video_max_frames ${vlm_video_max_frames} \
  --datasets.vlm_data.video_max_frame_pixels ${VLM_VIDEO_MAX_FRAME_PIXELS:-65536} \
  --datasets.vlm_data.video_min_frame_pixels ${VLM_VIDEO_MIN_FRAME_PIXELS:-784} \
  --trainer.freeze_modules "${freeze_modules}" \
  --trainer.loss_scale.vlm ${vlm_loss_scale} \
  --trainer.max_train_steps ${max_train_steps} \
  --trainer.save_interval 5000 \
  --trainer.logging_frequency ${logging_frequency} \
  --trainer.eval_interval 1000000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project Wm_Pretrain_Stage1_MultiImage \
  --wandb_entity cmyopi \
  2>&1 | tee "${node_log_file}"
