#!/bin/bash

# =============================================================================
# Per-node training entry — multi-image variant of
# run_wm_train_qwen35_two_query_job_dist.sh. Routes the dataloader to
# lerobot_dataset_multiimage (event causal prediction over subtask/atomic
# indices, JPEG per-frame images) on the agibot_world_multiimage mixture.
# Intended to be launched by run_wm_train_node16_two_query_job_dist_multiimage.sh.
# =============================================================================

set -u
set -o pipefail

if [ -z "${MASTER_ADDR:-}" ]; then
    echo "错误: MASTER_ADDR 未设置"
    echo "   请设置主节点IP地址: export MASTER_ADDR=<主节点IP>"
    exit 1
fi

if [ -z "${MASTER_PORT:-}" ]; then
    export MASTER_PORT=23456
    echo "使用默认MASTER_PORT: ${MASTER_PORT}"
fi

if [ -z "${NODE_RANK:-}" ]; then
    echo "错误: NODE_RANK 未设置"
    echo "   主节点设置为: export NODE_RANK=0"
    echo "   从节点设置为: export NODE_RANK=1,2,3,..."
    exit 1
fi

if [ -z "${NUM_MACHINES:-}" ]; then
    echo "错误: NUM_MACHINES 未设置"
    echo "   请设置总节点数: export NUM_MACHINES=<节点数>"
    exit 1
fi

if [ -z "${GPUS_PER_NODE:-}" ]; then
    export GPUS_PER_NODE=8
    echo "使用默认GPUS_PER_NODE: ${GPUS_PER_NODE}"
fi

VISIBLE_GPUS=${VISIBLE_GPUS:-0,1,2,3,4,5,6,7}
IFS=, read -r -a visible_gpu_array <<< "${VISIBLE_GPUS}"
if [ ${#visible_gpu_array[@]} -ne ${GPUS_PER_NODE} ]; then
    echo "错误: VISIBLE_GPUS(${VISIBLE_GPUS}) 数量必须等于 GPUS_PER_NODE(${GPUS_PER_NODE})"
    exit 1
fi
export CUDA_VISIBLE_DEVICES=${VISIBLE_GPUS}

TOTAL_GPUS=$((NUM_MACHINES * GPUS_PER_NODE))

echo "环境变量检查通过"
echo "   - MASTER_ADDR: ${MASTER_ADDR}"
echo "   - MASTER_PORT: ${MASTER_PORT}"
echo "   - NODE_RANK: ${NODE_RANK}"
echo "   - NUM_MACHINES: ${NUM_MACHINES}"
echo "   - GPUS_PER_NODE: ${GPUS_PER_NODE}"
echo "   - VISIBLE_GPUS: ${VISIBLE_GPUS}"
echo "   - CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "   - TOTAL_GPUS: ${TOTAL_GPUS}"
echo "RANK: ${NODE_RANK}"
echo "WORLD_SIZE: ${NUM_MACHINES}"

pkill -f torchrun || true
pkill -f accelerate || true
pkill -f "starVLA/training" || true
sleep 1

cd /share/project/lhh/starVLA || exit 1
source /share/project/lyx/miniconda3/bin/activate starVLA
ulimit -n 1048576

export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_100,mlx5_101,mlx5_102,mlx5_103,mlx5_104,mlx5_105,mlx5_106,mlx5_107}
export NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-7}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
# Verbose NCCL logging so IB / fabric problems leave fingerprints (HCA, peer IP,
# channel) in node logs. INFO is reasonably noisy but not torrential; bump to
# TRACE only when chasing a specific bug.
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET,GRAPH,ENV}
export LIBAV_LOG_LEVEL=0
export AV_LOG_LEVEL=quiet

export MASTER_ADDR
export MASTER_PORT
export NODE_RANK
export NUM_MACHINES
export GPUS_PER_NODE
export VISIBLE_GPUS
export CUDA_VISIBLE_DEVICES
export TOTAL_GPUS

Framework_name=QwenGR00TDynamic35
freeze_module_list='action_model,qwen_vl_interface.model.model.visual'
base_vlm=/share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B
config_yaml=/share/project/lhh/starVLA/examples/WM/train_files/starvla_cotrain_nfp_multiimage.yaml
# Multi-image data root and mixture (overrides yaml defaults so the mix can be
# swapped via env without editing yaml).
multiimage_data_root=${MULTIIMAGE_DATA_ROOT:-/share/project/hotel/lerobot_multiimage_data_1fps/event}
data_mix=${VLA_DATA_MIX:-ego1_multiimage}
run_root_dir=./results/Checkpoints
run_id=${JOB_DIST_RUN_ID:-job_dist_qwen35_two_query_short_long_multiimage_manual}
num_query_tokens=${TWO_QUERY_NUM_QUERY_TOKENS:-256}
image_block_max_tokens=${TWO_QUERY_IMAGE_BLOCK_MAX_TOKENS:-264}
allow_unsupervised_query_grad=${ALLOW_UNSUPERVISED_QUERY_GRAD:-false}
vlm_enabled=${VLM_ENABLED:-true}
vlm_dataset_use=${VLM_DATASET_USE:-all}
vlm_eval_dataset=${VLM_EVAL_DATASET:-${vlm_dataset_use}}
vlm_build_eval_dataset=${VLM_BUILD_EVAL_DATASET:-false}
vlm_model_max_length=${VLM_MODEL_MAX_LENGTH:-4096}
vlm_video_max_frames=${VLM_VIDEO_MAX_FRAMES:-4}
max_train_steps=${MAX_TRAIN_STEPS:-148756}
logging_frequency=${LOGGING_FREQUENCY:-100}

export WANDB_MODE=offline
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-1048576}
export TORCH_NCCL_DUMP_ON_TIMEOUT=${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}
# Lengthen NCCL collective / heartbeat timeouts so cold-start skew on rank 0
# (wandb init, optimizer init, dataloader prefetch with bad samples) does not
# trip the default 600s watchdog and abort the whole job.
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-3600}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-3600}

output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}"

log_dir=$(cd "${output_dir}" && pwd)/logs
mkdir -p "${log_dir}"

cp "$0" "${output_dir}/"
export WORKER_LOG_DIR=${log_dir}

echo "============================================================================="
echo "StarVLA ${Framework_name} Training - Two-query WM short/long (multi-image)"
echo "============================================================================="
echo "数据集混合: ${data_mix}"
echo "最大训练步数: ${max_train_steps}"
echo "日志频率: ${logging_frequency}"
echo "框架: ${Framework_name}"
echo "Multi-image 数据根目录: ${multiimage_data_root}"
echo "输出路径: ${output_dir}"
echo "两组 query 配置:"
echo "   - num_query_tokens: ${num_query_tokens}"
echo "   - image_block_max_tokens: ${image_block_max_tokens}"
echo "   - allow_unsupervised_query_grad: ${allow_unsupervised_query_grad}"
echo "VLM 数据配置:"
echo "   - enabled: ${vlm_enabled}"
echo "   - dataset_use: ${vlm_dataset_use}"
echo "   - eval_dataset: ${vlm_eval_dataset}"
echo "   - build_eval_dataset: ${vlm_build_eval_dataset}"
echo "   - model_max_length: ${vlm_model_max_length}"
echo "   - video_max_frames: ${vlm_video_max_frames}"
echo "分布式配置:"
echo "   - 节点数: ${NUM_MACHINES}"
echo "   - 每节点GPU数: ${GPUS_PER_NODE}"
echo "   - 可见GPU: ${CUDA_VISIBLE_DEVICES}"
echo "   - 总GPU数: ${TOTAL_GPUS}"
echo "   - 当前节点Rank: ${NODE_RANK}"
echo "   - Master地址: ${MASTER_ADDR}"
echo "   - Master端口: ${MASTER_PORT}"
echo "日志保存:"
echo "   - 节点日志: ${log_dir}/node_${NODE_RANK}.log"
echo "   - Worker日志: ${log_dir}/worker_*.log"
echo "============================================================================="

node_log_file=${log_dir}/node_${NODE_RANK}.log
> "${node_log_file}"

# Notes on data routing:
#   - dataset_py is set to lerobot_dataset_multiimage in the yaml; it dispatches
#     to get_vla_dataset_multiimage and reuses the same collate_fn / worker_init_fn
#     as lerobot_datasets, so left-pad and fixed_layout positions are unchanged.
#   - video_backend is forwarded for parent compatibility but the JPEG path
#     overrides get_video, so it is effectively a no-op here.
accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --main_process_ip ${MASTER_ADDR} \
  --main_process_port ${MASTER_PORT} \
  --machine_rank ${NODE_RANK} \
  --num_machines ${NUM_MACHINES} \
  --num_processes ${TOTAL_GPUS} \
  starVLA/training/train_starvla_cotrain.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.qwenvl.vl_hidden_dim 2560 \
  --framework.action_model.diffusion_model_cfg.cross_attention_dim 2560 \
  --framework.use_action_policy_loss False \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --datasets.vla_data.dataset_py lerobot_dataset_multiimage \
  --datasets.vla_data.data_root_dir ${multiimage_data_root} \
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 1 \
  --datasets.vlm_data.per_device_batch_size 1 \
  --datasets.vlm_data.enabled ${vlm_enabled} \
  --datasets.vlm_data.dataset_py vlm_datasets_qwen35 \
  --datasets.vlm_data.dataset_use ${vlm_dataset_use} \
  --datasets.vlm_data.eval_dataset ${vlm_eval_dataset} \
  --datasets.vlm_data.build_eval_dataset ${vlm_build_eval_dataset} \
  --datasets.vlm_data.model_max_length ${vlm_model_max_length} \
  --datasets.vlm_data.video_max_frames ${vlm_video_max_frames} \
  --datasets.vla_data.fixed_layout.enabled true \
  --datasets.vla_data.fixed_layout.num_query_tokens ${num_query_tokens} \
  --datasets.vla_data.fixed_layout.learnable_query_tokens true \
  --datasets.vla_data.fixed_layout.allow_unsupervised_query_grad ${allow_unsupervised_query_grad} \
  --datasets.vla_data.fixed_layout.image_block_max_tokens ${image_block_max_tokens} \
  --datasets.vla_data.fixed_layout.instruction_max_tokens 192 \
  --trainer.vla_data.video_backend multiimage \
  --trainer.freeze_modules "${freeze_module_list}" \
  --trainer.max_train_steps ${max_train_steps} \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency ${logging_frequency} \
  --trainer.eval_interval 1000000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project Wm_Pretrain_Stage1_MultiImage \
  --wandb_entity cmyopi \
  2>&1 | tee "${node_log_file}"

if [ $? -eq 0 ]; then
    echo "============================================================================="
    echo "训练完成"
    echo "模型保存在: ${output_dir}"
    echo "============================================================================="
else
    echo "============================================================================="
    echo "训练失败"
    echo "请检查日志: ${output_dir}"
    echo "============================================================================="
    exit 1
fi
