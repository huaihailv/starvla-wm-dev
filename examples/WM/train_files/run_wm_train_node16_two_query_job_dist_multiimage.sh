#!/bin/bash

# =============================================================================
# job-dist multi-node launcher (16 nodes) — multi-image variant.
# Drives QwenGR00TDynamic35 two-query short/long WM training on the
# multi-image (per-frame JPEG) lerobot dataset with event causal prediction.
# =============================================================================

set -u
set -o pipefail

cd "$(dirname "$0")/../.." || exit 1
SCRIPT_DIR=$(pwd)

# ============================ job-dist settings ==============================
base_prefix=${BASE_PREFIX:-job-181c5728-9c2f-4770-b188-0043e73fcab3}

STAGE1_SCRIPT="/share/project/lhh/starVLA/examples/WM/train_files/run_wm_train_qwen35_two_query_job_dist_multiimage.sh"

MASTER_PORT=${MASTER_PORT:-23456}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
VISIBLE_GPUS=${VISIBLE_GPUS:-0,1,2,3,4,5,6,7}
TWO_QUERY_NUM_QUERY_TOKENS=${TWO_QUERY_NUM_QUERY_TOKENS:-256}
TWO_QUERY_IMAGE_BLOCK_MAX_TOKENS=${TWO_QUERY_IMAGE_BLOCK_MAX_TOKENS:-264}
ALLOW_UNSUPERVISED_QUERY_GRAD=${ALLOW_UNSUPERVISED_QUERY_GRAD:-false}
VLM_ENABLED=${VLM_ENABLED:-true}
VLM_DATASET_USE=${VLM_DATASET_USE:-all}
VLM_EVAL_DATASET=${VLM_EVAL_DATASET:-${VLM_DATASET_USE}}
VLM_MODEL_MAX_LENGTH=${VLM_MODEL_MAX_LENGTH:-2048}
VLM_VIDEO_MAX_FRAMES=${VLM_VIDEO_MAX_FRAMES:-4}
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-148756}
LOGGING_FREQUENCY=${LOGGING_FREQUENCY:-100}
# Default to the multi-image agibot mixture; can be overridden per-launch.
VLA_DATA_MIX=${VLA_DATA_MIX:-agibot_world_multiimage}
MULTIIMAGE_DATA_ROOT=${MULTIIMAGE_DATA_ROOT:-/share/project/hotel/lerobot_multiimage_data_1fps/event}
NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_100,mlx5_101,mlx5_102,mlx5_103,mlx5_104,mlx5_105,mlx5_106,mlx5_107}
NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-7}
EXCLUDE_WORKERS=${EXCLUDE_WORKERS:-}

hosts=()
hosts+=("${base_prefix}-master-0")
for ((i=0; i<15; i++)); do
    skip_worker=false
    IFS=, read -r -a excluded_worker_array <<< "${EXCLUDE_WORKERS}"
    for excluded_worker in "${excluded_worker_array[@]}"; do
        if [ "${i}" = "${excluded_worker}" ]; then
            skip_worker=true
            break
        fi
    done
    if [ "${skip_worker}" = true ]; then
        continue
    fi
    hosts+=("${base_prefix}-worker-$i")
done

JOB_DIST_RUN_ID=${JOB_DIST_RUN_ID:-job_dist_qwen35_two_query_short_long_multiimage_$(date +%Y%m%d_%H%M%S)}
# =============================================================================

idx_list=($(seq 0 $((${#hosts[@]}-1))))
NUM_MACHINES=${#idx_list[@]}
MASTER_HOST=${hosts[${idx_list[0]}]}

echo "配置: ${NUM_MACHINES} 节点, 每节点 ${GPUS_PER_NODE} GPU, 主节点=${MASTER_HOST}, 端口=${MASTER_PORT}"
echo "RUN_ID: ${JOB_DIST_RUN_ID}"
echo "VISIBLE_GPUS: ${VISIBLE_GPUS}"
echo "TWO_QUERY_NUM_QUERY_TOKENS: ${TWO_QUERY_NUM_QUERY_TOKENS}"
echo "TWO_QUERY_IMAGE_BLOCK_MAX_TOKENS: ${TWO_QUERY_IMAGE_BLOCK_MAX_TOKENS}"
echo "ALLOW_UNSUPERVISED_QUERY_GRAD: ${ALLOW_UNSUPERVISED_QUERY_GRAD}"
echo "VLM_ENABLED: ${VLM_ENABLED}"
echo "VLM_DATASET_USE: ${VLM_DATASET_USE}"
echo "VLM_EVAL_DATASET: ${VLM_EVAL_DATASET}"
echo "VLM_MODEL_MAX_LENGTH: ${VLM_MODEL_MAX_LENGTH}"
echo "VLM_VIDEO_MAX_FRAMES: ${VLM_VIDEO_MAX_FRAMES}"
echo "MAX_TRAIN_STEPS: ${MAX_TRAIN_STEPS}"
echo "LOGGING_FREQUENCY: ${LOGGING_FREQUENCY}"
echo "VLA_DATA_MIX: ${VLA_DATA_MIX}"
echo "MULTIIMAGE_DATA_ROOT: ${MULTIIMAGE_DATA_ROOT}"
echo "NCCL_IB_DISABLE: ${NCCL_IB_DISABLE}"
echo "NCCL_SOCKET_IFNAME: ${NCCL_SOCKET_IFNAME}"
echo "NCCL_IB_HCA: ${NCCL_IB_HCA}"
echo "EXCLUDE_WORKERS: ${EXCLUDE_WORKERS:-none}"

if [ ! -f "$STAGE1_SCRIPT" ]; then
  echo "错误: 训练脚本不存在: $STAGE1_SCRIPT"
  exit 1
fi

usage() {
  cat <<'EOF'
用法:
  bash run_wm_train_node16_two_query_job_dist_multiimage.sh start
  bash run_wm_train_node16_two_query_job_dist_multiimage.sh stop
  bash run_wm_train_node16_two_query_job_dist_multiimage.sh help

可选环境变量:
  JOB_DIST_RUN_ID=...                         # 指定输出 run_id
  MASTER_PORT=23456                           # 指定 master 端口
  VISIBLE_GPUS=0,1,2,3,4,5,6,7                # 每节点可见 GPU
  TWO_QUERY_NUM_QUERY_TOKENS=256              # 每组 learnable patch query 长度
  TWO_QUERY_IMAGE_BLOCK_MAX_TOKENS=264        # 图像 block token 长度
  ALLOW_UNSUPERVISED_QUERY_GRAD=false|true    # 无监督 query 前缀梯度反传
  VLM_ENABLED=true|false                      # VLM 数据是否启用
  VLM_DATASET_USE=all                         # VLM 数据集名
  VLM_EVAL_DATASET=all                        # VLM eval 数据集名
  VLM_MODEL_MAX_LENGTH=2048                   # VLM 文本最大长度
  VLM_VIDEO_MAX_FRAMES=4                      # 切到视频 VLM 时的最大帧数
  EXCLUDE_WORKERS=7                           # 逗号分隔
  VLA_DATA_MIX=agibot_world_multiimage        # multi-image 混合名
  MULTIIMAGE_DATA_ROOT=/share/...             # multi-image 数据根目录

说明:
  本脚本使用 starvla_cotrain_nfp_multiimage.yaml；vla_data 使用
  lerobot_dataset_multiimage 加载器（基于 subtask_index / atomic_index 的
  event 因果预测，每个 base step 双倍化为 subtask + atomic 两条样本）。
  数据根目录默认为 /share/project/hotel/lerobot_multiimage_data_1fps/event。
EOF
}

stop_distributed() {
  for idx in "${idx_list[@]}"; do
    host=${hosts[$idx]}
    echo "停止: ${host}"
    if [[ "$host" == "$(hostname)" ]]; then
      pkill -f "starVLA/training/train_starvla_cotrain.py" || true
      pkill -f "accelerate launch" || true
      pkill -f "torchrun" || true
    else
      ssh -o ConnectTimeout=5 -o BatchMode=yes "${host}" \
        'pkill -f "starVLA/training/train_starvla_cotrain.py" || true; pkill -f "accelerate launch" || true; pkill -f "torchrun" || true' &
    fi
  done
  wait
}

run_distributed() {
  local TRAIN_SCRIPT="$1"

  pids=()
  ssh_failed=0
  NODE_RANK=0
  for idx in "${idx_list[@]}"; do
    host=${hosts[$idx]}
    env_vars="export MASTER_ADDR=${MASTER_HOST}; export MASTER_PORT=${MASTER_PORT}; export NODE_RANK=${NODE_RANK}; export NUM_MACHINES=${NUM_MACHINES}; export GPUS_PER_NODE=${GPUS_PER_NODE}; export VISIBLE_GPUS=${VISIBLE_GPUS}; export JOB_DIST_RUN_ID=${JOB_DIST_RUN_ID}; export TWO_QUERY_NUM_QUERY_TOKENS=${TWO_QUERY_NUM_QUERY_TOKENS}; export TWO_QUERY_IMAGE_BLOCK_MAX_TOKENS=${TWO_QUERY_IMAGE_BLOCK_MAX_TOKENS}; export ALLOW_UNSUPERVISED_QUERY_GRAD=${ALLOW_UNSUPERVISED_QUERY_GRAD}; export VLM_ENABLED=${VLM_ENABLED}; export VLM_DATASET_USE=${VLM_DATASET_USE}; export VLM_EVAL_DATASET=${VLM_EVAL_DATASET}; export VLM_MODEL_MAX_LENGTH=${VLM_MODEL_MAX_LENGTH}; export VLM_VIDEO_MAX_FRAMES=${VLM_VIDEO_MAX_FRAMES}; export MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS}; export LOGGING_FREQUENCY=${LOGGING_FREQUENCY}; export VLA_DATA_MIX=${VLA_DATA_MIX}; export MULTIIMAGE_DATA_ROOT=${MULTIIMAGE_DATA_ROOT}; export NCCL_IB_DISABLE=${NCCL_IB_DISABLE}; export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}; export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME}; export NCCL_IB_HCA=${NCCL_IB_HCA}; export NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX}; export EXCLUDE_WORKERS=${EXCLUDE_WORKERS};"
    echo "启动: ${host} (RANK=${NODE_RANK}) -> ${TRAIN_SCRIPT}"
    if [[ "$host" == "$(hostname)" ]]; then
      (
        eval "${env_vars}"
        bash "${TRAIN_SCRIPT}"
      ) &
      pids+=($!)
    else
      if ssh -o ConnectTimeout=5 -o BatchMode=yes "${host}" "echo ok" >/dev/null 2>&1; then
        ssh "${host}" "cd ${SCRIPT_DIR}; ${env_vars} bash ${TRAIN_SCRIPT}" &
        pids+=($!)
      else
        echo "错误: 无法通过SSH连接到 ${host}"
        ssh_failed=1
      fi
    fi
    NODE_RANK=$((NODE_RANK+1))
  done

  if [ $ssh_failed -eq 1 ]; then
    echo "错误: SSH连接失败"
    exit 1
  fi

  echo "等待任务完成..."
  failed=0
  if [ ${#pids[@]} -eq 0 ]; then
    echo "错误: 没有成功启动任何任务"
    exit 1
  fi
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      echo "任务 ${pid} 失败"
      failed=1
    fi
  done
  if [ $failed -ne 0 ]; then
    echo "错误: 任务失败"
    exit 1
  fi
}

ACTION="${1:-start}"
case "${ACTION}" in
  start)
    ;;
  stop)
    stop_distributed
    exit 0
    ;;
  -h|--help|help)
    usage
    exit 0
    ;;
  *)
    echo "错误: 不支持的命令: ${ACTION}"
    usage
    exit 1
    ;;
esac

echo "================ job-dist multi-image two-query WM 训练开始 ================"
run_distributed "$STAGE1_SCRIPT"
echo "================ job-dist multi-image two-query WM 训练完成 ================"

echo "训练流程完成。"
