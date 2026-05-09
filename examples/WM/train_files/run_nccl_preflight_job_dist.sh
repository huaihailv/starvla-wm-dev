#!/bin/bash

# =============================================================================
# Per-node NCCL preflight entry.
#
# Launch this on the same nodes and with the same distributed environment as the
# training job. It runs scripts/nccl_preflight.py instead of loading model/data.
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

cd /share/project/lhh/starVLA || exit 1
source /share/project/lyx/miniconda3/bin/activate starVLA
ulimit -n 1048576

export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_100,mlx5_101,mlx5_102,mlx5_103,mlx5_104,mlx5_105,mlx5_106,mlx5_107}
export NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-7}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET}
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-1048576}
export TORCH_NCCL_DUMP_ON_TIMEOUT=${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}

export MASTER_ADDR
export MASTER_PORT
export NODE_RANK
export NUM_MACHINES
export GPUS_PER_NODE
export VISIBLE_GPUS
export CUDA_VISIBLE_DEVICES
export TOTAL_GPUS

run_root_dir=${NCCL_PREFLIGHT_RUN_ROOT:-./results/Checkpoints}
run_id=${NCCL_PREFLIGHT_RUN_ID:-nccl_preflight_$(date +%Y%m%d_%H%M%S)}
output_dir=${run_root_dir}/${run_id}
log_dir=$(cd "$(mkdir -p "${output_dir}/logs" && echo "${output_dir}")" && pwd)/logs
node_log_file=${log_dir}/node_${NODE_RANK}.log
cp "$0" "${output_dir}/"
> "${node_log_file}"

preflight_iters=${NCCL_PREFLIGHT_ITERS:-3}
preflight_all_reduce_mb=${NCCL_PREFLIGHT_ALL_REDUCE_MB:-256}
preflight_broadcast_mb=${NCCL_PREFLIGHT_BROADCAST_MB:-16}
preflight_broadcast_src=${NCCL_PREFLIGHT_BROADCAST_SRC:-all}
preflight_timeout_sec=${NCCL_PREFLIGHT_TIMEOUT_SEC:-600}

echo "============================================================================="
echo "StarVLA NCCL Preflight"
echo "============================================================================="
echo "分布式配置:"
echo "   - 节点数: ${NUM_MACHINES}"
echo "   - 每节点GPU数: ${GPUS_PER_NODE}"
echo "   - 可见GPU: ${CUDA_VISIBLE_DEVICES}"
echo "   - 总GPU数: ${TOTAL_GPUS}"
echo "   - 当前节点Rank: ${NODE_RANK}"
echo "   - Master地址: ${MASTER_ADDR}"
echo "   - Master端口: ${MASTER_PORT}"
echo "NCCL配置:"
echo "   - NCCL_SOCKET_IFNAME: ${NCCL_SOCKET_IFNAME}"
echo "   - NCCL_IB_HCA: ${NCCL_IB_HCA}"
echo "   - NCCL_IB_GID_INDEX: ${NCCL_IB_GID_INDEX}"
echo "   - NCCL_IB_DISABLE: ${NCCL_IB_DISABLE}"
echo "预检配置:"
echo "   - iters: ${preflight_iters}"
echo "   - all_reduce_mb: ${preflight_all_reduce_mb}"
echo "   - broadcast_mb: ${preflight_broadcast_mb}"
echo "   - broadcast_src: ${preflight_broadcast_src}"
echo "   - timeout_sec: ${preflight_timeout_sec}"
echo "日志保存:"
echo "   - 节点日志: ${node_log_file}"
echo "============================================================================="

accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --main_process_ip ${MASTER_ADDR} \
  --main_process_port ${MASTER_PORT} \
  --machine_rank ${NODE_RANK} \
  --num_machines ${NUM_MACHINES} \
  --num_processes ${TOTAL_GPUS} \
  scripts/nccl_preflight.py \
  --timeout-sec "${preflight_timeout_sec}" \
  --iters "${preflight_iters}" \
  --all-reduce-mb "${preflight_all_reduce_mb}" \
  --broadcast-mb "${preflight_broadcast_mb}" \
  --broadcast-src "${preflight_broadcast_src}" \
  2>&1 | tee -a "${node_log_file}"

exit_code=${PIPESTATUS[0]}
if [ ${exit_code} -eq 0 ]; then
    echo "NCCL preflight completed successfully on NODE_RANK=${NODE_RANK}"
else
    echo "NCCL preflight failed on NODE_RANK=${NODE_RANK} with exit_code=${exit_code}"
fi
exit ${exit_code}
