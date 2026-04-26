#!/bin/bash

# =============================================================================
# 多节点分布式训练编排脚本（4 节点）
# 执行 OXE 数据集训练: A3_1_oxe_gr00t.sh
# =============================================================================

# 切换到项目根目录
cd "$(dirname "$0")/../.." || exit 1
SCRIPT_DIR=$(pwd)

# ============================ 可配置区域 ============================
# TODO1: 需要修改为实际job id
base_prefix="job-60184a43-ac22-4f01-8411-98cb8064c9e7"

# 训练脚本（OXE 数据集训练脚本）
STAGE1_SCRIPT="/share/project/wangyihao/starVLA/examples/CoTrainVLM/train_files/run_oxe_train_sat_16_35.sh"

# 主端口 / 每节点 GPU 数
MASTER_PORT=12355
GPUS_PER_NODE=8

hosts=()
hosts+=("${base_prefix}-master-0")
for ((i=0; i<15; i++)); do
    # if [[ $i -eq 8 || $i -eq 9 ]]; then
    #     continue
    # fi
    hosts+=("${base_prefix}-worker-$i")
done
# ============================ 可配置区域 ============================

idx_list=($(seq 0 $((${#hosts[@]}-1))))
NUM_MACHINES=${#idx_list[@]}
MASTER_HOST=${hosts[${idx_list[0]}]}

echo "配置: ${NUM_MACHINES} 节点, 每节点 ${GPUS_PER_NODE} GPU, 主节点=${MASTER_HOST}, 端口=${MASTER_PORT}"

if [ ! -f "$STAGE1_SCRIPT" ]; then
  echo "错误: 训练脚本不存在: $STAGE1_SCRIPT"; exit 1
fi

usage() {
  cat <<'EOF'
用法:
  bash run_oxe_16_node.sh start   # 启动分布式训练（默认）
  bash run_oxe_16_node.sh stop    # 停止本训练相关进程（各节点）

说明:
  stop 会尽量只清理与 accelerate/torchrun/deepspeed 以及本项目训练脚本相关的进程，
  避免像 pkill python 这种误杀其他任务的做法。
EOF
}

run_distributed() {
  local TRAIN_SCRIPT="$1"
  local EXTRA_ENV="$2"

  pids=(); ssh_failed=0; NODE_RANK=0
  for idx in "${idx_list[@]}"; do
    host=${hosts[$idx]}
    env_vars="export MASTER_ADDR=${MASTER_HOST}; export MASTER_PORT=${MASTER_PORT}; export NODE_RANK=${NODE_RANK}; export NUM_MACHINES=${NUM_MACHINES}; export GPUS_PER_NODE=${GPUS_PER_NODE}; ${EXTRA_ENV}"
    echo "启动: ${host} (RANK=${NODE_RANK}) -> ${TRAIN_SCRIPT}"
    if [[ "$host" == "$(hostname)" ]]; then
      (
        eval "${env_vars}";
        bash ${TRAIN_SCRIPT}
      ) &
      pids+=($!)
    else
      if ssh -o ConnectTimeout=5 -o BatchMode=yes ${host} "echo ok" >/dev/null 2>&1; then
        ssh ${host} "cd ${SCRIPT_DIR}; ${env_vars} bash ${TRAIN_SCRIPT}" &
        pids+=($!)
      else
        echo "错误: 无法通过SSH连接到 ${host}"; ssh_failed=1
      fi
    fi
    NODE_RANK=$((NODE_RANK+1))
  done

  if [ $ssh_failed -eq 1 ]; then
    echo "错误: SSH连接失败"; exit 1
  fi

  echo "等待任务完成..."
  failed=0
  if [ ${#pids[@]} -eq 0 ]; then echo "错误: 没有成功启动任何任务"; exit 1; fi
  for pid in "${pids[@]}"; do
    if ! wait $pid; then echo "任务 ${pid} 失败"; failed=1; fi
  done
  if [ $failed -ne 0 ]; then echo "错误: 任务失败"; exit 1; fi
}

# ------------------------------ CLI ------------------------------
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

# ------------------------------ OXE 数据集训练 ------------------------------
echo "================ OXE 数据集训练开始 ================"
run_distributed "$STAGE1_SCRIPT" ""
echo "================ OXE 数据集训练完成 ================"

echo "训练流程完成。"
