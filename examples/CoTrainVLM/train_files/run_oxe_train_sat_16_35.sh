#!/bin/bash

if [ -z "$MASTER_ADDR" ]; then
    echo "❌ 错误: MASTER_ADDR 未设置"
    echo "   请设置主节点IP地址: export MASTER_ADDR=<主节点IP>"
    exit 1
fi

if [ -z "$MASTER_PORT" ]; then
    export MASTER_PORT=12357
    echo "📡 使用默认MASTER_PORT: ${MASTER_PORT}"
fi

if [ -z "$NODE_RANK" ]; then
    echo "❌ 错误: NODE_RANK 未设置"
    echo "   主节点设置为: export NODE_RANK=0"
    echo "   从节点设置为: export NODE_RANK=1,2,3,..."
    exit 1
fi

if [ -z "$NUM_MACHINES" ]; then
    echo "❌ 错误: NUM_MACHINES 未设置"
    echo "   请设置总节点数: export NUM_MACHINES=<节点数>"
    exit 1
fi

if [ -z "$GPUS_PER_NODE" ]; then
    export GPUS_PER_NODE=8
    echo "📡 使用默认GPUS_PER_NODE: ${GPUS_PER_NODE}"
fi

# 计算总GPU数量
TOTAL_GPUS=$((NUM_MACHINES * GPUS_PER_NODE))

echo "✓ 环境变量检查通过"
echo "   - MASTER_ADDR: ${MASTER_ADDR}"
echo "   - MASTER_PORT: ${MASTER_PORT}"
echo "   - NODE_RANK: ${NODE_RANK}"
echo "   - NUM_MACHINES: ${NUM_MACHINES}"
echo "   - GPUS_PER_NODE: ${GPUS_PER_NODE}"
echo "   - TOTAL_GPUS: ${TOTAL_GPUS}"

echo "RANK: $NODE_RANK"
echo "WORLD_SIZE: $NUM_MACHINES"

# 清理可能存在的进程
pkill -f torchrun
pkill -f accelerate
pkill -f "starVLA/training"
pkill -f mihomo
sleep 1

# 环境初始化
cd /share/project/wangyihao/starVLA
source /share/project/lyx/miniconda3/bin/activate starVLA 
ulimit -n 1048576

# =============================================================================
# NCCL配置 - 用于多节点分布式训练
# =============================================================================
export GLOO_SOCKET_IFNAME=eth0
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_HCA=mlx5_100,mlx5_101,mlx5_102,mlx5_103,mlx5_104,mlx5_105,mlx5_106,mlx5_107
export NCCL_IB_GID_INDEX=7
export NCCL_IB_DISABLE=0
# export NCCL_DEBUG=INFO
export LIBAV_LOG_LEVEL=0
export AV_LOG_LEVEL=quiet

# 环境变量已在上面检查部分设置，这里确保导出
export MASTER_ADDR
export MASTER_PORT
export NODE_RANK
export NUM_MACHINES
export GPUS_PER_NODE
export TOTAL_GPUS


###########################################################################################
# === Please modify the following paths according to your environment ===
Framework_name=QwenGR00TDynamic35
freeze_module_list='action_model,qwen_vl_interface.model.model.visual'
base_vlm=/share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B
config_yaml=./examples/LIBERO/train_files/starvla_cotrain_libero.yaml
libero_data_root=/share/project/galbot-Hotel-Model/ego-data/lerobot_data
data_mix=ego1
run_root_dir=./results/Checkpoints
run_id=0412_qwen35_pretrain_stage1_torchcodec_V3 
# === End of environment variable configuration ===
###########################################################################################

export WANDB_MODE=offline

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}

# 创建日志目录用于保存每个 worker 的日志
log_dir=$(cd ${output_dir} && pwd)/logs
mkdir -p ${log_dir}

# 复制当前脚本到输出目录，便于复现
cp $0 ${output_dir}/

# 导出日志目录环境变量（供 launch_with_tee.sh/py 使用）
export WORKER_LOG_DIR=${log_dir}

# =============================================================================
# 打印配置信息
# =============================================================================
echo "============================================================================="
echo "🚀 StarVLA ${Framework_name} Training - Stage 1 (Multi-Node Distributed)"
echo "============================================================================="
echo "📊 数据集混合: ${data_mix}"
echo "🤖 框架: ${Framework_name}"
echo "📁 数据路径: ${oxe_data_root}"
echo "💾 输出路径: ${output_dir}"
echo "🔧 分布式配置:"
echo "   - 节点数: ${NUM_MACHINES}"
echo "   - 每节点GPU数: ${GPUS_PER_NODE}"
echo "   - 总GPU数: ${TOTAL_GPUS}"
echo "   - 当前节点Rank: ${NODE_RANK}"
echo "   - Master地址: ${MASTER_ADDR}"
echo "   - Master端口: ${MASTER_PORT}"
echo "📝 日志保存:"
echo "   - 节点日志: ${log_dir}/node_${NODE_RANK}.log"
echo "   - Worker日志: ${log_dir}/worker_*.log (每个GPU一个文件)"
echo "============================================================================="

# 节点级别的日志文件（包含该节点所有输出）
node_log_file=${log_dir}/node_${NODE_RANK}.log

# 清空节点日志文件（覆盖模式）
> ${node_log_file}

# 启动分布式训练，使用 Python 包装脚本保存每个 worker 的日志
# 同时将整个节点的输出保存到 node_{NODE_RANK}.log（覆盖模式）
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
  --framework.action_model.tokenizer_checkpoint_dir ${tokenizer_checkpoint_dir} \
  --datasets.vla_data.data_root_dir ${libero_data_root}\
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 1 \
  --datasets.vlm_data.per_device_batch_size 1 \
  --datasets.vlm_data.dataset_py vlm_datasets_qwen35 \
  --datasets.vlm_data.dataset_use all \
  --datasets.vlm_data.eval_dataset all \
  --trainer.vla_data.video_backend torchvision_av \
  --trainer.freeze_modules "${freeze_module_list}" \
  --trainer.max_train_steps 127790 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 100 \
  --trainer.eval_interval 1000000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project starVLA_Cotrain \
  --wandb_entity jinhuiye \
  2>&1 | tee ${node_log_file}

# =============================================================================
# 训练完成后的处理
# =============================================================================
if [ $? -eq 0 ]; then
    echo "============================================================================="
    echo "✅ 训练完成！"
    echo "📁 模型保存在: ${output_dir}"
    echo "📊 可以查看训练日志和检查点"
    echo "============================================================================="
else
    echo "============================================================================="
    echo "❌ 训练失败！"
    echo "📁 请检查日志: ${output_dir}"
    echo "============================================================================="
    exit 1
fi
