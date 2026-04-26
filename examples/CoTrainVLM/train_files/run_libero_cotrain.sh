#!/bin/bash
unset MASTER_ADDR MASTER_PORT PET_MASTER_ADDR PET_MASTER_PORT
cd /share/project/wangyihao/starVLA
source /share/project/lyx/miniconda3/bin/activate starVLA 

export WANDB_MODE=offline
export NCCL_IB_DISABLE=0
export GLOO_SOCKET_IFNAME=eth0
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_HCA=mlx5_100,mlx5_101,mlx5_102,mlx5_103,mlx5_104,mlx5_105,mlx5_106,mlx5_107
export NCCL_IB_GID_INDEX=7
export NCCL_DEBUG=INFO

###########################################################################################
# === Please modify the following paths according to your environment ===
Framework_name=QwenGR00TDynamic
freeze_module_list=''
base_vlm=/share/project/wangyihao/starVLA/playground/Model/Qwen2.5-VL-3B-Instruct
config_yaml=./examples/LIBERO/train_files/starvla_cotrain_libero.yaml
libero_data_root=/share/project/Galbot-Hotel-Model/ego-data/lerobot_data
data_mix=ego
run_root_dir=./results/Checkpoints
run_id=1207_libero4in1_qwen3fast_cotrain
# === End of environment variable configuration ===
###########################################################################################


# export WANDB_MODE=disabled

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
# mv this script to the output dir
cp $0 ${output_dir}/

log_dir=${output_dir}/logs
mkdir -p ${log_dir}
timestamp=$(date "+%Y%m%d_%H%M%S")
log_file="${log_dir}/train_${timestamp}.log"
echo "Logging to: ${log_file}"

accelerate launch \
  --main_process_port 29870 \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 8 \
  starVLA/training/train_starvla_cotrain.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --framework.use_action_policy_loss False \
  --datasets.vla_data.data_root_dir ${libero_data_root}\
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 1 \
  --datasets.vlm_data.per_device_batch_size 1 \
  --datasets.vlm_data.dataset_use all \
  --datasets.vlm_data.eval_dataset all \
  --trainer.vla_data.video_backend torchvision_av \
  --trainer.freeze_modules ${freeze_module_list} \
  --trainer.max_train_steps 100000 \
  --trainer.save_interval 100000 \
  --trainer.logging_frequency 10 \
  --trainer.eval_interval 1000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project starVLA_Cotrain \
  --wandb_entity jinhuiye >> "${log_file}" 2>&1
  # --is_debug True



##### Multi-Server Multi-GPU training script #####
  # accelerate launch \
  #   --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  #   --main_process_ip $MASTER_ADDR \
  #   --main_process_port $MASTER_PORT \
  #   --machine_rank $SLURM_PROCID \
  #   --num_machines $SLURM_NNODES \
  #   --num_processes=${TOTAL_GPUS} \
  #   starVLA/training/train_starvla.py \
  #   --config_yaml ${config_yaml} \
  #   --framework.name ${Framework_name} \
  #   --framework.qwenvl.base_vlm ${base_vlm} \
  #   --run_root_dir ${run_root_dir} \
  #   --run_id ${run_id} \
  #   --wandb_project your_project \
  #   --wandb_entity your_name
##### Multi-Server Multi-GPU training script #####


