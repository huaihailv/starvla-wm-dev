#!/bin/bash
unset MASTER_ADDR MASTER_PORT PET_MASTER_ADDR PET_MASTER_PORT
cd /share/project/wangyihao/starVLA
source /share/project/lyx/miniconda3/bin/activate starVLA 

# export NCCL_SOCKET_IFNAME=bond0
# export NCCL_IB_HCA=mlx5_2,mlx5_3
export WANDB_MODE=offline

# used for check save when communication
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1000  # timeout set to 1 hour (unit: seconds)

###########################################################################################
# === Please modify the following paths according to your environment ===
Framework_name=QwenGR00TDynamic
freeze_module_list='qwen_vl_interface'
base_vlm=/share/project/wangyihao/starVLA/playground/Model/Qwen2.5-VL-3B-Instruct
config_yaml=./examples/Robotwin/train_files/starvla_cotrain_robotwin.yaml
robotwin_data_root=playground/Datasets/RoboTwin-Clean
run_root_dir=./results/Checkpoints
data_mix=adjust_bottle
run_id=0311_robotwin_adjust_bottle_qwen25_3B_GR00T_Dynamic_future1_nfpm12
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
  --main_process_port 29507 \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 4 \
  starVLA/training/train_starvla.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --framework.next_frame_predict_model.vlm_feature_layer 12 \
  --framework.next_frame_predict_model.action_condition_mode gate \
  --datasets.vla_data.future_offset 1 \
  --datasets.vla_data.data_root_dir ${robotwin_data_root}\
  --datasets.vla_data.per_device_batch_size 4 \
  --datasets.vla_data.data_mix ${data_mix} \
  --trainer.freeze_modules ${freeze_module_list} \
  --trainer.max_train_steps 100000 \
  --trainer.save_interval 100000 \
  --trainer.logging_frequency 100 \
  --trainer.eval_interval 1000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project starVLA_Robotwin \
  --wandb_entity jinhuiye \
  >> "${log_file}" 2>&1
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
