#!/bin/bash
# 用法: ./eval_in_one.sh [ckpt1] [ckpt2] [ckpt3] ...
# 支持多个 checkpoint，每个 ckpt 按顺序分配:
# gpu_id = GPU_IDS[index % len(GPU_IDS)], port = BASE_PORT + index
# 若不传参则使用下方 CKPTS 数组中的默认值

export PYTHONPATH=$(pwd):${PYTHONPATH} # let LIBERO find the websocket tools from main repo
export star_vla_python=/share/project/lyx/miniconda3/envs/test/bin/python

export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME} # let eval_libero find the LIBERO tools
export PYTHONPATH=$(pwd):${PYTHONPATH} # let LIBERO find the websocket tools from main repo

# 默认 checkpoint（无参数时使用）
CKPTS=(
    /share/project/wangyihao/starVLA/results/Checkpoints/0326_robotwin_15tasks_cambrian25_3B_GR00T/checkpoints/steps_80000_pytorch_model.pt
    /share/project/wangyihao/starVLA/results/Checkpoints/0326_robotwin_15tasks_cambrian25_3B_GR00T/checkpoints/steps_90000_pytorch_model.pt
    /share/project/wangyihao/starVLA/results/Checkpoints/0326_robotwin_15tasks_qwen25_3B_GR00T/checkpoints/steps_80000_pytorch_model.pt
    /share/project/wangyihao/starVLA/results/Checkpoints/0326_robotwin_15tasks_qwen25_3B_GR00T/checkpoints/steps_90000_pytorch_model.pt
)

# 若传入参数则覆盖
if [ $# -gt 0 ]; then
    CKPTS=("$@")
fi

ROBOTWIN_PATH=/share/project/lyx/RoboTwin
policy_name="model2robotwin_interface"
task_name=place_shoe
task_config=demo_clean
seed=0
BASE_PORT=7930
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
# 指定使用的 GPU 范围/列表（留空则默认使用 0~NUM_GPUS-1）
# 示例:
#   GPU_SPEC="0-3"   -> 使用 0,1,2,3
#   GPU_SPEC="0,2,4" -> 使用 0,2,4
GPU_SPEC="0-3"
declare -a GPU_IDS

# 解析 GPU_SPEC
if [ -n "$GPU_SPEC" ]; then
    IFS=',' read -r -a parts <<< "$GPU_SPEC"
    for p in "${parts[@]}"; do
        if [[ "$p" =~ ^[0-9]+$ ]]; then
            GPU_IDS+=("$p")
        elif [[ "$p" =~ ^([0-9]+)-([0-9]+)$ ]]; then
            start="${BASH_REMATCH[1]}"
            end="${BASH_REMATCH[2]}"
            if [ "$start" -gt "$end" ]; then
                echo "Error: invalid GPU_SPEC range '$p' (start > end)"
                exit 1
            fi
            for ((g=start; g<=end; g++)); do
                GPU_IDS+=("$g")
            done
        else
            echo "Error: invalid GPU_SPEC item '$p', expected N or A-B"
            exit 1
        fi
    done
else
    if [ "$NUM_GPUS" -le 0 ]; then
        echo "Error: no GPU detected by nvidia-smi."
        exit 1
    fi
    for ((g=0; g<NUM_GPUS; g++)); do
        GPU_IDS+=("$g")
    done
fi

if [ ${#GPU_IDS[@]} -eq 0 ]; then
    echo "Error: GPU_IDS is empty."
    exit 1
fi
echo "Using GPU IDs: ${GPU_IDS[*]}"
host="127.0.0.1"
unnorm_key="franka"

# Ctrl+C 时杀掉所有 policy server 和 eval 进程
declare -a PIDS EVAL_PIDS
cleanup() {
    echo -e "\n[Ctrl+C] Killing all processes..."
    for pid in "${PIDS[@]}"; do kill $pid 2>/dev/null; done
    for pid in "${EVAL_PIDS[@]}"; do kill $pid 2>/dev/null; done
    exit 130
}
trap cleanup SIGINT SIGTERM

################# star Policy Server + Eval ######################
cd /share/project/wangyihao/starVLA
source /share/project/lyx/miniconda3/bin/activate
conda activate test

EVAL_FILES_PATH=/share/project/wangyihao/starVLA/examples/Robotwin/eval_files
STARVLA_PATH=$EVAL_FILES_PATH/../../..
DEPLOY_POLICY_PATH=$EVAL_FILES_PATH/deploy_policy.yml
export PYTHONPATH=$ROBOTWIN_PATH:$PYTHONPATH
export PYTHONPATH=$STARVLA_PATH:$PYTHONPATH
export PYTHONPATH=$EVAL_FILES_PATH:$PYTHONPATH

# 启动所有 policy server
for i in "${!CKPTS[@]}"; do
    ckpt="${CKPTS[$i]}"
    gpu_id="${GPU_IDS[$((i % ${#GPU_IDS[@]}))]}"
    port=$((BASE_PORT + i))
    echo "[CKPT $i] ckpt=$ckpt gpu_id=$gpu_id port=$port"
    CUDA_VISIBLE_DEVICES=$gpu_id ${star_vla_python} deployment/model_server/server_policy.py \
        --ckpt_path "${ckpt}" \
        --port ${port} \
        --use_bf16 &
    PIDS+=($!)
done

# 等待所有 server 就绪
sleep 120

source /share/project/lyx/miniconda3/bin/activate
conda activate RoboTwin

cd $ROBOTWIN_PATH
echo "PYTHONPATH: $PYTHONPATH"

# 并行启动所有 eval
for i in "${!CKPTS[@]}"; do
    ckpt="${CKPTS[$i]}"
    gpu_id="${GPU_IDS[$((i % ${#GPU_IDS[@]}))]}"
    port=$((BASE_PORT + i))
    # 从路径中提取 Checkpoints 后的部分并拼成 ckpt_setting（将 / 替换为 _）
    # 例: .../Checkpoints/0309_robotwin_xxx/checkpoints/steps_60000.pt -> 0309_robotwin_xxx_checkpoints_steps_60000_pytorch_model.pt
    ckpt_setting=$(echo "$ckpt" | sed 's|.*/Checkpoints/||' | tr '/' '_')
    echo "[CKPT $i] ckpt=$ckpt ckpt_setting=$ckpt_setting port=$port"
    log_dir="/share/project/wangyihao/starVLA/results/robotwin/${task_name}/"
    mkdir -p ${log_dir}
    log_file="${log_dir}/${task_config}_${ckpt_setting}.log"

    PYTHONWARNINGS=ignore::UserWarning \
    CUDA_VISIBLE_DEVICES=$gpu_id python script/eval_policy.py --config $DEPLOY_POLICY_PATH \
        --overrides \
        --task_name ${task_name} \
        --task_config ${task_config} \
        --ckpt_setting ${ckpt_setting} \
        --seed ${seed} \
        --policy_name ${policy_name} \
        --port ${port} \
        --policy_ckpt_path "${ckpt}" 2>&1 \
        | sed -r 's/\x1B\[[0-9;]*[mK]//g' > "${log_file}" &
    EVAL_PIDS+=($!)
done

echo "Waiting for all evals to finish..."
wait "${EVAL_PIDS[@]}"
echo "All evals done."

# 可选：结束后杀掉 policy server
for pid in "${PIDS[@]}"; do kill $pid 2>/dev/null; done
