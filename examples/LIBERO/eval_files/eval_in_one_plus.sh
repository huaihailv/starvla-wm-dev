#!/bin/bash
# 用法: ./eval_in_one_plus.sh [ckpt1] [ckpt2] [ckpt3] ...
# 支持多个 checkpoint，每个 ckpt 按顺序分配: gpu_id = index % NUM_GPUS, port = BASE_PORT + index
# 若不传参则使用下方 CKPTS 数组中的默认值
export https_proxy=http://10.8.36.23:2080
export http_proxy=http://10.8.36.23:2080
apt update
apt install -y libexpat1 libfontconfig1-dev libpython3-stdlib
apt-get -y install libmagickwand-dev

export PYTHONPATH=$(pwd):${PYTHONPATH} # let LIBERO find the websocket tools from main repo
export star_vla_python=/share/project/lyx/miniconda3/envs/starVLA/bin/python
export LIBERO_HOME=/share/project/lyx/LIBERO-plus
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export LIBERO_Python=/share/project/lyx/miniconda3/envs/libero_plus/bin/python

export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME} # let eval_libero find the LIBERO tools
export PYTHONPATH=$(pwd):${PYTHONPATH} # let LIBERO find the websocket tools from main repo

# 默认 checkpoint（无参数时使用）
CKPTS=(
/share/project/mycao/starVLA/results/Checkpoints/0416_qwen35_pretrain_stage1_torchcodec_V6_40k_libero/final_model/pytorch_model.pt
/share/project/mycao/starVLA/results/Checkpoints/qwen35_pretrain_stage1_baseline_libero_textnofirst/final_model/pytorch_model.pt
)

# 若传入参数则覆盖
if [ $# -gt 0 ]; then
    CKPTS=("$@")
fi

GPU_IDS=(4 5 6 7)
NUM_GPUS=${#GPU_IDS[@]}
BASE_PORT=5820
host="127.0.0.1"
unnorm_key="franka"

# 每个 checkpoint 启动多少个 server（分布在不同 GPU 上）
SERVERS_PER_CKPT=1
# eval 侧并行线程数（建议 SERVERS_PER_CKPT * 2~4）
NUM_WORKERS=2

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
cd /share/project/mycao/starVLA
source /share/project/lyx/miniconda3/bin/activate
conda activate test

LOG_DIR="logs/$(date +"%Y%m%d_%H%M%S")"
mkdir -p ${LOG_DIR}

task_suite_name=libero_10
num_trials_per_task=1

# 为每个 ckpt 启动 SERVERS_PER_CKPT 个 server（分布在不同 GPU 上）
# 端口分配: ckpt_i 占用 [BASE_PORT + i*SERVERS_PER_CKPT, BASE_PORT + i*SERVERS_PER_CKPT + SERVERS_PER_CKPT)
for i in "${!CKPTS[@]}"; do
    ckpt="${CKPTS[$i]}"
    ckpt_base_port=$((BASE_PORT + i * SERVERS_PER_CKPT))

    folder_name=$(echo "$ckpt" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')
    video_out_path="results/${task_suite_name}_plus/${folder_name}"
    mkdir -p "${video_out_path}"

    for s in $(seq 0 $((SERVERS_PER_CKPT - 1))); do
        gpu_id=${GPU_IDS[$(( (i * SERVERS_PER_CKPT + s) % NUM_GPUS ))]}
        port=$((ckpt_base_port + s))
        if [ "${SERVERS_PER_CKPT}" -eq 1 ]; then
            server_log="${video_out_path}/server.log"
        else
            server_log="${video_out_path}/server_${s}_gpu${gpu_id}_port${port}.log"
        fi

        echo "[CKPT $i, Server $s] ckpt=$ckpt gpu=$gpu_id port=$port -> $server_log"
        CUDA_VISIBLE_DEVICES=$gpu_id ${star_vla_python} -u deployment/model_server/server_policy.py \
            --ckpt_path "${ckpt}" \
            --port ${port} \
            --use_bf16 \
            > "${server_log}" 2>&1 &
        PIDS+=($!)
    done
done


echo "Waiting for servers to start (${#PIDS[@]} servers total)..."
sleep 10

source /share/project/lyx/miniconda3/bin/activate
conda activate libero_plus

# 启动所有 eval（每个 ckpt 一个 eval 进程，内部多线程连多个 server）
for i in "${!CKPTS[@]}"; do
    ckpt="${CKPTS[$i]}"
    ckpt_base_port=$((BASE_PORT + i * SERVERS_PER_CKPT))
    folder_name=$(echo "$ckpt" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')
    video_out_path="results/${task_suite_name}_plus/${folder_name}"
    mkdir -p "${video_out_path}"
    log_file="${video_out_path}/eval.log"

    echo "[CKPT $i] Starting eval: servers=${SERVERS_PER_CKPT} workers=${NUM_WORKERS} base_port=${ckpt_base_port} -> $log_file"
    ${LIBERO_Python} ./examples/LIBERO/eval_files/eval_libero.py \
        --args.pretrained-path "${ckpt}" \
        --args.host "$host" \
        --args.port $ckpt_base_port \
        --args.num-servers $SERVERS_PER_CKPT \
        --args.num-workers $NUM_WORKERS \
        --args.task-suite-name "$task_suite_name" \
        --args.num-trials-per-task "$num_trials_per_task" \
        --args.video-out-path "$video_out_path" \
        >> "${log_file}" 2>&1 &
    EVAL_PIDS+=($!)
done

echo "Waiting for all evals to finish..."
wait "${EVAL_PIDS[@]}"
echo "All evals done."

# 结束后杀掉 policy server
for pid in "${PIDS[@]}"; do kill $pid 2>/dev/null; done
