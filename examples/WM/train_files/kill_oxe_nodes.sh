#!/bin/bash

# =============================================================================
# 多节点分布式训练 - 一键清理脚本（修复版）
# =============================================================================

base_prefix="job-181c5728-9c2f-4770-b188-0043e73fcab3"

hosts=()
hosts+=("${base_prefix}-master-0")
for ((i=0; i<15; i++)); do
    hosts+=("${base_prefix}-worker-$i")
done

echo "🚀 准备清理 ${#hosts[@]} 个节点上的 StarVLA 训练进程..."

# 修复1: 全部改用 -9 强制杀，避免 SIGTERM 被忽略
# 修复2: 先杀父进程，sleep 后再扫残留子进程
# 修复3: 额外清理 video_reader / ffmpeg 等 worker 子进程
KILL_CMDS='
    echo "[$(hostname)] 第一轮：杀父进程...";
    pkill -9 -f torchrun;
    pkill -9 -f accelerate;
    pkill -9 -f "starVLA/training";
    pkill -9 -f "train_starvla_cotrain.py";
    pkill -9 -f "launch_with_tee.py";
    pkill -9 -f mihomo;
    sleep 2;
    echo "[$(hostname)] 第二轮：清理残留子进程...";
    pkill -9 -f video_reader;
    pkill -9 -f ffmpeg;
    pkill -9 -f "torch.distributed";
    sleep 1;
    echo "[$(hostname)] 验证残留进程:";
    pgrep -fa python3 | grep -v -E "(sshd|conda|jupyter)" || echo "  ✅ 无残留";
'

pids=()

for host in "${hosts[@]}"; do
    if [[ "$host" == "$(hostname)" ]]; then
        echo "🧹 [本机] 清理 ${host}..."
        (eval "$KILL_CMDS") &
        pids+=($!)
    else
        echo "📡 [远程] 连接并清理 ${host}..."
        ssh -o ConnectTimeout=5 -o BatchMode=yes "${host}" bash -c "'$KILL_CMDS'" &
        pids+=($!)
    fi
done

echo "⏳ 等待所有节点清理完成..."
wait "${pids[@]}"

echo ""
echo "✅ 所有节点进程清理完毕！"
echo ""

# 修复4: 最终二次验证，确认真的杀干净了
echo "🔍 最终验证（若有输出说明仍有残留）："
for host in "${hosts[@]}"; do
    result=$(ssh -o ConnectTimeout=3 -o BatchMode=yes "${host}" \
        "pgrep -fa python3 | grep -v -E '(sshd|conda|jupyter)'" 2>/dev/null)
    if [[ -n "$result" ]]; then
        echo "  ⚠️  ${host} 仍有残留："
        echo "$result" | sed 's/^/      /'
    else
        echo "  ✅ ${host} 干净"
    fi
done