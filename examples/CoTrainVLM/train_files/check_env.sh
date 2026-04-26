#!/bin/bash

# ================= 配置信息 =================
# 自动获取当前前缀 (例如 job-42db86a3-xxx)
base_prefix="job-42db86a3-cc86-46f7-b74a-16ae1d61fe16"

# 环境中的 pip 路径
PIP_PATH="/root/miniconda3/envs/flagscale-train/bin/pip"

# ================= 生成 16 个节点列表 =================
hosts=()
hosts+=("${base_prefix}-master-0")
for ((i=0; i<15; i++)); do
    hosts+=("${base_prefix}-worker-$i")
done

echo "🔍 开始验证 ${#hosts[@]} 个节点的 transformers 版本..."
echo "----------------------------------------------------"

# ================= 循环验证 =================
for host in "${hosts[@]}"; do
    # 打印主机名，不换行
    printf "%-60s : " "$host"
    
    # 远程执行命令，设置 5 秒超时防止卡死
    version_info=$(ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 -n "$host" "$PIP_PATH show transformers | grep Version" 2>&1)
    
    if [ $? -eq 0 ]; then
        # 提取版本号并加上颜色标注
        version=$(echo "$version_info" | awk '{print $2}')
        if [ "$version" == "5.3.0" ]; then
            echo -e "\033[32m✅ $version\033[0m"
        else
            echo -e "\033[31m❌ $version (版本不匹配!)\033[0m"
        fi
    else
        echo -e "\033[31m💀 连接失败 (Name Resolution or Timeout)\033[0m"
    fi
done

echo "----------------------------------------------------"
echo "🎉 验证结束！如果全绿，请放心启动训练。"