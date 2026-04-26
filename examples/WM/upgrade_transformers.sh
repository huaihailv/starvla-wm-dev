#!/bin/bash

# =================配置信息=================
# 从你提供的路径获取 base_prefix
base_prefix="job-42db86a3-cc86-46f7-b74a-16ae1d61fe16"
# 你的 conda 环境路径 (根据之前日志推断)
PIP_PATH="/share/project/lyx/miniconda3/envs/starVLA/bin/pip"
# 代理设置
PROXY="http://10.8.36.21:80"
# 清华源
MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

# 生成主机列表
hosts=()
hosts+=("${base_prefix}-master-0")
for ((i=0; i<15; i++)); do
    hosts+=("${base_prefix}-worker-$i")
done

echo "🚀 开始在 ${#hosts[@]} 个节点上批量升级 transformers 到 5.3.0..."

# =================执行循环=================
for host in "${hosts[@]}"; do
    echo "----------------------------------------------------"
    echo "🌐 正在处理节点: $host"
    
    # 使用 ssh 远程执行命令
    # 1. 设置环境变量
    # 2. 直接调用指定环境下的 pip 确保路径正确
    ssh -o StrictHostKeyChecking=no -n "$host" "
        export https_proxy=$PROXY; 
        export http_proxy=$PROXY; 
        $PIP_PATH install transformers==5.5.0 -i $MIRROR
    "
    
    if [ $? -eq 0 ]; then
        echo "✅ $host 更新成功"
    else
        echo "❌ $host 更新失败，请手动检查"
    fi
done

echo "----------------------------------------------------"
echo "🎉 所有节点处理完毕！"