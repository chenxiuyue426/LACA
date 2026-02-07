#!/bin/bash

# RL训练脚本：使用收集的路由数据从头训练RL策略
# 使用单机单GPU（不需要跨机训练）

# 激活 conda 环境（如果使用 conda）
MEGABLOCKS_ENV_DIR="/root/miniconda3/envs/mega"
if [ -d "$MEGABLOCKS_ENV_DIR" ]; then
    export PATH="${MEGABLOCKS_ENV_DIR}/bin:${PATH}"
    if [ -f "${MEGABLOCKS_ENV_DIR}/bin/python3" ]; then
        PYTHON_VERSION=$(${MEGABLOCKS_ENV_DIR}/bin/python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null)
        if [ -n "$PYTHON_VERSION" ]; then
            export PYTHONPATH="${MEGABLOCKS_ENV_DIR}/lib/python${PYTHON_VERSION}/site-packages:${PYTHONPATH:-}"
        fi
    fi
    if [ -f "/root/miniconda3/etc/profile.d/conda.sh" ]; then
        source /root/miniconda3/etc/profile.d/conda.sh >/dev/null 2>&1
        conda activate mega >/dev/null 2>&1 || true
    fi
fi

# 确保 FastMoE-RLopt 在 PYTHONPATH 中
FASTMOE_RLOPT_ROOT=/root/workspace/fastmoe-RLopt
if [ -d "$FASTMOE_RLOPT_ROOT" ]; then
    export PYTHONPATH="${FASTMOE_RLOPT_ROOT}:${PYTHONPATH:-}"
fi

# ==========================================
# 配置参数
# ==========================================

# GPU配置（使用node 0的4号GPU，或者node 1的4号GPU）
# 可以通过环境变量覆盖：export CUDA_VISIBLE_DEVICES=4
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"4"}

# 数据路径（合并后的路由数据）
ROUTING_DATA_DIR=/root/workspace/fastmoe/gates_data/bert_fastmoe_rlopt
ROUTING_DATA_PATH=${ROUTING_DATA_PATH:-"${ROUTING_DATA_DIR}/routing_data.merged.npy"}

# 训练配置
RESULT_PATH=${RESULT_PATH:-"RL_pretrain_from_collected_data"}
CKPT_PATH=${CKPT_PATH:-""}  # 空字符串表示从头训练（不使用checkpoint）

# 模型配置（必须与收集数据时的配置匹配）
N_E=${N_E:-4}  # 每个GPU的expert数量
N_G=${N_G:-8}  # GPU数量（2机×4卡）

# 训练超参数
BATCH_SIZE=${BATCH_SIZE:-32}  # 数据量少时使用较小的batch size
LR=${LR:-1e-3}
TRAIN_STEP=${TRAIN_STEP:-700}  # 每个轨迹的步数（必须与收集数据时一致）
DECAY_STEP_SIZE=${DECAY_STEP_SIZE:-25}
MAX_EPOCHS=${MAX_EPOCHS:-50}  # 数据量少时可以增加epoch数

# 设备配置（使用GPU，默认cuda:0）
DEVICE=${DEVICE:-"cuda:0"}

# 输出路径
current_time=$(date "+%Y.%m.%d-%H.%M.%S")
LOG_DIR="${FASTMOE_RLOPT_ROOT}/logs"
RESULT_DIR="${FASTMOE_RLOPT_ROOT}/saved_network/${RESULT_PATH}"
mkdir -p "${LOG_DIR}"
mkdir -p "${RESULT_DIR}"

LOG_FILE="${LOG_DIR}/rl_training_${current_time}.log"

# ==========================================
# 检查数据文件
# ==========================================

echo "=========================================="
echo "RL训练：使用收集的路由数据从头训练"
echo "=========================================="
echo "数据路径: ${ROUTING_DATA_PATH}"
echo "设备: ${DEVICE}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "模型配置: n_e=${N_E}, n_g=${N_G}"
echo "训练配置: batch_size=${BATCH_SIZE}, lr=${LR}, epochs=${MAX_EPOCHS}"
echo "输出路径: ${RESULT_DIR}"
echo ""

if [ ! -f "${ROUTING_DATA_PATH}" ]; then
    echo "错误: 数据文件不存在: ${ROUTING_DATA_PATH}"
    echo "请先运行合并脚本:"
    echo "  python3 scripts/merge_routing_data.py \\"
    echo "    --input_dir ${ROUTING_DATA_DIR} \\"
    echo "    --output_path ${ROUTING_DATA_PATH}"
    exit 1
fi

# 检查数据文件大小
DATA_SIZE=$(stat -c%s "${ROUTING_DATA_PATH}" 2>/dev/null || stat -f%z "${ROUTING_DATA_PATH}" 2>/dev/null)
if [ -z "${DATA_SIZE}" ] || [ "${DATA_SIZE}" -eq 0 ]; then
    echo "错误: 数据文件为空: ${ROUTING_DATA_PATH}"
    exit 1
fi

DATA_SIZE_MB=$(echo "scale=2; ${DATA_SIZE} / 1024 / 1024" | bc)
echo "数据文件大小: ${DATA_SIZE_MB} MB"

# ==========================================
# 修改Params.py以使用收集的数据
# ==========================================

# 创建临时的Params修改脚本
TMP_PARAMS_MODIFIER=$(mktemp)
cat > "${TMP_PARAMS_MODIFIER}" << EOF
import sys
import os

# 添加fastmoe-RLopt到路径
sys.path.insert(0, '${FASTMOE_RLOPT_ROOT}')

# 读取Params.py并修改配置
params_file = os.path.join('${FASTMOE_RLOPT_ROOT}', 'fmoe', 'Params.py')
with open(params_file, 'r') as f:
    content = f.read()

# 修改配置
import re

# 修改device
content = re.sub(r"device=\"cpu\"", f"device=\"{DEVICE}\"", content)
content = re.sub(r"device='cpu'", f"device='{DEVICE}'", content)

# 修改data_path
content = re.sub(
    r"data_path='[^']*'",
    f"data_path='{ROUTING_DATA_PATH}'",
    content
)

# 修改n_e和n_g
content = re.sub(r"n_e=\d+", f"n_e={N_E}", content)
content = re.sub(r"n_g=\d+", f"n_g={N_G}", content)

# 修改batch_size
content = re.sub(r"batch_size=\d+", f"batch_size={BATCH_SIZE}", content)

# 修改train_step
content = re.sub(r"train_step=\d+", f"train_step={TRAIN_STEP}", content)

# 修改lr
content = re.sub(r"lr=[0-9.e-]+", f"lr={LR}", content)

# 修改decay_step_size
content = re.sub(r"decay_step_size=\d+", f"decay_step_size={DECAY_STEP_SIZE}", content)

# 修改ckpt_path（如果为空则设为None）
if [ -z "${CKPT_PATH}" ]; then
    content = re.sub(r"ckpt_path='[^']*'", "ckpt_path=None", content)
    content = re.sub(r"ckpt_path=\"[^\"]*\"", "ckpt_path=None", content)
else
    content = re.sub(r"ckpt_path='[^']*'", f"ckpt_path='{CKPT_PATH}'", content)
    content = re.sub(r"ckpt_path=\"[^\"]*\"", f"ckpt_path=\"{CKPT_PATH}\"", content)
fi

# 修改result_path
content = re.sub(
    r"result_path=None",
    f"result_path='{RESULT_DIR}'",
    content
)

# 修改use_data
content = re.sub(r"use_data=\w+", "use_data=True", content)

# 写回文件
with open(params_file, 'w') as f:
    f.write(content)

print(f"已更新Params.py配置")
print(f"  device: {DEVICE}")
print(f"  data_path: {ROUTING_DATA_PATH}")
print(f"  n_e: {N_E}, n_g: {N_G}")
print(f"  batch_size: {BATCH_SIZE}")
print(f"  lr: {LR}")
print(f"  train_step: {TRAIN_STEP}")
print(f"  ckpt_path: {CKPT_PATH if CKPT_PATH else 'None (从头训练)'}")
print(f"  result_path: {RESULT_DIR}")
EOF

# 执行修改
python3 "${TMP_PARAMS_MODIFIER}"
rm -f "${TMP_PARAMS_MODIFIER}"

# ==========================================
# 启动训练
# ==========================================

echo ""
echo "=========================================="
echo "开始RL训练"
echo "=========================================="
echo "训练日志: ${LOG_FILE}"
echo ""

# 切换到fastmoe-RLopt目录
cd "${FASTMOE_RLOPT_ROOT}" || exit 1

# 运行训练脚本
cd "${FASTMOE_RLOPT_ROOT}/fmoe" || exit 1
python3 PPOwithValue.py 2>&1 | tee "${LOG_FILE}"

EXIT_CODE=${PIPESTATUS[0]}

if [ ${EXIT_CODE} -eq 0 ]; then
    echo ""
    echo "训练成功完成"
    echo "模型保存在: ${RESULT_DIR}"
    echo "训练日志: ${LOG_FILE}"
else
    echo ""
    echo "训练失败，退出码: ${EXIT_CODE}"
    echo "请查看日志文件: ${LOG_FILE}"
fi

exit ${EXIT_CODE}

