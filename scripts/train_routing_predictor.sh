#!/bin/bash
# 路由预测器预训练启动脚本

# 默认配置
DATA_DIR="${DATA_DIR:-/root/workspace/fastmoe/gates_data/bert_fastmoe_rlopt}"
OUTPUT_DIR="${OUTPUT_DIR:-./saved_models/routing_predictor}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EPOCHS="${EPOCHS:-50}"

# 模型参数（根据经验调整）
HIDDEN_SIZE="${HIDDEN_SIZE:-64}"  # 比EXPERT_ACTOR的48稍大
NUM_LAYERS="${NUM_LAYERS:-3}"     # 比EXPERT_ACTOR的5层少
SEQ_LEN="${SEQ_LEN:-10}"          # 历史序列长度
PRED_LEN="${PRED_LEN:-5}"         # 预测未来步数

echo "=========================================="
echo "路由预测器预训练"
echo "=========================================="
echo "数据目录: $DATA_DIR"
echo "输出目录: $OUTPUT_DIR"
echo "设备: $DEVICE"
echo "Batch大小: $BATCH_SIZE"
echo "训练轮数: $EPOCHS"
echo "模型配置:"
echo "  - 隐藏层维度: $HIDDEN_SIZE"
echo "  - LSTM层数: $NUM_LAYERS"
echo "  - 输入序列长度: $SEQ_LEN"
echo "  - 预测序列长度: $PRED_LEN"
echo "=========================================="

# 运行训练脚本
python3 "$(dirname "$0")/train_routing_predictor.py" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --hidden_size "$HIDDEN_SIZE" \
    --num_layers "$NUM_LAYERS" \
    --seq_len "$SEQ_LEN" \
    --pred_len "$PRED_LEN" \
    --feature_mode flatten \
    --lr 0.001 \
    --scheduler step \
    --scheduler_step_size 10 \
    --scheduler_gamma 0.9 \
    --save_interval 10 \
    "$@"

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="
echo "模型文件保存在: $OUTPUT_DIR"
echo "  - best_model.pth: 最佳模型"
echo "  - final_model.pth: 最终模型"
echo "  - lstm_weights_for_transfer.pth: LSTM权重（用于迁移）"
echo ""
echo "下一步：使用权重迁移工具将LSTM权重加载到EXPERT_ACTOR中"
echo "=========================================="

