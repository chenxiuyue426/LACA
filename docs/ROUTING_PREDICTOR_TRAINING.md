# 路由预测器预训练指南

## 概述

路由预测器是一个独立的LSTM模型，用于学习从历史路由数据预测未来路由分布。预训练完成后，可以将LSTM权重迁移到`EXPERT_ACTOR`中，提升RL训练效果。

## 快速开始

### 1. 准备数据

确保你已经收集了路由数据，数据文件格式为：
```
gates_data/bert_fastmoe_rlopt/
├── routing_data.traj_000000.npz
├── routing_data.traj_000001.npz
├── ...
└── routing_data.metadata.json (可选)
```

每个`.npz`文件应包含：
- `trajectory`: shape `[train_step, n_e, n_g]` - 路由数据
- `num_experts`: int - 专家数量
- `num_gpus`: int - GPU数量
- `trajectory_id`: int - 轨迹ID

### 2. 训练预测器

#### 方法A：使用Shell脚本（推荐）

```bash
cd /root/workspace/fastmoe-RLopt

# 使用默认配置
./scripts/train_routing_predictor.sh

# 或自定义配置
DATA_DIR=/path/to/routing_data \
OUTPUT_DIR=./saved_models/my_predictor \
DEVICE=cuda:0 \
BATCH_SIZE=64 \
EPOCHS=50 \
HIDDEN_SIZE=64 \
NUM_LAYERS=3 \
SEQ_LEN=10 \
PRED_LEN=5 \
./scripts/train_routing_predictor.sh
```

#### 方法B：直接使用Python脚本

```bash
cd /root/workspace/fastmoe-RLopt

python3 scripts/train_routing_predictor.py \
    --data_dir /root/workspace/fastmoe/gates_data/bert_fastmoe_rlopt \
    --output_dir ./saved_models/routing_predictor \
    --device cuda:0 \
    --batch_size 64 \
    --epochs 50 \
    --hidden_size 64 \
    --num_layers 3 \
    --seq_len 10 \
    --pred_len 5 \
    --feature_mode flatten \
    --lr 0.001 \
    --scheduler step
```

### 3. 训练参数说明

#### 数据参数
- `--data_dir`: 路由数据目录路径
- `--seq_len`: 输入历史序列长度（默认：10）
- `--pred_len`: 预测未来步数（默认：5）
- `--feature_mode`: 特征模式
  - `flatten`: 将`[n_e, n_g]`展平为`[n_e * n_g]`（推荐）
  - `expert`: 按专家聚合，每个专家一个特征
- `--max_trajectories`: 最多加载的轨迹数（None表示全部）

#### 模型参数（已根据经验优化）
- `--hidden_size`: LSTM隐藏层维度（默认：64，比EXPERT_ACTOR的48稍大）
- `--num_layers`: LSTM层数（默认：3，比EXPERT_ACTOR的5层少，提高训练效率）
- `--dropout`: Dropout率（默认：0.1）
- `--use_bidirectional`: 是否使用双向LSTM（默认：False）

#### 训练参数
- `--epochs`: 训练轮数（默认：50）
- `--batch_size`: Batch大小（默认：64）
- `--lr`: 学习率（默认：0.001）
- `--weight_decay`: 权重衰减（默认：1e-5）
- `--clip_grad_norm`: 梯度裁剪阈值（默认：1.0）
- `--scheduler`: 学习率调度器（`step`/`cosine`/`none`，默认：`step`）
- `--scheduler_step_size`: StepLR的step_size（默认：10）
- `--scheduler_gamma`: StepLR的gamma（默认：0.9）

#### 其他参数
- `--output_dir`: 模型保存目录（默认：`./saved_models`）
- `--device`: 训练设备（默认：`cuda:0`）
- `--num_workers`: 数据加载线程数（默认：4）
- `--save_interval`: 每N个epoch保存一次checkpoint（默认：10）
- `--resume`: 恢复训练的checkpoint路径（可选）

### 4. 训练输出

训练完成后，会在`output_dir`目录下生成以下文件：

```
saved_models/routing_predictor/
├── best_model.pth          # 最佳模型（验证损失最低）
├── final_model.pth         # 最终模型（最后一个epoch）
├── lstm_weights_for_transfer.pth  # LSTM权重（用于迁移）
└── checkpoint_epoch_*.pth  # 定期保存的checkpoint
```

### 5. 监控训练过程

训练过程中会输出：
- 每个epoch的训练损失和验证损失
- 学习率变化
- 最佳模型保存提示

示例输出：
```
============================================================
Epoch 1/50
============================================================
Training: 100%|████████████| 150/150 [00:30<00:00,  4.95it/s]
Validating: 100%|██████████| 38/38 [00:05<00:00,  7.12it/s]

Epoch 1 结果:
  - 训练损失: 0.023456
  - 验证损失: 0.025123
  - 学习率: 0.00100000
  ✓ 保存最佳模型: ./saved_models/routing_predictor/best_model.pth
```

## 使用预训练权重

### 方法1：在RL训练前加载权重

```python
from fmoe.utils.weight_transfer import load_and_transfer_weights
from fmoe.PPOwithValue import PPO

# 创建PPO
ppo = PPO(...)

# 加载预训练权重
load_and_transfer_weights(
    predictor_checkpoint_path='./saved_models/routing_predictor/best_model.pth',
    expert_actor=ppo.expert_policy,
    device='cuda:0'
)

# 开始RL训练
ppo.update(...)
```

### 方法2：使用示例脚本

```bash
python3 scripts/example_use_pretrained_weights.py
```

## 模型参数调整建议

### 当前配置（推荐）

基于对`EXPERT_ACTOR`的分析，我们做了以下优化：

1. **隐藏层维度**: `64`（比EXPERT_ACTOR的48大33%）
   - 理由：预训练阶段有更多数据，可以支持更大的模型容量

2. **LSTM层数**: `3`（比EXPERT_ACTOR的5层少）
   - 理由：减少层数可以提高训练效率，3层已经足够学习路由模式

3. **序列长度**: `seq_len=10, pred_len=5`
   - 理由：10步历史足够捕获短期模式，预测5步符合RL的决策周期

### 根据数据量调整

- **数据量 < 1000轨迹**: 
  - 减小`hidden_size`到48，`num_layers`到2
  - 增加`dropout`到0.2防止过拟合

- **数据量 > 5000轨迹**:
  - 可以增大`hidden_size`到96，`num_layers`到4
  - 减少`dropout`到0.05

### 根据任务调整

- **长期预测**（需要预测更远的未来）:
  - 增加`pred_len`到10
  - 使用`RoutingPredictorMultiStep`（递归预测）

- **短期预测**（只需要预测1-2步）:
  - 减少`pred_len`到2-3
  - 可以减少`seq_len`到5

## 故障排除

### 问题1：内存不足

**解决方案**:
- 减小`batch_size`（如32或16）
- 减少`max_trajectories`限制加载的轨迹数
- 使用`feature_mode='expert'`减少特征维度

### 问题2：训练损失不下降

**可能原因**:
- 学习率太大或太小
- 数据质量问题（检查数据是否归一化）
- 模型容量不足

**解决方案**:
- 尝试不同的学习率（0.0001, 0.001, 0.01）
- 检查数据加载是否正确
- 增加`hidden_size`或`num_layers`

### 问题3：验证损失远大于训练损失

**可能原因**:
- 过拟合
- 训练集和验证集分布不同

**解决方案**:
- 增加`dropout`到0.2-0.3
- 增加`weight_decay`到1e-4
- 检查数据分割是否合理

### 问题4：权重迁移失败

**可能原因**:
- 维度不匹配（预测器和EXPERT_ACTOR的LSTM参数不同）

**解决方案**:
- 检查`hidden_size`和`num_layers`是否匹配
- 使用`allow_size_mismatch=True`（已在代码中启用）
- 查看迁移统计信息，确认哪些权重被适配

## 性能基准

在典型配置下（64 hidden_size, 3 layers, 10 seq_len, 5 pred_len）：

- **训练速度**: ~5-10 samples/sec（取决于GPU）
- **内存占用**: ~2-4 GB（batch_size=64）
- **训练时间**: ~30-60分钟（50 epochs，取决于数据量）

## 下一步

训练完成后，参考以下文档：
- [权重迁移指南](weight_transfer.md)（待创建）
- [RL训练指南](../README.md)
- [IMPROVEMENTS.md](../IMPROVEMENTS.md) - 了解训练动态感知机制

