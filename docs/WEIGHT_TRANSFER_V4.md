# 使用v4预训练LSTM权重进行RL训练

## 概述

`routing_predictor_v4` 训练完成后，可以使用预训练的LSTM权重来初始化RL训练中的 `EXPERT_ACTOR`，从而加速训练并提高性能。

## 快速使用

### 方法1：直接使用权重迁移函数（推荐）

```python
from fmoe.utils.weight_transfer import load_and_transfer_weights
from fmoe.PPOwithValue import PPO
from fmoe.Params import configs

# 创建PPO
ppo = PPO(
    lr=configs.lr,
    gamma=configs.gamma,
    k_epochs=configs.k_epochs,
    eps_clip=configs.eps_clip,
    n_e=configs.n_e,
    n_g=configs.n_g,
    num_layers=configs.num_layers,
    neighbor_pooling_type=configs.neighbor_pooling_type,
    input_dim=configs.input_dim,
    hidden_dim=configs.hidden_dim,
    num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
    num_mlp_layers_actor=configs.num_mlp_layers_actor,
    hidden_dim_actor=configs.hidden_dim_actor,
    num_mlp_layers_critic=configs.num_mlp_layers_critic,
    hidden_dim_critic=configs.hidden_dim_critic
)

# 加载预训练权重（使用v4模型）
load_and_transfer_weights(
    './saved_models/routing_predictor_v4/best_model.pth',
    ppo.expert_policy,
    device='cuda:0'  # 或使用 configs.device
)

# 重要：同步到old_expert_policy（PPO算法需要）
ppo.old_expert_policy.load_state_dict(ppo.expert_policy.state_dict())

# 移动到设备
device = torch.device(configs.device if torch.cuda.is_available() else 'cpu')
ppo.expert_policy = ppo.expert_policy.to(device)
ppo.old_expert_policy = ppo.old_expert_policy.to(device)
```

### 方法2：使用示例脚本

运行提供的示例脚本：

```bash
# 方式1：使用完整示例脚本
python scripts/example_use_pretrained_weights.py

# 方式2：使用简化版脚本
python scripts/use_pretrained_v4_weights.py
```

### 方法3：在RL训练代码中集成

在 `fmoe/PPOwithValue.py` 的 `main()` 函数中，在创建PPO后添加：

```python
# 在创建PPO后，加载checkpoint之前
if configs.use_pretrained_predictor:  # 可以在Params.py中添加此配置
    from fmoe.utils.weight_transfer import load_and_transfer_weights
    predictor_path = './saved_models/routing_predictor_v4/best_model.pth'
    if os.path.exists(predictor_path):
        print(f"加载预训练LSTM权重从: {predictor_path}")
        load_and_transfer_weights(predictor_path, ppo.expert_policy, device=device)
        ppo.old_expert_policy.load_state_dict(ppo.expert_policy.state_dict())
        print("✓ 预训练权重加载完成")
```

## 权重迁移原理

1. **提取LSTM权重**：从预测器checkpoint中提取 `lstm.*` 开头的权重
2. **维度匹配检查**：检查预测器LSTM和EXPERT_ACTOR的LSTM维度是否匹配
3. **权重适配**：如果维度不匹配，自动进行权重适配（截取或填充）
4. **加载权重**：将适配后的权重加载到EXPERT_ACTOR的RNN模块

## 可用的模型文件

在 `saved_models/routing_predictor_v4/` 目录下：

- `best_model.pth` - 最佳模型（推荐使用）
- `final_model.pth` - 最终训练模型
- `checkpoint_epoch_30.pth` - 第30轮checkpoint
- `checkpoint_epoch_20.pth` - 第20轮checkpoint
- `checkpoint_epoch_10.pth` - 第10轮checkpoint
- `lstm_weights_for_transfer.pth` - 仅LSTM权重（如果存在）

## LSTM微调行为

### 默认行为：LSTM会被微调

**默认情况下，RL训练过程中会对LSTM进行微调**。这是因为：

1. PPO的`expert_optimizer`包含了`expert_policy`的所有参数（包括LSTM）
2. 在`update()`函数中，反向传播会对所有参数计算梯度
3. LSTM作为`EXPERT_ACTOR`的一部分，其参数会被优化器更新

这意味着：
- ✅ **优点**：LSTM可以适应RL任务，进一步优化路由策略
- ⚠️ **注意**：预训练的知识可能会被RL信号覆盖，需要平衡学习率

### 冻结LSTM（可选）

如果您想保持预训练的LSTM权重不变，只微调其他层（MLP、投影层等），可以在加载权重后冻结LSTM：

```python
# 加载预训练权重
load_and_transfer_weights(
    './saved_models/routing_predictor_v4/best_model.pth',
    ppo.expert_policy,
    device='cuda:0'
)

# 冻结LSTM层（只微调其他层）
for param in ppo.expert_policy.rnn.parameters():
    param.requires_grad = False

# 同步到old_expert_policy
ppo.old_expert_policy.load_state_dict(ppo.expert_policy.state_dict())

# 注意：如果冻结了LSTM，需要重新创建optimizer（排除LSTM参数）
# 或者optimizer会自动跳过requires_grad=False的参数
```

### 使用不同学习率（推荐）

更好的策略是使用较小的学习率微调LSTM，保持预训练知识的同时允许适应：

```python
# 加载预训练权重
load_and_transfer_weights(...)

# 为LSTM和其他层设置不同的学习率
lstm_params = list(ppo.expert_policy.rnn.parameters())
other_params = [
    p for p in ppo.expert_policy.parameters() 
    if p not in lstm_params
]

# 重新创建optimizer，使用不同的学习率
ppo.expert_optimizer = torch.optim.Adam([
    {'params': lstm_params, 'lr': configs.lr * 0.1},  # LSTM使用较小学习率
    {'params': other_params, 'lr': configs.lr},        # 其他层使用正常学习率
    {'params': ppo.expert_critic.parameters(), 'lr': configs.lr}
], lr=configs.lr)
```

## 注意事项

1. **设备一致性**：确保权重加载时使用的设备与训练时一致
2. **同步old_policy**：PPO算法需要 `old_expert_policy`，加载权重后必须同步
3. **维度匹配**：如果LSTM维度不匹配，函数会自动适配，但可能影响性能
4. **学习率设置**：如果允许LSTM微调，建议使用较小的学习率（如正常学习率的0.1-0.5倍）

## 验证权重加载

加载权重后，可以打印迁移统计信息：

```python
transfer_stats = load_and_transfer_weights(...)
print(f"匹配: {transfer_stats['matched']}")
print(f"适配: {transfer_stats['adapted']}")
print(f"跳过: {transfer_stats['skipped']}")
if transfer_stats['errors']:
    print(f"错误: {transfer_stats['errors']}")
```

## 故障排除

1. **文件不存在**：检查路径是否正确，确保模型文件存在
2. **维度不匹配**：检查预测器和EXPERT_ACTOR的LSTM配置是否一致
3. **设备错误**：确保模型和权重在同一设备上
4. **权重未生效**：确保调用了 `old_expert_policy.load_state_dict()`

## 相关文件

- `fmoe/utils/weight_transfer.py` - 权重迁移实现
- `scripts/example_use_pretrained_weights.py` - 完整示例
- `scripts/use_pretrained_v4_weights.py` - 简化示例
- `fmoe/PPOwithValue.py` - PPO实现
- `fmoe/models/routing_predictor.py` - 预测器模型定义

