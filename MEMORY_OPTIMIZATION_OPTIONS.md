# RL训练内存优化方案

## 当前配置分析

### 内存瓶颈
- **序列长度**: `train_step=700` (非常长)
- **Batch size**: `batch_size=32`
- **PPO更新轮数**: `k_epochs=20` (需要重复计算20次)
- **LSTM配置**: `rnn_hidden_dim=256`, `rnn_num_layers=4`
- **全局expert数量**: `n_e * n_g = 4 * 8 = 32`

### 内存估算
- **LSTM输出内存**: `batch_size * train_step * rnn_hidden_dim * n_e * n_g * 4 bytes`
  - = `32 * 700 * 256 * 32 * 4` = **734 MB** (单次前向)
- **k_epochs循环**: 需要存储20次计算图 = **~15 GB** (估算)
- **总内存需求**: 模型参数 + 激活值 + 梯度 + 优化器状态 ≈ **20-25 GB**

## 优化方案（按优先级）

### 方案1: 减少Batch Size（最简单，推荐先试）
**优点**: 立即生效，无需修改代码
**缺点**: 可能影响训练稳定性

```python
# 在 Params.py 中修改
batch_size=16  # 从32减到16，内存减半
# 或
batch_size=8   # 进一步减少
```

### 方案2: 减少序列长度（推荐）
**优点**: 大幅减少内存，保持batch size
**缺点**: 可能影响长期依赖学习

```python
# 在 Params.py 中修改
train_step=350  # 从700减到350，内存减半
# 或
train_step=200  # 进一步减少
```

### 方案3: 减少PPO更新轮数
**优点**: 减少重复计算
**缺点**: 可能影响样本利用率

```python
# 在 Params.py 中修改
k_epochs=10  # 从20减到10，内存减半
# 或
k_epochs=5   # 进一步减少
```

### 方案4: 梯度累积（推荐，保持有效batch size）
**优点**: 保持有效batch size，减少内存峰值
**缺点**: 需要修改代码

实现方式：将batch分成多个micro-batch，累积梯度后再更新

### 方案5: 混合精度训练（FP16）
**优点**: 内存减半，速度提升
**缺点**: 需要修改代码，可能有数值稳定性问题

### 方案6: 多GPU训练（DataParallel）
**优点**: 线性扩展内存和计算
**缺点**: 需要多GPU，通信开销

## 推荐组合方案

### 快速方案（无需改代码）
```python
batch_size=16      # 减半
train_step=350     # 减半
k_epochs=10        # 减半
```
**预期内存**: ~5-8 GB

### 平衡方案（少量代码修改）
```python
batch_size=16
train_step=350
k_epochs=10
# + 梯度累积（accumulation_steps=2）
```
**预期内存**: ~4-6 GB，有效batch size仍为32

### 最优方案（需要较多代码修改）
```python
batch_size=16
train_step=350
k_epochs=10
# + 混合精度训练（FP16）
# + 梯度累积
```
**预期内存**: ~2-3 GB

## 多GPU训练方案

如果需要保持大batch size和长序列，可以考虑多GPU训练：

### 使用DataParallel（简单）
- 自动将batch分配到多个GPU
- 内存和计算线性扩展
- 需要2-4个GPU

### 使用DistributedDataParallel（推荐）
- 更高效，通信开销更小
- 需要修改代码支持分布式训练
- 适合大规模训练

## 建议

1. **先尝试方案1+2+3**（修改Params.py即可）
2. 如果还不够，**添加梯度累积**（需要修改PPO.update）
3. 如果仍不够，**考虑多GPU训练**或**混合精度训练**

