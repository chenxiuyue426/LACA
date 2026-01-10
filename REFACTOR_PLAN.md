# RL训练代码重构计划（方案B：state是时间步）

## 一、重构目标

将当前的RL训练代码重构为支持：
1. **Layer级别的放置方案管理**：每个MoE layer有独立的初始放置方案p0和迭代放置方案pi(t)
2. **迭代循环**：在同一个batch内进行多次迭代（t(1), t(2), ...），每次迭代遍历所有layer
3. **状态独立性**：每个layer的放置方案独立维护，layer i的调度不影响layer i+1的初始状态

## 二、架构设计

### 2.1 数据结构设计

```python
# Simulate_Env类扩展
class Simulate_Env:
    def __init__(self, n_e, n_g, num_moe_layers):
        # 新增：Layer级别的放置方案管理
        self.num_moe_layers = num_moe_layers
        # layer_placements[iteration][layer_id] = replica_map
        self.layer_placements = {}  # Dict[int, Dict[int, np.ndarray]]
        # 初始放置方案 p0[layer_id] = replica_map
        self.initial_placements = {}  # Dict[int, np.ndarray]
        
    def reset(self, data, ..., layer_placements=None):
        # layer_placements: Dict[int, np.ndarray] - 每个layer的初始放置方案
        # 如果为None，使用默认p0（每个expert在原始GPU上）
        # 如果提供，使用提供的放置方案作为p0
        pass
    
    def get_layer_placement(self, iteration, layer_id):
        # 获取指定iteration和layer的放置方案
        # 第一次迭代（iteration=0）: 返回p0[layer_id]
        # 后续迭代: 返回layer_placements[iteration-1][layer_id]
        pass
    
    def update_layer_placement(self, iteration, layer_id, replica_map):
        # 更新指定iteration和layer的放置方案
        pass
```

### 2.2 训练循环重构

```python
# main函数中的训练循环
for batch_idx, batch in enumerate(data_loader):
    env = Simulate_Env(configs.n_e * configs.n_g, configs.n_g, configs.num_moe_layers)
    data_batch = batch.numpy()  # [batch_size, train_step, n_e, n_g]
    
    # 初始化所有layer的初始放置方案p0
    # 方式1：从reset中初始化（默认p0）
    # 方式2：从数据中推断或加载（如果有保存的p0）
    
    # 外层循环：迭代t(1), t(2), ...
    for iteration in range(configs.num_iterations):
        memory = Memory()  # 每个iteration使用新的memory
        
        # 重置env状态（使用上一次iteration的放置方案或初始p0）
        if iteration == 0:
            # 第一次迭代：使用初始p0
            layer_placements_p0 = {layer_id: env.get_initial_placement(layer_id) 
                                   for layer_id in range(configs.num_moe_layers)}
        else:
            # 后续迭代：使用上一次iteration的放置方案
            layer_placements_p0 = {
                layer_id: env.get_layer_placement(iteration - 1, layer_id)
                for layer_id in range(configs.num_moe_layers)
            }
        
        # 内层循环：遍历所有layer（layer 0, 1, 2, ..., N-1）
        for layer_id in range(configs.num_moe_layers):
            # 1. 获取该layer的当前放置方案
            current_placement = layer_placements_p0[layer_id]
            
            # 2. 从数据中获取该layer的输入数据
            # 注意：如果state是时间步，需要确定layer_id对应的数据索引
            # 方案A：每个layer对应不同的时间步（layer_id = state % num_moe_layers）
            # 方案B：每个layer使用相同的数据，但维护独立的放置方案
            state = layer_id  # 或者根据实际映射关系计算
            
            # 3. 基于当前放置方案和环境状态做出调度决策
            expert_nodes, gpu_nodes, gpu_links = env.prepare_state(
                current_placement, data_batch[:, state, :, :]
            )
            
            # 4. RL策略选择action
            expert_index = expert_policy(expert_nodes, ...)
            gpu_index = gpu_policy(gpu_nodes, gpu_links, ...)
            
            # 5. 执行action，更新放置方案
            new_placement = env.step_layer(
                layer_id, expert_index, gpu_index, 
                data_batch[:, state, :, :], current_placement
            )
            
            # 6. 保存当前iteration的放置方案
            env.update_layer_placement(iteration, layer_id, new_placement)
            
            # 7. 计算reward并存储到memory
            reward = calculate_reward(...)
            memory.store(layer_id, iteration, expert_index, gpu_index, reward, ...)
        
        # 8. 使用当前iteration的memory更新策略
        ppo.update(memory, iteration)
```

### 2.3 数据流设计

**关键问题**：如果state是时间步，如何将layer_id映射到数据？

**方案1：Layer映射到时间步**
```python
# 每个layer对应不同的时间步
state = layer_id  # 简单映射：layer 0 -> state 0, layer 1 -> state 1, ...
# 或者循环映射：layer_id = state % num_moe_layers
```

**方案2：Layer共享时间步数据**
```python
# 所有layer使用相同的时间步数据，但维护独立的放置方案
# 这样可以模拟不同layer在不同时刻的调度
state = iteration * num_moe_layers + layer_id  # 确保每个iteration-layer组合有唯一的状态
```

**方案3：从数据中推断layer信息**
```python
# 如果数据中包含layer信息，可以直接使用
# 数据格式可能需要改为: [num_samples, num_moe_layers, n_e, n_g]
```

## 三、实施步骤

### Step 1: 扩展Simulate_Env类

1. 添加`num_moe_layers`参数
2. 添加`layer_placements`和`initial_placements`数据结构
3. 实现`get_layer_placement()`和`update_layer_placement()`方法
4. 修改`reset()`以支持layer级别的初始放置方案
5. 添加`step_layer()`方法，专门处理单个layer的step操作

### Step 2: 添加配置参数

在`Params.py`中添加：
```python
num_moe_layers = 12,  # MoE模型中的layer数量（需要根据实际模型确定）
num_iterations = 3,   # 每次batch的迭代次数（t(1), t(2), t(3)）
```

### Step 3: 重构训练循环

1. 添加外层迭代循环（`for iteration in range(num_iterations)`）
2. 添加内层layer循环（`for layer_id in range(num_moe_layers)`）
3. 实现layer到state的映射逻辑
4. 更新放置方案获取和更新逻辑

### Step 4: 更新Memory类

扩展Memory类以支持按iteration和layer存储：
```python
class Memory:
    def __init__(self):
        # 现有字段保持不变
        # 新增：按iteration和layer组织的字段
        self.layer_expert_selection = {}  # {(iteration, layer_id): list}
        self.layer_gpu_selection = {}     # {(iteration, layer_id): list}
        self.layer_rewards = {}           # {(iteration, layer_id): list}
        # ...
```

### Step 5: 更新PPO.update()方法

修改update方法以处理新的memory结构：
- 支持按iteration和layer组织的数据
- 在计算GAE时，考虑layer间的独立性

## 四、关键决策点

### 决策1：Layer到State的映射

**建议**：采用方案1（简单映射）+ 可配置选项
- 默认：`state = layer_id`（每个layer对应一个固定的时间步）
- 可配置：`state = (iteration * num_moe_layers + layer_id) % train_step`（循环映射）

### 决策2：Layer间是否独立

**建议**：Layer完全独立
- 每个layer维护自己的放置方案
- Layer i的调度不影响layer i+1的初始状态
- 但可以共享全局的环境信息（GPU状态等）

### 决策3：Iteration次数

**建议**：可配置，默认3次
- 可以通过实验确定最优的iteration次数
- 如果收敛快，可以减少iteration次数以提高效率

## 五、兼容性考虑

1. **向后兼容**：保留原有的单layer实现作为fallback
2. **数据格式兼容**：支持现有的数据格式，通过映射转换为layer格式
3. **配置兼容**：新增配置参数有默认值，不影响现有配置

## 六、测试计划

1. **单元测试**：测试Simulate_Env的layer级别管理功能
2. **集成测试**：测试完整的训练循环，验证放置方案的传递
3. **功能测试**：验证迭代循环和layer遍历逻辑
4. **性能测试**：对比重构前后的训练效率和内存使用

