import types

configs = types.SimpleNamespace(
    device="cuda:1",
    GPU_Mem=24,
    topk=1,
    train_step=700,  # 增加序列长度以提升训练效果，充分利用GPU内存
    simu_tokens=128 * 256,  # seq_len * global_batch_size = 32768 (batch_size=32, global_batch_size=256)
    n_e=32,
    n_g=32,
    rewardscale=0.,
    token_size=1024.,
    expert_size=2 * 1024 * 1024,  # 2,097,152 参数 (约2MB，降低expert传输开销，使得在token传输比例较低时也有收益。原4MB需要50%+token传输才有收益，2MB在25-30%时就有收益，更适合RL调度)
    data_size=4.,
    # 带宽参数：intra_nodebd 用于节点内带宽（bytes/s），可在消融实验中改成 100/200/300 GB/s 等
    intra_nodebd=100000000000.0,
    inter_nodebd=12.5 * 1e9,  # 12.5 GBps = 100 Gbps 网络带宽 (bytes/s，与 FMOE_FASTER_GLBPLC_NETBW=12.5 GBps 一致)
    num_layers=3,  # GNN层数
    num_moe_layers=12,  # MoE模型中的layer数量
    # layer_state_mapping: 决定如何从训练数据中选择时间步数据
    # 由于layer调用顺序固定，数据是周期性组织的：时间步 i, i+12, i+24, ... 对应 Layer i
    # - 'direct': layer_id直接映射到时间步（layer 0用state 0，layer 1用state 1，...）
    #   使用每个layer在第一个周期的历史路由数据，适合固定layer调用顺序的场景
    # - 'random': 为每个batch-layer组合随机选择时间步（增加训练数据的多样性）
    #   从该layer对应的所有周期数据中随机选择，适用于需要更多数据变化的场景
    # 注意：这个参数主要用于RL训练时的数据采样策略，不影响layer之间的数据传递顺序
    layer_state_mapping='direct',  # Layer到State的映射方式：'direct'（直接映射）或'random'（随机映射）
    enable_layer_placement=True,  # 是否启用layer级别的放置方案管理
    neighbor_pooling_type='average',
    graph_pool_type='average',
    expert_feature_dim=8,  # 优化后：从12维降至8维（删除固定值特征，保留关键动态特征）
    gpu_feature_dim=8,      # 优化后：从12维降至8维（删除固定值特征，保留关键动态特征）
    expert_output_dim=2,
    gpu_output_dim=64,
    input_dim=2,
    hidden_dim=64,
    output_dim=8,
    num_mlp_layers_feature_extract=2,
    num_mlp_layers_actor=2,
    hidden_dim_actor=128,
    Init=True,
    hidden_dim_critic=128,
    gpu_num_heads=4,
    rnn_output_dim=256,  # LSTM输出维度，与预训练脚本的hidden_size保持一致（256）
    rnn_hidden_dim=256,  # LSTM隐藏层维度，与预训练脚本的hidden_size保持一致（256，原: 48）
    rnn_num_layers=4,  # LSTM层数，与预训练脚本的num_layers保持一致（4，原: 5，硬编码在EXPERT_ACTOR中）
    # LSTM 模块使用开关（消融实验用）：True=正常使用LSTM时序embedding；False=禁用LSTM，仅使用静态特征
    enable_lstm_module=True,
    # 预训练权重迁移配置（注意：这是预训练的routing predictor，不是RL模型）
    use_pretrained_predictor=True,  # 是否使用预训练predictor权重初始化EXPERT_ACTOR的LSTM部分（推荐True，有助于快速收敛）
    # 使用你指定的混合数据版本 LSTM 预训练权重
    pretrained_predictor_path='/root/workspace/fastmoe-RLopt/saved_models/routing_predictor_v4_mixed/best_model.pth',
    data_path='/root/workspace/fastmoe/gates_data/synthetic_rl_data/routing_data.gpt_32e32g.npy',  # GPT真实轨迹生成的RL离线数据
    # Phase 2: 从 Phase 1 的最佳checkpoint继续训练
    ckpt_path='/root/workspace/fastmoe-RLopt/saved_network/RL_pretrain_from_collected/layer_11/final',
    save_path='saved_finetune_scalability_e32_g32_bw100GB',  # 模型保存路径（训练过程中保存的新模型，标注gpt）
    # Phase 1 使用的结果路径（已包含RL_pretrain_from_collected/best_value100）
    result_path='RL_scalability_e32_g32_bw100GB',  # 相对fmoe根目录的子目录名，标注gpt
    use_data=True,
    max_epochs=30,  # 增加训练轮数以提升收敛，找到更优策略
    batch_size=8,  # OOM FIX: 从32降低到8以解决CUDA内存不足问题。如果仍OOM，可进一步降低到4
    prob_random=0.15,  # IMPROVED: 从0.1增加到0.15，增加随机探索，帮助策略跳出局部最优
    prob_faster=0.1,
    max_updates=2000,
    lr=5e-5,  # STABILITY FIX: 进一步降低学习率（从1e-4到5e-5），提高训练稳定性，防止loss波动
    decayflag=True,
    decay_step_size=50,  # DIAGNOSIS FIX: 增加衰减步数（从30到50），减缓学习率衰减
    decay_ratio=0.98,  # DIAGNOSIS FIX: 提高衰减比例（从0.95到0.98），更慢的衰减
    # PPO trajectory配置（标准off-policy PPO）
    ppo_trajectory_length=16,  # 收集多少个时间步（iteration）作为一个trajectory，然后批量更新。建议16-32，平衡样本量和更新频率
    epsilon=0.2,  # STABILITY FIX: 降低基础探索率（从0.3到0.2），减少随机性，提高稳定性
    epsilon_min=0.02,  # RL_OPT: 最小探索率，用于epoch级退火，保证后期仍保留少量探索
    epsilon_decay_epochs=15,  # RL_OPT: 在多少个epoch内从epsilon退火到epsilon_min（线性），默认前半程完成退火
    FLOPS=330e12,  # RTX 4090 FP16 Tensor Core (原: 46e12 FP32，已更新以匹配运行脚本)
    gpu_per_node=4,
    gamma=0.9,  # CRITICAL FIX: 从0.7增加到0.9，考虑长期影响，特别是对于跨迭代优化场景
    beta_balance=0.05,  # 进一步降低负载均衡权重，以突出speedup信号
    beta_reducecom=0.1,  # 进一步降低通信减少权重，以突出speedup信号
    beta_speedup=5,  # 大幅增加speedup权重（主要目标），让策略更专注于性能提升
    beta_replicas=0.1,  # STABILITY FIX: 增加replica权重（从0.05到0.1），鼓励副本创建，提高speedup
    beta_load_matching=5.0,  # STRATEGY FIX: 大幅增加负载匹配reward权重（从2.0到5.0），强化策略信号
    k_epochs=3,  # STABILITY FIX: 进一步降低更新轮数（从5到3），减少过度更新，防止loss波动
    eps_clip=0.1,  # STABILITY FIX: 进一步降低clip参数（从0.15到0.1），更保守的更新，防止策略突变
    vloss_coef=0.3,  # STABILITY FIX: 进一步降低value loss权重（从0.5到0.3），减少value loss的影响
    ploss_coef=2,
    entloss_coef=0.3,  # STABILITY FIX: 降低探索系数（从0.5到0.3），减少过度探索导致的波动
    finetune_step=5,
    num_mlp_layers_critic=2,
    # GNN配置参数（替代硬编码的魔法数字）
    gnn_adj_scale=1000.0,  # 邻接矩阵缩放因子（替代硬编码的1000）
    gnn_eps_min=0.01,  # eps最小值（替代硬编码的0.01）
    gnn_eps_max=0.1,  # eps最大值（替代硬编码的0.1）
    gnn_mask_value=-1e6,  # 掩码值（替代硬编码的-1000或-1e6）
    gnn_use_residual=True,  # 是否使用残差连接
    gnn_residual_connection='first',  # 残差连接方式：'first', 'previous', 'adaptive', 'none'
    gnn_use_normalization=True,  # 是否使用归一化
    # Top-K邻居选择策略配置
    gnn_topk_strategy='fixed',  # Top-K策略：'fixed'（固定K）, 'adaptive'（自适应K）, 'threshold'（阈值过滤）
    gnn_topk_threshold_ratio=0.1,  # 阈值比例（自适应/阈值策略下，相对于最大权重的比例，默认0.1）
    gnn_topk_min_neighbors=1,  # 最小邻居数（自适应策略下，确保至少选择N个邻居，默认1）
    gnn_topk_use_attention=False,  # 是否使用注意力机制替代简单的Top-K（默认False）
    # RL Worker配置参数（防止阻塞）
    rl_worker_timeout=0.1,  # RL worker队列获取超时时间（秒，默认0.1秒）
    rl_request_timeout=0.001,  # 主进程请求RL结果的超时时间（秒，默认0.001秒=1ms，极短以避免阻塞MoE计算）
    # 决策质量评估和反馈机制配置
    decision_logging_enabled=True,  # 是否启用决策日志记录（默认True）
    decision_log_path=None,  # 决策日志保存路径（None则使用默认路径：gates_data/decision_logs/）
    decision_log_save_interval=10,  # 每N条决策保存一次日志（默认100）
    # 实时性能监控配置
    performance_monitoring_enabled=True,  # 是否启用性能监控（默认True）
    performance_latency_threshold=1.0,  # 延迟告警阈值（秒，默认1.0秒）
    performance_success_rate_threshold=0.7,  # 成功率告警阈值（默认0.7，即70%）
    performance_improvement_threshold=-0.1,  # 改进率告警阈值（默认-0.1，即允许10%的退化）
    # 决策分析配置
    decision_analysis_enabled=True,  # 是否启用决策分析（默认True）
    decision_analysis_report_interval=500,  # 每N条决策生成一次分析报告（默认500）
    # 特征归一化配置
    use_feature_layer_norm=True,  # 是否在Actor输入前使用Layer Normalization（默认True）
    feature_layer_norm_eps=1e-5,  # LayerNorm的epsilon值（默认1e-5）
    # Embedding聚合配置
    embedding_aggregation_method='weighted_by_load',  # Embedding聚合方式：'simple_average'（简单平均）或'weighted_by_load'（根据负载加权，默认）
    embedding_aggregation_min_weight=1e-6,  # 加权聚合时的最小权重（防止除零，默认1e-6）
    # 归一化系数配置（根据实际特征值范围调整，确保归一化后值在合理范围-10~10）
    # Expert特征归一化系数（8维）
    # [0]: 当前负载 (0~1e6, 典型值~8192), [1]: 副本数 (0~8), [2]: 需要传输的令牌数 (0~8192, 典型值~3277)
    # [3]: 负载方差 (0~1e6), [4]: 负载趋势 (-1e3~1e3), [5]: 副本利用率 (0~1)
    # [6]: 负载不均衡度 (-1e3~1e3), [7]: 预留特征
    # 优化原则：scale值应覆盖典型值的2-3倍，确保归一化后典型值在0.3-0.5范围，最大值不超过1
    expert_feature_scales=[1e4, 1, 1e4, 1e6, 1e3, 1, 1e3, 1],  # [0]和[2]改为1e4（基于simu_tokens=32768/n_e*1.25=10240，确保归一化后典型值约0.3-0.5）
    # GPU特征归一化系数（8维基础）
    # [0]: 计算比率 (0~1e4, 典型值~5330), [1]: 通信比率 (0~5e3, 典型值~1229), [2]: 副本数 (0~n_e)
    # [3]: 队列长度 (0~1e3), [4]: 缓存命中率 (0~1), [5]: 负载变化率 (-1~1)
    # [6-7]: 预留特征
    # 优化原则：基于simu_tokens=32768/n_g*2.5=10240（计算比率）和simu_tokens/n_g*1.25=5120（通信比率）
    gpu_base_feature_scales=[1e4, 5e3, 1, 1e3, 1, 1, 1, 1],  # [0]改为1e4（基于simu_tokens/n_g*2.5），[1]改为5e3（基于simu_tokens/n_g*1.25），确保归一化后典型值约0.3-0.5
    gpu_embedding_scale=1.0,  # Embedding维度的scale值（默认1.0，因为embedding通常已归一化）
    # 学习率调度配置（Learning Rate Scheduling）
    enable_lr_scheduler=False,  # 是否启用学习率调度器（默认False）
    lr_scheduler_type='plateau',  # 调度器类型：'plateau'（验证指标不改善时降低LR）或'step'（固定步长降低）
    lr_scheduler_factor=0.5,  # LR衰减因子（默认0.5，即每次降低50%）
    lr_scheduler_patience=3,  # LR调度耐心值：连续N个验证周期没有改善则降低LR（默认3）
    lr_scheduler_min_lr=1e-6,  # 最小学习率（默认1e-6）
    lr_scheduler_verbose=True,  # 是否打印LR调度信息（默认True）
    # RL 训练策略配置
    use_simple_reward=True,  # 是否使用简化奖励（只聚焦 speedup + 副本成本 + 负载匹配）
    use_gpu_embedding=False,  # 是否在GPU编码中使用 LSTM / predictor 提供的 embedding（特征消融开关）
    curriculum_layer_id=None,  # 分层热身训练时指定的 layer id；None 表示正常12层混合训练
    # ===== 环境建模与动作空间强化相关超参 =====
    # 基线延迟建模强化：让“无副本 baseline 明显更差”，放大其通信与计算时间
    baseline_comm_scale=1.5,   # 基线通信时间放大系数（>1 表示基线更慢）
    baseline_compute_scale=1.2,  # 基线计算时间放大系数
    # RL 延迟建模微调：适当减轻副本传输成本，突出“多副本 → 更快”的信号
    rl_comm_scale=1.0,              # RL 通信时间系数（通常保持1.0）
    rl_compute_scale=1.0,           # RL 计算时间系数（通常保持1.0）
    rl_replica_penalty_scale=0.7,   # RL 副本传输时间系数（<1 代表副本相对更便宜）
    # 副本使用策略：放宽全局/单 expert 副本上限，允许更激进的复制
    global_replica_ratio_cap=0.6,      # 全局副本总量上限，相对于 n_e * n_g 的比例
    per_expert_replica_cap_ratio=0.5,  # 单个 expert 在非 owner GPU 上可使用的比例上限（相对于 n_g）
    # 多 GPU 动作：单次动作可同时对多个 GPU 做 add/remove，放大一次动作对 latency 的影响
    multi_gpu_topk_add=3,       # 执行"add 副本"时，最多在 Top-K 候选 GPU 上创建副本
    multi_gpu_topk_remove=2,    # 执行"remove 副本"时，最多在 Top-K 候选 GPU 上删除副本（不含 owner）
    # ===== 新 Reward 设计权重参数 =====
    # 基于数学公式的 reward 设计：r_t = alpha*r_perf + beta*r_balance + gamma*r_replica + delta*r_comm
    reward_alpha=8.0,   # 性能提升权重（主目标：真实加速）
    reward_beta=2.0,    # 负载均衡权重（辅助目标）
    reward_gamma=3.0,   # 副本成本惩罚权重（抑制过度复制）
    reward_delta=1.0,   # 通信效率惩罚权重（抑制无效通信）
)