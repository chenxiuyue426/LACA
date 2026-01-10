import types

configs = types.SimpleNamespace(
    device="cuda:5",
    GPU_Mem=24,
    topk=1,
    train_step=350,  # 从700减到350以减少内存占用（序列长度减半，内存减半）
    simu_tokens=128 * 512,  # seq_len * global_batch_size = 65536 (原: 4096 * 4 = 16384，已更新以匹配运行脚本)
    PolicyStep=10,
    n_e=4,
    n_g=8,
    rewardscale=0.,
    init_quality_flag=False,
    low=-99,
    high=99,
    np_seed_train=200,
    np_seed_validation=200,
    torch_seed=600,
    et_normalize_coef=1000,
    dr_normalize_coef=100,
    wkr_normalize_coef=1,
    token_size=1024.,
    expert_size=2 * 1024 * 1024,  # 2,097,152 参数 (约2MB，降低expert传输开销，使得在token传输比例较低时也有收益。原4MB需要50%+token传输才有收益，2MB在25-30%时就有收益，更适合RL调度)
    data_size=4.,
    balance_threshold=1.05,
    intra_nodebd=11e9,
    inter_nodebd=12.5 * 1e9,  # 12.5 GBps = 100 Gbps 网络带宽 (bytes/s，与 FMOE_FASTER_GLBPLC_NETBW=12.5 GBps 一致)
    HBM_bandwidth=1e12,
    stage1_end=1000,
    stage2_end=1500,
    expert_transition_window=1000,
    pop_experts_min=1,
    pop_experts_max=3,
    pop_ratio_min=0.7,
    pop_ratio_max=0.9,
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
    # 预训练权重迁移配置（注意：这是预训练的routing predictor，不是RL模型）
    use_pretrained_predictor=True,  # 是否使用预训练predictor权重初始化EXPERT_ACTOR的LSTM部分（推荐True，有助于快速收敛）
    pretrained_predictor_path='./saved_models/routing_predictor_v4/best_model.pth',  # 预训练routing predictor权重路径（这是预测器模型，不是RL模型）
    data_path='/root/workspace/fastmoe/gates_data/bert_fastmoe_rlopt/routing_data.merged.npy',
    ckpt_path=None,  # 从头训练：设置为None，不使用之前的RL模型checkpoint。如果想继续之前的训练，设置为checkpoint目录路径
    save_path='saved_finetune',  # 模型保存路径（训练过程中保存的新模型）
    result_path='RL_pretrain_from_collected',  # 结果保存路径（训练过程中保存的新模型）
    use_data=True,
    ppo_step=10,
    max_epochs=30,  # 从10增加到50，增加训练时间以提升收敛
    batch_num=10,
    batch_size=32,  # RTX 4090 (24GB)可支持更大batch size，加快训练速度
    num_ins=2000,
    prob_random=0.15,  # IMPROVED: 从0.1增加到0.15，增加随机探索，帮助策略跳出局部最优
    prob_faster=0.1,
    max_updates=2000,
    lr=5e-4,  # IMPROVED: 从1e-3降低到5e-4，增加训练稳定性，减少策略更新过于激进的问题
    decayflag=True,
    decay_step_size=30,
    decay_ratio=0.95,
    epsilon=1,
    FLOPS=330e12,  # RTX 4090 FP16 Tensor Core (原: 46e12 FP32，已更新以匹配运行脚本)
    gpu_per_node=4,
    gamma=0.9,  # CRITICAL FIX: 从0.7增加到0.9，考虑长期影响，特别是对于跨迭代优化场景
    beta_balance=0.2,  # CRITICAL FIX: 从0.1增加到0.2，负载均衡重要（增加权重以更好引导负载均衡）
    beta_reducecom=0.3,  # 通信减少奖励权重（奖励减少通信开销，范围[0, 1]）
    beta_speedup=1,  # 性能提升奖励权重（主要目标）
    beta_replicas=0.1,  # 过度副本惩罚权重
    k_epochs=15,  # RTX 4090可支持更多更新轮数，提升训练稳定性
    eps_clip=0.2,
    vloss_coef=1,
    ploss_coef=2,
    entloss_coef=0.1,  # IMPROVED: 从0.05增加到0.1，鼓励更多探索，避免过早收敛到次优策略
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
    rl_request_timeout=0.01,  # 主进程请求RL结果的超时时间（秒，默认0.01秒，非常短以保持训练流畅）
    # 决策质量评估和反馈机制配置
    decision_logging_enabled=True,  # 是否启用决策日志记录（默认True）
    decision_log_path=None,  # 决策日志保存路径（None则使用默认路径：gates_data/decision_logs/）
    decision_log_save_interval=100,  # 每N条决策保存一次日志（默认100）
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
    # [0]: 当前负载 (0~1e6, 典型值~16384), [1]: 副本数 (0~8), [2]: 需要传输的令牌数 (0~16384, 典型值~6554)
    # [3]: 负载方差 (0~1e6), [4]: 负载趋势 (-1e3~1e3), [5]: 副本利用率 (0~1)
    # [6]: 负载不均衡度 (-1e3~1e3), [7]: 预留特征
    # 优化原则：scale值应覆盖典型值的2-3倍，确保归一化后典型值在0.3-0.5范围，最大值不超过1
    expert_feature_scales=[2e4, 1, 2e4, 1e6, 1e3, 1, 1e3, 1],  # [0]和[2]改为2e4（基于simu_tokens/n_e*1.25，确保归一化后典型值约0.3-0.5）
    # GPU特征归一化系数（8维基础）
    # [0]: 计算比率 (0~2e4, 典型值~10650), [1]: 通信比率 (0~1e4, 典型值~2458), [2]: 副本数 (0~n_e)
    # [3]: 队列长度 (0~1e3), [4]: 缓存命中率 (0~1), [5]: 负载变化率 (-1~1)
    # [6-7]: 预留特征
    # 优化原则：基于simu_tokens/n_g*2.5（计算比率）和simu_tokens/n_g*1.25（通信比率）
    gpu_base_feature_scales=[2e4, 1e4, 1, 1e3, 1, 1, 1, 1],  # [0]改为2e4（基于avg_load*2.5），[1]改为1e4（基于avg_load*1.25），确保归一化后典型值约0.3-0.5
    gpu_embedding_scale=1.0,  # Embedding维度的scale值（默认1.0，因为embedding通常已归一化）
    # 学习率调度配置（Learning Rate Scheduling）
    enable_lr_scheduler=False,  # 是否启用学习率调度器（默认False）
    lr_scheduler_type='plateau',  # 调度器类型：'plateau'（验证指标不改善时降低LR）或'step'（固定步长降低）
    lr_scheduler_factor=0.5,  # LR衰减因子（默认0.5，即每次降低50%）
    lr_scheduler_patience=3,  # LR调度耐心值：连续N个验证周期没有改善则降低LR（默认3）
    lr_scheduler_min_lr=1e-6,  # 最小学习率（默认1e-6）
    lr_scheduler_verbose=True  # 是否打印LR调度信息（默认True）
)