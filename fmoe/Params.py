import types

configs = types.SimpleNamespace(
    device="cuda:5",
    GPU_Mem=24,
    topk=1,
    train_step=700,
    simu_tokens=4096 * 4,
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
    expert_size=2 * 1024 * 1024,
    data_size=4.,
    balance_threshold=1.05,
    intra_nodebd=11e9,
    inter_nodebd=12.5e9,
    HBM_bandwidth=1e12,
    stage1_end=1000,
    stage2_end=1500,
    expert_transition_window=1000,
    pop_experts_min=1,
    pop_experts_max=3,
    pop_ratio_min=0.7,
    pop_ratio_max=0.9,
    num_layers=3,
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
    rnn_output_dim=48,
    rnn_hidden_dim=48,
    data_path='/root/workspace/fastmoe/gates_data/bert_fastmoe_rlopt/routing_data.merged.npy',
    ckpt_path=None,
    save_path='saved_finetune',
    result_path='RL_pretrain_from_collected',
    use_data=True,
    ppo_step=10,
    max_epochs=10,
    batch_num=10,
    batch_size=32,
    num_ins=2000,
    prob_random=0.1,
    prob_faster=0.1,
    max_updates=2000,
    lr=1e-3,
    decayflag=True,
    decay_step_size=30,
    decay_ratio=0.95,
    epsilon=1,
    FLOPS=46e12,
    gpu_per_node=4,
    gamma=0.7,
    beta_balance=0.1,
    beta_reducecom=0.3,
    beta_speedup=1,
    beta_replicas=0.1,  # Penalty weight for excessive replicas
    k_epochs=20,
    eps_clip=0.2,
    vloss_coef=1,
    ploss_coef=2,
    entloss_coef=0.01,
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
    # 归一化系数配置（可根据实际特征值范围调整）
    # Expert特征归一化系数（8维）
    expert_feature_scales=[1e3, 1, 1e2, 1e6, 1e3, 1, 1e3, 1],  # 对应[0-7]维特征的scale值
    # GPU特征归一化系数（8维基础）
    gpu_base_feature_scales=[1e3, 1e2, 1, 1e3, 1, 1, 1, 1],  # 对应[0-7]维基础特征的scale值
    gpu_embedding_scale=1.0  # Embedding维度的scale值（默认1.0，因为embedding通常已归一化）
)