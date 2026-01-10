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
    expert_size=4 * 1024 * 1024,  # 4,194,304 参数 (第一层MLP权重参数: d_model * expert_hidden_size = 1024 * 4096。注意: ParallelMLP有两层，但expert_size在RL训练中用于估算副本传输时间，使用第一层权重参数。实际传输可能包括所有参数8,393,728，但估算时使用此值)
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
    rnn_output_dim=256,  # LSTM输出维度，与预训练脚本的hidden_size保持一致（256）
    rnn_hidden_dim=256,  # LSTM隐藏层维度，与预训练脚本的hidden_size保持一致（256，原: 48）
    rnn_num_layers=4,  # LSTM层数，与预训练脚本的num_layers保持一致（4，原: 5，硬编码在EXPERT_ACTOR中）
    # 预训练权重迁移配置
    use_pretrained_predictor=True,  # 是否使用预训练predictor权重初始化EXPERT_ACTOR（默认False，设为True以启用）
    pretrained_predictor_path='./saved_models/routing_predictor_v4/best_model.pth',  # 预训练权重路径
    data_path='/root/workspace/fastmoe/gates_data/bert_fastmoe_rlopt/routing_data.merged.npy',
    ckpt_path=None,
    save_path='saved_finetune',
    result_path='RL_pretrain_from_collected',
    use_data=True,
    ppo_step=10,
    max_epochs=10,
    batch_num=10,
    batch_size=16,  # 从32减到16以减少内存占用（如果仍OOM，可进一步减到8）
    num_ins=2000,
    prob_random=0.1,
    prob_faster=0.1,
    max_updates=2000,
    lr=1e-3,
    decayflag=True,
    decay_step_size=30,
    decay_ratio=0.95,
    epsilon=1,
    FLOPS=330e12,  # RTX 4090 FP16 Tensor Core (原: 46e12 FP32，已更新以匹配运行脚本)
    gpu_per_node=4,
    gamma=0.7,
    beta_balance=0.1,  # 负载均衡奖励权重
    beta_reducecom=0.3,  # 通信减少奖励权重（奖励减少通信开销，范围[0, 1]）
    beta_speedup=1,  # 性能提升奖励权重（主要目标）
    beta_replicas=0.1,  # 过度副本惩罚权重
    k_epochs=10,  # 从20减到10以减少内存占用（PPO更新轮数减半，内存减半）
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
    gpu_embedding_scale=1.0  # Embedding维度的scale值（默认1.0，因为embedding通常已归一化）
)