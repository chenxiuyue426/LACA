#!/usr/bin/env python3
"""
示例：如何在RL训练中使用预训练的LSTM权重

这个脚本展示了如何：
1. 加载预训练的预测器权重
2. 将LSTM权重迁移到EXPERT_ACTOR
3. 开始RL训练（微调阶段）
"""

import sys
import os
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from fmoe.PPOwithValue import PPO, EXPERT_ACTOR
from fmoe.utils.weight_transfer import load_and_transfer_weights
from fmoe.Params import configs


def main():
    # 配置 - 使用v4版本的预训练模型
    predictor_checkpoint = './saved_models/routing_predictor_v4/best_model.pth'
    device = torch.device(configs.device if torch.cuda.is_available() else 'cpu')
    
    print("=" * 60)
    print("使用预训练LSTM权重初始化EXPERT_ACTOR")
    print("=" * 60)
    
    # 1. 创建EXPERT_ACTOR（与正常创建相同）
    print("\n1. 创建EXPERT_ACTOR...")
    expert_actor = EXPERT_ACTOR(
        expert_feature_dim=configs.expert_feature_dim,
        rnn_hidden_dim=configs.rnn_hidden_dim,
        hidden_dim=configs.hidden_dim_actor,
        num_layers=configs.num_mlp_layers_actor,
        old_policy=False
    ).to(device)
    
    print(f"   ✓ EXPERT_ACTOR创建完成")
    print(f"   - 输入维度: {configs.expert_feature_dim}")
    print(f"   - LSTM隐藏层维度: {configs.rnn_hidden_dim}")
    print(f"   - LSTM层数: {expert_actor.rnn_num_layers}")
    
    # 2. 加载并迁移预训练权重
    print(f"\n2. 加载预训练权重从: {predictor_checkpoint}")
    
    if not os.path.exists(predictor_checkpoint):
        print(f"   ✗ 错误: 文件不存在: {predictor_checkpoint}")
        print(f"   请先运行预训练脚本: scripts/train_routing_predictor.sh")
        return
    
    try:
        transfer_stats = load_and_transfer_weights(
            predictor_checkpoint,
            expert_actor,
            device=str(device)
        )
        
        print(f"\n   迁移统计:")
        print(f"   - 匹配的权重: {transfer_stats['matched']}")
        print(f"   - 适配的权重: {transfer_stats['adapted']}")
        print(f"   - 跳过的权重: {transfer_stats['skipped']}")
        if transfer_stats['errors']:
            print(f"   - 错误: {len(transfer_stats['errors'])}")
            for error in transfer_stats['errors'][:5]:  # 只显示前5个错误
                print(f"     * {error}")
        
        print(f"   ✓ 权重迁移完成")
        
    except Exception as e:
        print(f"   ✗ 权重迁移失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 3. 可选：冻结LSTM层进行微调
    freeze_lstm = False  # 设置为True可以冻结LSTM，只训练其他层
    if freeze_lstm:
        print(f"\n3. 冻结LSTM层（只微调其他层）...")
        for param in expert_actor.rnn.parameters():
            param.requires_grad = False
        print(f"   ✓ LSTM层已冻结")
    else:
        print(f"\n3. LSTM层可训练（端到端微调）...")
        print(f"   ✓ 所有层都可训练")
    
    # 4. 创建PPO agent（使用迁移了权重的expert_actor）
    print(f"\n4. 创建PPO agent...")
    
    # 注意：这里需要手动创建PPO，因为PPO类内部会创建新的EXPERT_ACTOR
    # 所以我们需要修改PPO的初始化，或者直接替换已创建的expert_actor
    
    # 方案A：修改PPO类以接受预初始化的actor（需要修改PPOwithValue.py）
    # 方案B：创建PPO后，手动替换expert_policy的权重（简单方案）
    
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
    
    # 将迁移了权重的expert_actor的权重复制到PPO的expert_policy
    ppo.expert_policy.load_state_dict(expert_actor.state_dict())
    ppo.old_expert_policy.load_state_dict(expert_actor.state_dict())
    
    # 移动到设备
    ppo.expert_policy = ppo.expert_policy.to(device)
    ppo.old_expert_policy = ppo.old_expert_policy.to(device)
    
    print(f"   ✓ PPO agent创建完成，已使用预训练权重")
    
    # 5. 开始RL训练（微调阶段）
    print(f"\n5. 开始RL训练（微调阶段）...")
    print(f"   现在可以调用 ppo.update() 或 main() 开始训练")
    print(f"   预训练的LSTM已经学会了路由模式，RL训练将在此基础上优化策略")
    
    print(f"\n" + "=" * 60)
    print("准备完成！")
    print("=" * 60)
    print(f"\n下一步：")
    print(f"  运行RL训练:")
    print(f"    cd {PROJECT_ROOT}/fmoe")
    print(f"    python3 PPOwithValue.py")
    print(f"\n或者使用训练脚本:")
    print(f"    {PROJECT_ROOT}/scripts/train_rl_from_collected_data.sh")
    print()


if __name__ == '__main__':
    main()

