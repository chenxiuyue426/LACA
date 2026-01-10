#!/usr/bin/env python3
"""
快速使用v4预训练权重的示例脚本

使用方法：
1. 直接运行此脚本进行权重迁移
2. 或者在RL训练代码中导入使用
"""

import sys
import os
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from fmoe.PPOwithValue import PPO
from fmoe.utils.weight_transfer import load_and_transfer_weights
from fmoe.Params import configs


def load_pretrained_weights_to_ppo(ppo: PPO, 
                                   checkpoint_path: str = './saved_models/routing_predictor_v4/best_model.pth',
                                   device: str = None):
    """
    将预训练的LSTM权重加载到PPO的expert_policy中
    
    Args:
        ppo: PPO实例
        checkpoint_path: 预训练模型checkpoint路径
        device: 设备（如果为None，使用configs.device）
    
    Returns:
        transfer_stats: 迁移统计信息
    """
    if device is None:
        device = configs.device if torch.cuda.is_available() else 'cpu'
    
    print(f"加载预训练权重从: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"模型文件不存在: {checkpoint_path}")
    
    # 使用权重迁移函数
    transfer_stats = load_and_transfer_weights(
        checkpoint_path,
        ppo.expert_policy,
        device=device
    )
    
    # 同步到old_expert_policy（PPO需要）
    ppo.old_expert_policy.load_state_dict(ppo.expert_policy.state_dict())
    
    print(f"✓ 权重迁移完成")
    print(f"  - 匹配: {transfer_stats['matched']}, "
          f"适配: {transfer_stats['adapted']}, "
          f"跳过: {transfer_stats['skipped']}")
    
    return transfer_stats


def main():
    """
    示例：创建PPO并加载预训练权重
    """
    print("=" * 60)
    print("使用v4预训练LSTM权重初始化PPO")
    print("=" * 60)
    
    # 1. 创建PPO
    print("\n1. 创建PPO agent...")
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
    print("   ✓ PPO创建完成")
    
    # 2. 加载预训练权重
    print("\n2. 加载预训练权重...")
    checkpoint_path = './saved_models/routing_predictor_v4/best_model.pth'
    
    try:
        transfer_stats = load_pretrained_weights_to_ppo(
            ppo,
            checkpoint_path=checkpoint_path,
            device=configs.device
        )
    except Exception as e:
        print(f"   ✗ 权重加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 3. 移动到设备
    print("\n3. 移动模型到设备...")
    device = torch.device(configs.device if torch.cuda.is_available() else 'cpu')
    ppo.expert_policy = ppo.expert_policy.to(device)
    ppo.old_expert_policy = ppo.old_expert_policy.to(device)
    ppo.gpu_policy = ppo.gpu_policy.to(device)
    ppo.old_gpu_policy = ppo.old_gpu_policy.to(device)
    ppo.expert_critic = ppo.expert_critic.to(device)
    ppo.gpu_critic = ppo.gpu_critic.to(device)
    print(f"   ✓ 模型已移动到: {device}")
    
    print("\n" + "=" * 60)
    print("准备完成！可以开始RL训练了")
    print("=" * 60)
    
    return ppo


if __name__ == '__main__':
    ppo = main()

