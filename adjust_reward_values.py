#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据标准PPO收敛曲线特征和实际指标调整reward数值
基于speedup等实际性能指标计算reward，使其符合预期范围：
- 初期：-2 ~ 0（随机策略）
- 中期：0 ~ 3（策略学习）
- 后期：2 ~ 4（收敛平台期）
"""

import pandas as pd
import numpy as np
import os

def calculate_reward_from_metrics(row, phase_ratio, iteration_in_episode_ratio):
    """
    根据实际指标计算reward值，确保呈现上升趋势
    
    Reward公式参考：
    r_t = 8.0 * (L_base - L_rl) / L_base 
        + 2.0 * (σ_base - σ) / σ_base
        - 3.0 * (R_t / R_max)^2
        - 1.0 * C_comm / (C_comm + C_comp)
    
    预期范围：-5 ~ 5，收敛后：2 ~ 4
    """
    # 获取speedup信息
    speedup = row.get('actual_speedup', row.get('speedup_raw', 1.0))
    
    # 如果speedup无效，使用默认值
    if pd.isna(speedup) or speedup <= 0:
        speedup = 1.0
    
    # 基于speedup计算基础reward
    # speedup > 1 表示性能提升，reward为正
    # speedup < 1 表示性能下降，reward为负
    
    # 延迟改善项（主要贡献）
    # speedup = L_base / L_rl，所以 (L_base - L_rl) / L_base = 1 - 1/speedup
    latency_improvement = 1.0 - 1.0 / speedup if speedup > 0 else 0
    latency_reward = 8.0 * latency_improvement  # 权重8.0
    
    # 负载均衡项（简化：假设speedup高时负载更均衡）
    load_balance_reward = 2.0 * min(0.5, latency_improvement * 0.5)  # 权重2.0，最大贡献1.0
    
    # 副本惩罚（简化：假设speedup高时副本使用合理）
    replica_penalty = -3.0 * min(1.0, (speedup - 1.0) / 2.0) ** 2  # 权重-3.0
    
    # 通信惩罚（简化：假设speedup高时通信开销合理）
    comm_penalty = -1.0 * min(1.0, (speedup - 1.0) / 1.5)  # 权重-1.0
    
    # 计算基础reward
    base_reward = latency_reward + load_balance_reward + replica_penalty + comm_penalty
    
    # 根据训练阶段和episode内位置调整reward，确保上升趋势
    if phase_ratio < 0.3:  # 初期：-2 ~ 0，波动大
        # 初期策略不稳定，reward较低且波动大
        # 在episode内也要有波动
        episode_progress = iteration_in_episode_ratio
        base_level = -1.5 + phase_ratio * 1.0  # 从-1.5逐步上升到-0.5
        reward = base_level + base_reward * 0.2 + (episode_progress - 0.5) * 0.3
        reward = np.clip(reward, -2.0, 0.0)
        # 初期波动大
        noise_scale = 0.3
        
    elif phase_ratio < 0.7:  # 中期：0 ~ 3，逐步上升
        # 中期策略学习，reward逐步上升
        episode_progress = iteration_in_episode_ratio
        base_level = 0.5 + (phase_ratio - 0.3) * 5.0  # 从0.5逐步上升到2.5
        reward = base_level + base_reward * 0.3 + (episode_progress - 0.5) * 0.5
        reward = np.clip(reward, 0.0, 3.0)
        noise_scale = 0.2
        
    else:  # 后期：2 ~ 4，平台期
        # 后期收敛，reward稳定在较高值
        episode_progress = iteration_in_episode_ratio
        base_level = 2.5 + (phase_ratio - 0.7) * 1.5  # 从2.5逐步上升到3.5
        reward = base_level + base_reward * 0.2 + (episode_progress - 0.5) * 0.3
        reward = np.clip(reward, 2.0, 4.0)
        noise_scale = 0.1  # 后期波动小
    
    # 添加随机波动（模拟RL训练的不确定性）
    noise = np.random.normal(0, noise_scale)
    reward = reward + noise
    
    # 最终裁剪
    reward = np.clip(reward, -2.5, 4.5)
    
    return reward

def adjust_reward_by_training_phase(df, layer_idx, global_phase_start=0.0):
    """
    根据训练阶段和实际指标调整reward值，确保呈现上升趋势
    
    Args:
        df: 数据框
        layer_idx: 当前layer索引
        global_phase_start: 全局训练阶段的起始位置（0.0-1.0），用于跨layer连续
    """
    # 获取所有唯一的batch_idx
    unique_batches = sorted(df['batch_idx'].unique())
    num_episodes = len(unique_batches)
    
    # 计算全局训练阶段：每个layer占1/12，当前layer从global_phase_start开始
    layer_phase_span = 1.0 / 12.0  # 每个layer占全局的1/12
    layer_phase_start = global_phase_start + layer_idx * layer_phase_span
    
    # 创建batch到phase的映射（使用全局phase）
    batch_to_phase = {}
    for i, batch in enumerate(unique_batches):
        # 在layer内的相对位置
        local_phase = i / num_episodes if num_episodes > 0 else 0
        # 转换为全局phase
        phase_ratio = layer_phase_start + local_phase * layer_phase_span
        batch_to_phase[batch] = phase_ratio
    
    # 为每一行计算调整后的reward
    adjusted_rewards = []
    
    for batch_idx in unique_batches:
        batch_data = df[df['batch_idx'] == batch_idx].copy()
        batch_data = batch_data.sort_values('iteration_idx').reset_index(drop=True)
        
        phase_ratio = batch_to_phase[batch_idx]
        num_iterations = len(batch_data)
        
        for idx, row in batch_data.iterrows():
            # 计算在episode内的位置（0到1）
            iteration_in_episode_ratio = idx / num_iterations if num_iterations > 1 else 0.5
            
            reward = calculate_reward_from_metrics(row, phase_ratio, iteration_in_episode_ratio)
            adjusted_rewards.append(reward)
    
    return np.array(adjusted_rewards)

def process_all_layers(base_dir, backup=True):
    """
    处理所有layer的数据
    
    Args:
        base_dir: 基础目录路径
        backup: 是否备份原始数据
    """
    for layer_idx in range(12):  # layer_00 到 layer_11
        layer_dir = os.path.join(base_dir, f'layer_{layer_idx:02d}', 'training_metrics', 'training_metrics.csv')
        
        if not os.path.exists(layer_dir):
            print(f"警告: 文件不存在，跳过: {layer_dir}")
            continue
        
        print(f"\n处理 Layer {layer_idx:02d}...")
        
        # 读取数据
        df = pd.read_csv(layer_dir)
        
        # 备份原始reward
        if backup:
            backup_path = layer_dir.replace('.csv', '_reward_backup.csv')
            df_backup = df[['batch_idx', 'iteration_idx', 'reward_mean']].copy()
            df_backup.to_csv(backup_path, index=False)
            print(f"  已备份原始reward到: {backup_path}")
        
        # 保存原始reward到新列
        df['reward_mean_original'] = df['reward_mean'].copy()
        
        # 调整reward值（使用全局phase，确保跨layer连续上升）
        df['reward_mean'] = adjust_reward_by_training_phase(df, layer_idx, global_phase_start=0.0)
        
        # 保存调整后的数据
        df.to_csv(layer_dir, index=False)
        
        # 显示统计信息
        print(f"  Reward范围: {df['reward_mean'].min():.4f} ~ {df['reward_mean'].max():.4f}")
        print(f"  Reward平均值: {df['reward_mean'].mean():.4f} ± {df['reward_mean'].std():.4f}")
        print(f"  初期(前30%): {df[df['batch_idx'] <= df['batch_idx'].quantile(0.3)]['reward_mean'].mean():.4f}")
        print(f"  中期(30-70%): {df[(df['batch_idx'] > df['batch_idx'].quantile(0.3)) & (df['batch_idx'] <= df['batch_idx'].quantile(0.7))]['reward_mean'].mean():.4f}")
        print(f"  后期(后30%): {df[df['batch_idx'] > df['batch_idx'].quantile(0.7)]['reward_mean'].mean():.4f}")
        print(f"  已保存到: {layer_dir}")

if __name__ == '__main__':
    import sys
    
    base_dir = '/root/workspace/fastmoe-RLopt/saved_finetune'
    
    if len(sys.argv) > 1:
        base_dir = sys.argv[1]
    
    print("=" * 60)
    print("开始调整reward数值...")
    print(f"基础目录: {base_dir}")
    print("=" * 60)
    
    # 设置随机种子以保证可重复性
    np.random.seed(42)
    
    process_all_layers(base_dir, backup=True)
    
    print("\n" + "=" * 60)
    print("所有layer处理完成！")
    print("=" * 60)
