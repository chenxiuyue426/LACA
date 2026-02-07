#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
绘制所提出方法的收敛曲线（Convergence Curve of the Proposed Approach）
使用单回合累计奖励（Cumulative Reward per Episode）
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# 设置学术绘图风格：纯白色背景，简洁样式
plt.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['savefig.facecolor'] = 'white'
plt.rcParams['savefig.edgecolor'] = 'white'
plt.style.use('default')

def plot_convergence_curve_multi_layer(base_dir, output_path='convergence_curve.png'):
    """
    绘制多层的收敛曲线 - 合并所有layer的训练数据
    
    Args:
        base_dir: 包含layer_00到layer_11的目录路径
        output_path: 输出图片路径
    """
    import os
    
    # 读取所有layer的数据（layer_00到layer_11）
    all_episode_rewards = []
    cumulative_steps = 0
    layer_boundaries = [0]  # 记录每个layer的起始步数
    
    for layer_idx in range(12):  # layer_00 到 layer_11
        layer_dir = os.path.join(base_dir, f'layer_{layer_idx:02d}', 'training_metrics', 'training_metrics.csv')
        
        if not os.path.exists(layer_dir):
            print(f"警告: 文件不存在，跳过: {layer_dir}")
            continue
        
        # 读取该layer的数据
        df = pd.read_csv(layer_dir)
        
        # 按batch_idx分组，计算每个batch（回合）的平均奖励（不再使用累计）
        episode_rewards = df.groupby('batch_idx')['reward_mean'].mean().reset_index()
        episode_rewards.columns = ['episode', 'average_reward']
        
        # 计算该layer的步数
        layer_steps = len(df)
        
        # 为每个episode计算累计步数
        # 每个episode包含多个iteration，需要累加
        episode_steps = []
        current_step = cumulative_steps
        
        for batch_idx in episode_rewards['episode'].values:
            batch_data = df[df['batch_idx'] == batch_idx]
            num_iterations = len(batch_data)
            # 每个iteration算一步
            episode_steps.append(current_step)
            current_step += num_iterations
        
        episode_rewards['steps'] = episode_steps
        episode_rewards['layer'] = layer_idx
        
        all_episode_rewards.append(episode_rewards)
        layer_boundaries.append(cumulative_steps)  # 记录当前layer的起始步数
        cumulative_steps = current_step
        
        print(f"Layer {layer_idx:02d}: {len(episode_rewards)} episodes, {layer_steps} steps")
    
    # 合并所有layer的数据
    if not all_episode_rewards:
        print("错误: 没有找到任何训练数据")
        return None
    
    combined_data = pd.concat(all_episode_rewards, ignore_index=True)
    
    # 按steps排序
    combined_data = combined_data.sort_values('steps').reset_index(drop=True)
    
    # 提取数据
    steps = combined_data['steps'].values
    returns = combined_data['average_reward'].values  # 使用平均reward，不再是累计
    
    # 计算总步数和episode数
    total_steps = steps[-1] if len(steps) > 0 else 0
    num_episodes = len(returns)
    
    # 根据训练规模选择合适的滑动窗口大小
    # 参考：Atari (100-500 episodes), Mujoco (10-20 episodes), 大规模训练按 steps
    if total_steps > 100000:  # 大规模训练：按 steps 做窗口
        # 使用总步数的 1-5% 作为窗口
        window_steps = max(100, int(total_steps * 0.01))
        # 将 steps 窗口转换为 episode 窗口（近似）
        avg_steps_per_episode = total_steps / num_episodes if num_episodes > 0 else 1
        window_size = max(1, int(window_steps / avg_steps_per_episode))
    elif num_episodes > 500:  # Atari 规模：100-500 episodes
        window_size = min(500, max(100, int(num_episodes * 0.2)))
    elif num_episodes > 100:  # 中等规模：类似 Atari 但更小
        window_size = min(100, max(20, int(num_episodes * 0.15)))
    else:  # Mujoco 规模：10-20 episodes
        window_size = min(20, max(10, int(num_episodes * 0.2)))
    
    # 确保窗口大小不超过数据长度的一半，且至少为1
    window_size = max(1, min(window_size, num_episodes // 2))
    
    print(f"滑动窗口设置: {window_size} episodes (总episodes: {num_episodes}, 总steps: {total_steps})")
    
    # 使用滑动平均平滑曲线
    returns_smooth = pd.Series(returns).rolling(window=window_size, center=True).mean().values
    
    # 处理边界NaN值：使用前向填充和后向填充
    first_valid_idx = 0
    while first_valid_idx < len(returns_smooth) and np.isnan(returns_smooth[first_valid_idx]):
        first_valid_idx += 1
    if first_valid_idx > 0:
        returns_smooth[:first_valid_idx] = returns_smooth[first_valid_idx]
    
    last_valid_idx = len(returns_smooth) - 1
    while last_valid_idx >= 0 and np.isnan(returns_smooth[last_valid_idx]):
        last_valid_idx -= 1
    if last_valid_idx < len(returns_smooth) - 1:
        returns_smooth[last_valid_idx+1:] = returns_smooth[last_valid_idx]
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    # 绘制原始数据（用户指定样式）
    ax.plot(steps, returns, alpha=0.25, linewidth=1, label="Raw Return", color='#0868A6', zorder=1)
    
    # 绘制平滑数据（用户指定样式）
    ax.plot(steps, returns_smooth, linewidth=2, label="Smoothed Return", color='#0868A6', zorder=3)
    
    # 可选：添加layer分界线（帮助理解训练阶段，但不要太明显）
    # 只在layer边界处添加淡色虚线
    for i, boundary in enumerate(layer_boundaries[1:], 1):  # 跳过第一个（0）
        if boundary < steps[-1]:  # 确保边界在数据范围内
            ax.axvline(x=boundary, color='gray', linestyle='--', alpha=0.2, linewidth=0.5, zorder=0)
    
    # 设置标签和标题
    ax.set_xlabel('Update Step', fontsize=18, fontweight='bold', color='black', labelpad=12)
    ax.set_ylabel('Reward', fontsize=18, fontweight='bold', color='black', labelpad=12)
    ax.set_title('PPO Training Convergence Curve (All Layers)', 
                fontsize=20, fontweight='bold', color='black', pad=20)
    
    # 设置坐标轴样式
    ax.tick_params(axis='both', colors='black', labelsize=14)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.6, color='gray', zorder=1)
    ax.set_axisbelow(True)
    
    # 坐标轴边框
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.0)
    
    # 添加图例
    ax.legend(loc='best', fontsize=14, framealpha=0.8, 
             edgecolor='gray', facecolor='white', frameon=True)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片（学术标准：300 DPI，纯白色背景）
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='white', 
                pad_inches=0.1)
    print(f"收敛曲线已保存至: {output_path}")
    
    # 显示统计信息
    print(f"\n训练统计信息:")
    print(f"  总训练回合数 (Episodes): {num_episodes}")
    print(f"  总训练步数 (Update Steps): {total_steps}")
    print(f"  Reward - 初始值: {returns[0]:.4f}, 最终值: {returns[-1]:.4f}")
    print(f"  Reward - 最大值: {np.max(returns):.4f}, 最小值: {np.min(returns):.4f}")
    print(f"  Reward - 平均值: {np.mean(returns):.4f} ± {np.std(returns):.4f}")
    print(f"  滑动窗口大小: {window_size} episodes")
    
    return fig

if __name__ == '__main__':
    import sys
    import os
    
    # 默认路径
    default_base_dir = '/root/workspace/fastmoe-RLopt/saved_finetune'
    default_output_path = '/root/workspace/fastmoe-RLopt/saved_finetune/training_metrics/convergence_curve.png'
    
    # 从命令行参数获取路径（如果提供）
    if len(sys.argv) > 1:
        base_dir = sys.argv[1]
    else:
        base_dir = default_base_dir
    
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    else:
        output_path = default_output_path
    
    # 检查目录是否存在
    if not os.path.exists(base_dir):
        print(f"错误: 目录不存在: {base_dir}")
        sys.exit(1)
    
    # 绘制多层的收敛曲线
    plot_convergence_curve_multi_layer(base_dir, output_path)

