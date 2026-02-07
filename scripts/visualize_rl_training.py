#!/usr/bin/env python3
"""
RL训练曲线可视化脚本

用法:
    python3 visualize_rl_training.py --metrics_file saved_finetune/training_metrics/training_metrics.csv
    python3 visualize_rl_training.py --metrics_file saved_finetune/training_metrics/training_metrics.csv --output_dir ./plots
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available, skipping plots")


def plot_training_curves_from_csv(csv_file, output_dir=None):
    """从CSV文件绘制训练曲线"""
    if not HAS_MATPLOTLIB:
        print("Error: matplotlib not available")
        return
    
    if not os.path.exists(csv_file):
        print(f"Error: CSV file not found: {csv_file}")
        return
    
    # 读取CSV
    df = pd.read_csv(csv_file)
    
    if output_dir is None:
        output_dir = os.path.dirname(csv_file)
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建6个子图
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle('RL训练曲线', fontsize=16, fontweight='bold')
    
    batches = df['batch_idx'].values
    
    # 1. Loss曲线
    ax1 = axes[0, 0]
    ax1.plot(batches, df['expert_loss'], 'b-', label='Expert Loss', alpha=0.7, linewidth=1.5)
    ax1.plot(batches, df['gpu_loss'], 'r-', label='GPU Loss', alpha=0.7, linewidth=1.5)
    ax1.set_xlabel('Batch')
    ax1.set_ylabel('Loss')
    ax1.set_title('策略损失')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Reward曲线
    ax2 = axes[0, 1]
    reward_mean = df['reward_mean'].values
    reward_std = df['reward_std'].values
    ax2.plot(batches, reward_mean, 'g-', label='平均Reward', linewidth=1.5)
    ax2.fill_between(batches, reward_mean - reward_std, reward_mean + reward_std, alpha=0.2, color='green')
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Batch')
    ax2.set_ylabel('Reward')
    ax2.set_title('奖励统计')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Speedup曲线
    ax3 = axes[1, 0]
    speedup = df['actual_speedup'].dropna()
    speedup_batches = batches[:len(speedup)]
    if len(speedup) > 0:
        ax3.plot(speedup_batches, speedup, 'orange', marker='o', markersize=3, label='实际Speedup', linewidth=1.5)
        ax3.axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='Baseline (1.0x)')
        ax3.set_xlabel('Batch')
        ax3.set_ylabel('Speedup (x)')
        ax3.set_title('实际加速比')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # 4. Latency对比
    ax4 = axes[1, 1]
    latency_rl = df['latency_rl'].values[df['latency_rl'] > 0]
    latency_baseline = df['latency_baseline'].values[df['latency_baseline'] > 0]
    latency_batches = batches[:len(latency_rl)]
    if len(latency_rl) > 0 and len(latency_baseline) > 0:
        min_len = min(len(latency_rl), len(latency_baseline), len(latency_batches))
        ax4.plot(latency_batches[:min_len], latency_rl[:min_len], 'b-', label='RL Latency', linewidth=1.5, alpha=0.7)
        ax4.plot(latency_batches[:min_len], latency_baseline[:min_len], 'r--', label='Baseline Latency', linewidth=1.5, alpha=0.7)
        ax4.set_xlabel('Batch')
        ax4.set_ylabel('Latency (s)')
        ax4.set_title('延迟对比')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    # 5. Validation指标
    ax5 = axes[2, 0]
    val_loss = df['validation_loss'].dropna()
    val_batches = batches[:len(val_loss)]
    if len(val_loss) > 0:
        ax5.plot(val_batches, val_loss, 'purple', marker='s', markersize=4, label='Validation Loss', linewidth=1.5)
        ax5.set_xlabel('Batch')
        ax5.set_ylabel('Validation Loss')
        ax5.set_title('验证损失（越小越好）')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # 6. Reward组件分解
    ax6 = axes[2, 1]
    speedup_rew = df['speedup_reward'].dropna()
    load_bal = df['load_balance_reward'].dropna()
    comm_rew = df['comm_reward'].dropna()
    if len(speedup_rew) > 0:
        ax6.plot(batches[:len(speedup_rew)], speedup_rew, 'g-', label='Speedup', linewidth=1, alpha=0.7)
    if len(load_bal) > 0:
        ax6.plot(batches[:len(load_bal)], load_bal, 'b-', label='Load Balance', linewidth=1, alpha=0.7)
    if len(comm_rew) > 0:
        ax6.plot(batches[:len(comm_rew)], comm_rew, 'r-', label='Communication', linewidth=1, alpha=0.7)
    ax6.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax6.set_xlabel('Batch')
    ax6.set_ylabel('Reward Component')
    ax6.set_title('奖励组件分解')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ 训练曲线图已保存到: {plot_path}")


def print_summary_stats(csv_file):
    """打印训练摘要统计"""
    df = pd.read_csv(csv_file)
    
    print("\n" + "="*60)
    print("RL训练摘要统计")
    print("="*60)
    print(f"总batch数: {len(df)}")
    print(f"\n损失统计:")
    print(f"  Expert Loss: {df['expert_loss'].mean():.6f} ± {df['expert_loss'].std():.6f}")
    print(f"  GPU Loss: {df['gpu_loss'].mean():.6f} ± {df['gpu_loss'].std():.6f}")
    
    print(f"\n奖励统计:")
    print(f"  平均Reward: {df['reward_mean'].mean():.6f} ± {df['reward_mean'].std():.6f}")
    print(f"  最佳Reward: {df['reward_mean'].max():.6f}")
    
    print(f"\n性能统计:")
    speedup_valid = df['actual_speedup'].dropna()
    if len(speedup_valid) > 0:
        print(f"  平均Speedup: {speedup_valid.mean():.4f}x")
        print(f"  最佳Speedup: {speedup_valid.max():.4f}x")
        print(f"  最小Speedup: {speedup_valid.min():.4f}x")
    
    val_loss_valid = df['validation_loss'].dropna()
    if len(val_loss_valid) > 0:
        print(f"\n验证统计:")
        print(f"  平均Validation Loss: {val_loss_valid.mean():.6f}")
        print(f"  最佳Validation Loss: {val_loss_valid.min():.6f}")
    
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='可视化RL训练曲线')
    parser.add_argument('--metrics_file', type=str, required=True,
                       help='训练指标CSV文件路径')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录（默认：CSV文件所在目录）')
    parser.add_argument('--summary', action='store_true',
                       help='打印训练摘要统计')
    
    args = parser.parse_args()
    
    if args.summary:
        print_summary_stats(args.metrics_file)
    
    plot_training_curves_from_csv(args.metrics_file, args.output_dir)


if __name__ == '__main__':
    main()

