#!/usr/bin/env python3
"""
LSTM预测器性能分析脚本

分析训练好的预测器性能，并生成详细的可视化报告
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch
import torch.nn as nn

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 直接定义模型类，避免导入fmoe包导致的问题
import torch.nn as nn

class RoutingPredictor(nn.Module):
    """LSTM路由预测器（独立定义，避免导入问题）"""
    def __init__(self, input_size, hidden_size=64, num_layers=3, pred_len=5,
                 dropout=0.1, use_bidirectional=False, output_dim=None):
        super(RoutingPredictor, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pred_len = pred_len
        self.output_dim = output_dim if output_dim is not None else input_size
        self.use_bidirectional = use_bidirectional
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=use_bidirectional
        )
        
        lstm_output_dim = hidden_size * (2 if use_bidirectional else 1)
        self.fc = nn.Linear(lstm_output_dim, self.output_dim * pred_len)
        
        nn.init.xavier_uniform_(self.fc.weight)
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)
    
    def forward(self, x, hidden_state=None):
        batch_size = x.size(0)
        lstm_out, hidden_state = self.lstm(x, hidden_state)
        final_hidden = lstm_out[:, -1, :]
        pred_flat = self.fc(final_hidden)
        output = pred_flat.view(batch_size, self.pred_len, self.output_dim)
        return output, hidden_state
    
    def get_lstm_state_dict(self):
        return self.lstm.state_dict()

# 导入数据加载器（这部分应该没问题）
try:
    from fmoe.data.routing_data_loader import create_data_loaders
except ImportError:
    # 如果导入失败，需要手动实现或使用其他方式
    print("警告: 无法导入数据加载器，请确保环境正确配置")
    sys.exit(1)


def calculate_prediction_metrics(y_true, y_pred):
    """计算预测指标"""
    mse = nn.MSELoss()(torch.tensor(y_pred), torch.tensor(y_true)).item()
    mae = nn.L1Loss()(torch.tensor(y_pred), torch.tensor(y_true)).item()
    
    # 计算每个时间步的误差
    step_errors = []
    for t in range(y_true.shape[0]):
        step_mse = np.mean((y_true[t] - y_pred[t]) ** 2)
        step_mae = np.mean(np.abs(y_true[t] - y_pred[t]))
        step_errors.append({'mse': step_mse, 'mae': step_mae})
    
    return {
        'mse': mse,
        'mae': mae,
        'rmse': np.sqrt(mse),
        'step_errors': step_errors
    }


def visualize_long_sequence_predictions(
    model, 
    val_loader, 
    device, 
    output_dir,
    seq_len=10,
    pred_len=5,
    num_samples=3,
    max_visualize_steps=50
):
    """
    在更长序列上可视化预测效果
    
    Args:
        model: 训练好的模型
        val_loader: 验证数据加载器
        device: 设备
        output_dir: 输出目录
        seq_len: 输入序列长度
        pred_len: 预测序列长度
        num_samples: 可视化的样本数量
        max_visualize_steps: 最多可视化的步数（通过滚动预测）
    """
    model.eval()
    
    # 获取验证样本（需要更长的序列）
    full_sequence = None
    trajectory = None
    
    with torch.no_grad():
        # 获取一个完整的轨迹（需要从dataset直接获取）
        # 暂时使用现有的loader，但会做滚动预测
        for x, y in val_loader:
            # 取第一个样本
            sample_x = x[0:1].to(device)  # [1, seq_len, feature_dim]
            sample_y = y[0:1].to(device)  # [1, pred_len, feature_dim]
            
            # 拼接输入和目标作为完整序列
            full_seq = torch.cat([sample_x, sample_y], dim=1)  # [1, seq_len+pred_len, feature_dim]
            full_sequence = full_seq.cpu().numpy()[0]  # [seq_len+pred_len, feature_dim]
            trajectory = full_sequence.copy()
            break
    
    if full_sequence is None:
        print("警告: 无法获取验证样本")
        return
    
    # 滚动预测：使用模型进行多步预测
    all_predictions = []
    all_ground_truth = []
    all_inputs = []
    
    current_input = torch.tensor(full_sequence[:seq_len]).unsqueeze(0).to(device)  # [1, seq_len, feature_dim]
    
    # 进行滚动预测（最多max_visualize_steps步）
    total_steps = min(max_visualize_steps, len(full_sequence) - seq_len)
    
    for step in range(0, total_steps, pred_len):
        # 预测未来pred_len步
        pred, _ = model(current_input)
        pred_np = pred[0].cpu().numpy()  # [pred_len, feature_dim]
        
        all_predictions.append(pred_np)
        all_inputs.append(current_input[0].cpu().numpy())
        
        # 获取真实值
        end_idx = min(step + seq_len + pred_len, len(full_sequence))
        if step + seq_len < len(full_sequence):
            true_future = full_sequence[step + seq_len:end_idx]
            # 填充到pred_len长度
            if len(true_future) < pred_len:
                padding = np.zeros((pred_len - len(true_future), true_future.shape[1]))
                true_future = np.vstack([true_future, padding])
            all_ground_truth.append(true_future[:pred_len])
        
        # 更新输入：使用预测结果（或真实值，取决于模式）
        # 这里使用真实值来更新，以便更好地展示长期预测能力
        if step + seq_len + pred_len < len(full_sequence):
            next_input = full_sequence[step + pred_len:step + seq_len + pred_len]
            current_input = torch.tensor(next_input).unsqueeze(0).to(device)
        else:
            break
    
    # 转换为numpy数组
    all_predictions = np.concatenate(all_predictions, axis=0)  # [total_pred_steps, feature_dim]
    all_ground_truth = np.concatenate(all_ground_truth, axis=0)  # [total_pred_steps, feature_dim]
    
    # 选择关键维度进行可视化（例如：主要的路由维度）
    feature_dim = full_sequence.shape[1]
    
    # 可视化多个特征维度
    num_dims_to_plot = min(6, feature_dim)  # 最多显示6个维度
    dims_to_plot = np.linspace(0, feature_dim - 1, num_dims_to_plot, dtype=int)
    
    fig, axes = plt.subplots(num_dims_to_plot, 1, figsize=(16, 3 * num_dims_to_plot))
    if num_dims_to_plot == 1:
        axes = [axes]
    
    # 时间轴
    input_time = np.arange(seq_len)
    pred_time = np.arange(seq_len, seq_len + len(all_predictions))
    
    for idx, dim in enumerate(dims_to_plot):
        ax = axes[idx]
        
        # 绘制输入序列
        ax.plot(input_time, full_sequence[:seq_len, dim], 'b-', label='历史输入', linewidth=2, marker='o', markersize=3)
        
        # 绘制真实序列
        full_time = np.arange(len(full_sequence))
        ax.plot(full_time, full_sequence[:, dim], 'g-', label='真实序列', linewidth=1.5, alpha=0.6)
        
        # 绘制预测序列
        ax.plot(pred_time, all_predictions[:, dim], 'r--', label='滚动预测', linewidth=2, marker='x', markersize=4)
        
        # 计算误差区域
        pred_end = min(len(all_ground_truth), len(all_predictions))
        if pred_end > 0:
            errors = np.abs(all_ground_truth[:pred_end, dim] - all_predictions[:pred_end, dim])
            ax.fill_between(pred_time[:pred_end], 
                           all_ground_truth[:pred_end, dim] - errors,
                           all_ground_truth[:pred_end, dim] + errors,
                           alpha=0.2, color='red', label='误差区域')
        
        ax.axvline(x=seq_len - 0.5, color='gray', linestyle='--', alpha=0.5, label='预测起点')
        ax.set_xlabel('时间步')
        ax.set_ylabel(f'特征维度 {dim}')
        ax.set_title(f'维度 {dim}: 滚动预测效果（共{len(all_predictions)}步）')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'long_sequence_prediction.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存长序列预测可视化: {output_dir / 'long_sequence_prediction.png'}")


def visualize_detailed_predictions(
    model,
    val_loader,
    device,
    output_dir,
    num_samples=5
):
    """
    详细的可视化：展示更多信息和指标
    """
    model.eval()
    
    sample_x, sample_y = None, None
    sample_pred = None
    
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)
            
            pred, _ = model(x)
            
            batch_size = min(x.size(0), num_samples)
            sample_x = x[:batch_size].cpu().numpy()
            sample_y = y[:batch_size].cpu().numpy()
            sample_pred = pred[:batch_size].cpu().numpy()
            break
    
    if sample_x is None:
        print("警告: 无法获取验证样本")
        return
    
    # 计算每个样本的指标
    metrics_list = []
    for i in range(len(sample_x)):
        metrics = calculate_prediction_metrics(sample_y[i], sample_pred[i])
        metrics_list.append(metrics)
    
    # 创建详细可视化
    fig = plt.figure(figsize=(16, 4 * num_samples))
    gs = fig.add_gridspec(num_samples, 3, hspace=0.3, wspace=0.3)
    
    for i in range(num_samples):
        seq_len = sample_x[i].shape[0]
        pred_len = sample_y[i].shape[0]
        
        # 子图1: 时间序列对比（前几个维度）
        ax1 = fig.add_subplot(gs[i, 0])
        max_dims = min(5, sample_x[i].shape[1])
        
        x_hist = np.arange(seq_len)
        x_pred = np.arange(seq_len, seq_len + pred_len)
        
        hist_mean = sample_x[i][:, :max_dims].mean(axis=1)
        true_mean = sample_y[i][:, :max_dims].mean(axis=1)
        pred_mean = sample_pred[i][:, :max_dims].mean(axis=1)
        
        ax1.plot(x_hist, hist_mean, 'b-', label='历史', linewidth=2, marker='o', markersize=4)
        ax1.plot(x_pred, true_mean, 'g-', label='真实', linewidth=2, marker='s', markersize=5)
        ax1.plot(x_pred, pred_mean, 'r--', label='预测', linewidth=2, marker='x', markersize=6)
        ax1.axvline(x=seq_len - 0.5, color='gray', linestyle='--', alpha=0.5)
        ax1.set_xlabel('时间步')
        ax1.set_ylabel('特征值（均值）')
        ax1.set_title(f'样本 {i+1}: 序列对比')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 子图2: 误差随时间步的变化
        ax2 = fig.add_subplot(gs[i, 1])
        step_errors = metrics_list[i]['step_errors']
        step_mae = [e['mae'] for e in step_errors]
        step_mse = [e['mse'] for e in step_errors]
        
        ax2.plot(range(1, pred_len + 1), step_mae, 'r-o', label='MAE', linewidth=2)
        ax2_twin = ax2.twinx()
        ax2_twin.plot(range(1, pred_len + 1), step_mse, 'b-s', label='MSE', linewidth=2)
        ax2.set_xlabel('预测步数')
        ax2.set_ylabel('MAE', color='r')
        ax2_twin.set_ylabel('MSE', color='b')
        ax2.set_title(f'样本 {i+1}: 误差分析')
        ax2.tick_params(axis='y', labelcolor='r')
        ax2_twin.tick_params(axis='y', labelcolor='b')
        ax2.grid(True, alpha=0.3)
        
        # 子图3: 误差分布
        ax3 = fig.add_subplot(gs[i, 2])
        errors = np.abs(sample_y[i] - sample_pred[i]).flatten()
        ax3.hist(errors, bins=30, alpha=0.7, color='purple', edgecolor='black')
        ax3.axvline(np.mean(errors), color='r', linestyle='--', linewidth=2, label=f'均值: {np.mean(errors):.6f}')
        ax3.axvline(np.median(errors), color='g', linestyle='--', linewidth=2, label=f'中位数: {np.median(errors):.6f}')
        ax3.set_xlabel('绝对误差')
        ax3.set_ylabel('频数')
        ax3.set_title(f'样本 {i+1}: 误差分布\nMSE={metrics_list[i]["mse"]:.6f}, MAE={metrics_list[i]["mae"]:.6f}')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'detailed_prediction_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存详细预测分析: {output_dir / 'detailed_prediction_analysis.png'}")
    
    # 打印统计信息
    print("\n" + "="*60)
    print("预测性能统计")
    print("="*60)
    avg_mse = np.mean([m['mse'] for m in metrics_list])
    avg_mae = np.mean([m['mae'] for m in metrics_list])
    avg_rmse = np.mean([m['rmse'] for m in metrics_list])
    print(f"平均MSE: {avg_mse:.8f}")
    print(f"平均MAE: {avg_mae:.8f}")
    print(f"平均RMSE: {avg_rmse:.8f}")
    print(f"\n各样本指标:")
    for i, metrics in enumerate(metrics_list):
        print(f"  样本 {i+1}: MSE={metrics['mse']:.8f}, MAE={metrics['mae']:.8f}, RMSE={metrics['rmse']:.8f}")


def analyze_model_performance(checkpoint_path, output_dir):
    """分析模型性能"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    print("="*60)
    print("模型性能分析")
    print("="*60)
    
    if 'train_losses' in checkpoint and 'val_losses' in checkpoint:
        train_losses = checkpoint['train_losses']
        val_losses = checkpoint['val_losses']
        
        print(f"\n训练损失:")
        print(f"  初始: {train_losses[0]:.8f}")
        print(f"  最终: {train_losses[-1]:.8f}")
        print(f"  降低: {(train_losses[0] - train_losses[-1]) / train_losses[0] * 100:.2f}%")
        
        print(f"\n验证损失:")
        print(f"  初始: {val_losses[0]:.8f}")
        print(f"  最终: {val_losses[-1]:.8f}")
        print(f"  最低: {min(val_losses):.8f} (Epoch {val_losses.index(min(val_losses))+1})")
        print(f"  降低: {(val_losses[0] - val_losses[-1]) / val_losses[0] * 100:.2f}%")
        
        # 分析训练趋势
        if len(train_losses) >= 10:
            recent_train = np.mean(train_losses[-10:])
            early_train = np.mean(train_losses[:10])
            recent_val = np.mean(val_losses[-10:])
            early_val = np.mean(val_losses[:10])
            
            print(f"\n训练趋势分析:")
            print(f"  前10轮平均训练损失: {early_train:.8f}")
            print(f"  后10轮平均训练损失: {recent_train:.8f}")
            print(f"  前10轮平均验证损失: {early_val:.8f}")
            print(f"  后10轮平均验证损失: {recent_val:.8f}")
            
            train_improve = (early_train - recent_train) / early_train * 100
            val_improve = (early_val - recent_val) / early_val * 100
            
            print(f"  训练损失改善: {train_improve:.2f}%")
            print(f"  验证损失改善: {val_improve:.2f}%")
            
            # 检查是否过拟合
            final_gap = val_losses[-1] - train_losses[-1]
            if final_gap > train_losses[-1] * 0.1:
                print(f"\n⚠ 警告: 可能存在过拟合 (验证损失比训练损失高 {final_gap:.8f})")
            elif abs(final_gap) < 0.00001:
                print(f"\n✓ 训练和验证损失非常接近，模型拟合良好")
            else:
                print(f"\n✓ 训练状态正常")
        
        # 检查损失是否还在下降
        if len(train_losses) >= 5:
            recent_trend = np.mean(np.diff(train_losses[-5:]))
            if recent_trend > 0:
                print(f"\n⚠ 警告: 最近5轮训练损失有上升趋势，可能已过拟合或需要调整学习率")
            elif abs(recent_trend) < 1e-8:
                print(f"\n⚠ 警告: 训练损失已趋于稳定，可能已收敛或需要更多训练")
            else:
                print(f"\n✓ 训练损失仍在下降中")


def main():
    parser = argparse.ArgumentParser(description='分析LSTM预测器性能')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型checkpoint路径（如: saved_models/routing_predictor/best_model.pth）')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='数据目录')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录（默认：checkpoint所在目录）')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='设备')
    parser.add_argument('--seq_len', type=int, default=10,
                       help='输入序列长度')
    parser.add_argument('--pred_len', type=int, default=5,
                       help='预测序列长度')
    parser.add_argument('--feature_mode', type=str, default='flatten',
                       choices=['flatten', 'expert'])
    
    args = parser.parse_args()
    
    # 确定输出目录
    checkpoint_path = Path(args.checkpoint)
    if args.output_dir is None:
        output_dir = checkpoint_path.parent
    else:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 分析模型性能
    analyze_model_performance(checkpoint_path, output_dir)
    
    # 加载模型和数据
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_args = checkpoint.get('args', {})
    
    # 创建数据加载器
    print(f"\n加载数据从: {args.data_dir}")
    _, val_loader = create_data_loaders(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        feature_mode=args.feature_mode,
        normalize=True,
        batch_size=32,
        num_workers=2
    )
    
    # 获取特征维度
    sample_x, sample_y = next(iter(val_loader))
    input_size = sample_x.size(-1)
    output_size = sample_y.size(-1)
    
    # 创建模型
    model = RoutingPredictor(
        input_size=input_size,
        hidden_size=model_args.get('hidden_size', 64),
        num_layers=model_args.get('num_layers', 3),
        pred_len=args.pred_len,
        dropout=model_args.get('dropout', 0.1),
        use_bidirectional=model_args.get('use_bidirectional', False),
        output_dim=output_size
    ).to(device)
    
    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ 模型加载完成")
    
    # 生成可视化
    print(f"\n生成可视化...")
    visualize_detailed_predictions(model, val_loader, device, output_dir, num_samples=5)
    visualize_long_sequence_predictions(
        model, val_loader, device, output_dir,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        num_samples=3,
        max_visualize_steps=50
    )
    
    print(f"\n{'='*60}")
    print("分析完成！")
    print(f"{'='*60}")
    print(f"生成的文件:")
    print(f"  - 详细预测分析: {output_dir / 'detailed_prediction_analysis.png'}")
    print(f"  - 长序列预测: {output_dir / 'long_sequence_prediction.png'}")


if __name__ == '__main__':
    main()

