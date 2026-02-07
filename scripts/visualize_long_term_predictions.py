#!/usr/bin/env python3
"""
长时间步预测可视化脚本

在较长的时间序列上使用滚动预测，可视化特定专家-GPU组合的token比例预测效果。
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 直接定义模型类，避免导入问题
class RoutingPredictor(nn.Module):
    """LSTM路由预测器"""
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
        
        # LayerNorm
        self.layer_norm = nn.LayerNorm(lstm_output_dim)
        
        nn.init.xavier_uniform_(self.fc.weight)
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)
    
    def forward(self, x, hidden_state=None):
        batch_size = x.size(0)
        lstm_out, hidden_state = self.lstm(x, hidden_state)
        final_hidden = lstm_out[:, -1, :]
        final_hidden = self.layer_norm(final_hidden)
        pred_flat = self.fc(final_hidden)
        output = pred_flat.view(batch_size, self.pred_len, self.output_dim)
        return output, hidden_state


def load_model(checkpoint_path, device, input_size=None):
    """加载训练好的模型"""
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        # 旧版本PyTorch不支持weights_only参数
        checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get('args', {})
    
    # 如果没有提供input_size，尝试从checkpoint中推断
    if input_size is None:
        # 检查模型state_dict中的fc层来确定输入维度
        if 'model_state_dict' in checkpoint:
            fc_weight = checkpoint['model_state_dict'].get('fc.weight', None)
            if fc_weight is not None:
                # fc层的输出是 output_dim * pred_len
                # 输入是 lstm_output_dim
                fc_out_dim = fc_weight.shape[0]
                pred_len = args.get('pred_len', 5)
                output_dim = fc_out_dim // pred_len
                # 如果有feature_mode信息，可以推断input_size
                # 否则假设output_dim = input_size
                input_size = output_dim
            else:
                input_size = 256  # 默认值：32*8
        else:
            input_size = 256
    
    model = RoutingPredictor(
        input_size=input_size,
        hidden_size=args.get('hidden_size', 128),
        num_layers=args.get('num_layers', 3),
        pred_len=args.get('pred_len', 5),
        dropout=args.get('dropout', 0.1),
        use_bidirectional=args.get('use_bidirectional', False),
        output_dim=input_size
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ 模型加载完成")
    print(f"  - input_size: {input_size}")
    print(f"  - hidden_size: {args.get('hidden_size', 128)}")
    print(f"  - num_layers: {args.get('num_layers', 3)}")
    print(f"  - seq_len: {args.get('seq_len', 20)}")
    print(f"  - pred_len: {args.get('pred_len', 5)}")
    
    return model, args, input_size


def load_trajectory_data(data_dir, seq_len=20, max_length=1500):
    """加载轨迹数据并提取长序列"""
    import glob
    import numpy as np
    
    # 直接加载轨迹文件
    traj_files = sorted(glob.glob(str(Path(data_dir) / "routing_data.traj_*.npz")))
    
    if len(traj_files) == 0:
        raise ValueError(f"在 {data_dir} 中没有找到轨迹文件")
    
    # 加载第一个轨迹文件
    data = np.load(traj_files[0], allow_pickle=True)
    trajectory = data['trajectory']  # [T, n_e, n_g]
    n_experts = trajectory.shape[1]
    n_gpus = trajectory.shape[2]
    
    # 处理特征：flatten并归一化
    T, n_e, n_g = trajectory.shape
    processed = trajectory.reshape(T, n_e * n_g).astype(np.float32)
    
    # 归一化：将token数量归一化为比例
    totals = processed.sum(axis=1, keepdims=True)
    totals = np.maximum(totals, 1e-6)
    processed = processed / totals
    
    # 限制长度
    max_length = min(max_length, len(processed))
    processed = processed[:max_length]
    
    print(f"✓ 加载轨迹数据")
    print(f"  - 轨迹文件: {Path(traj_files[0]).name}")
    print(f"  - 轨迹长度: {len(processed)} 步")
    print(f"  - 特征维度: {processed.shape[1]} (专家数×GPU数 = {n_experts}×{n_gpus})")
    print(f"  - 专家数: {n_experts}, GPU数: {n_gpus}")
    
    return processed, n_experts, n_gpus


def rolling_predict(model, sequence, seq_len, pred_len, device, step_size=1, reset_hidden_every=None):
    """
    滚动预测：在长序列上进行多步预测（改进版）
    
    Args:
        model: 训练好的模型
        sequence: 完整序列 [T, feature_dim]
        seq_len: 输入序列长度
        pred_len: 每次预测的步数
        device: 设备
        step_size: 每次向前移动的步数（默认1，实现密集预测）
        reset_hidden_every: 每N步重置hidden_state（避免长期依赖问题）
    
    Returns:
        predictions: 所有预测结果
        prediction_times: 每个预测对应的时间步
    """
    model.eval()
    total_steps = len(sequence)
    
    all_predictions = []
    prediction_times = []
    
    # 初始化：使用真实序列的初始窗口
    current_input = torch.tensor(sequence[:seq_len]).unsqueeze(0).to(device)
    hidden_state = None
    
    # 滑动窗口预测：每次预测pred_len步，然后向前移动step_size步
    with torch.no_grad():
        for start_idx in range(0, total_steps - seq_len - pred_len + 1, step_size):
            # 定期重置hidden_state（避免长期依赖导致的退化）
            if reset_hidden_every and start_idx > 0 and start_idx % reset_hidden_every == 0:
                hidden_state = None
                # 使用真实序列重新初始化输入窗口
                current_input = torch.tensor(sequence[start_idx:start_idx+seq_len]).unsqueeze(0).to(device)
            
            # 预测未来pred_len步
            pred, hidden_state = model(current_input, hidden_state)
            pred_np = pred[0].cpu().numpy()  # [pred_len, feature_dim]
            
            all_predictions.append(pred_np)
            prediction_times.append((start_idx + seq_len, start_idx + seq_len + pred_len))
            
            # 更新输入：使用真实序列向前滑动（teacher forcing）
            # 但只在有足够数据时使用真实值，否则用预测值填充
            next_start = start_idx + step_size
            if next_start + seq_len <= total_steps:
                # 使用真实序列更新
                next_end = next_start + seq_len
                new_input = torch.tensor(sequence[next_start:next_end]).unsqueeze(0).to(device)
            else:
                # 使用预测值填充
                remaining = total_steps - next_start
                if remaining > 0:
                    real_part = torch.tensor(sequence[next_start:]).to(device)  # [remaining, feature_dim]
                    pred_part = pred[0, :seq_len-remaining]  # [seq_len-remaining, feature_dim]
                    new_input = torch.cat([real_part, pred_part], dim=0).unsqueeze(0)  # [1, seq_len, feature_dim]
                else:
                    # 完全使用预测值
                    new_input = pred[0, :seq_len].unsqueeze(0)  # [1, seq_len, feature_dim]
            
            current_input = new_input
    
    return all_predictions, prediction_times


def extract_expert_gpu_features(sequence, n_experts, n_gpus, expert_idx, gpu_idx):
    """
    从展平的特征中提取特定专家-GPU组合的token比例
    
    Args:
        sequence: [T, feature_dim] 展平后的序列（feature_dim = n_experts * n_gpus）
        n_experts: 专家数量
        n_gpus: GPU数量
        expert_idx: 专家索引
        gpu_idx: GPU索引
    
    Returns:
        features: [T] 该专家-GPU组合的token比例
    """
    # flatten模式下的索引：feature_idx = expert_idx * n_gpus + gpu_idx
    feature_idx = expert_idx * n_gpus + gpu_idx
    return sequence[:, feature_idx]


def visualize_long_term_predictions(
    model,
    sequence,
    n_experts,
    n_gpus,
    seq_len,
    pred_len,
    device,
    output_path,
    experts=[0, 1, 2, 3],
    gpus=[0, 1],
    total_steps=1500
):
    """
    可视化长时间步预测结果
    
    Args:
        model: 训练好的模型
        sequence: 完整序列 [T, feature_dim]
        n_experts: 专家数量
        n_gpus: GPU数量
        seq_len: 输入序列长度
        pred_len: 预测步数
        device: 设备
        output_path: 输出路径
        experts: 要可视化的专家列表
        gpus: 要可视化的GPU列表
        total_steps: 要可视化的总步数
    """
    # 限制序列长度
    max_length = min(total_steps, len(sequence))
    sequence = sequence[:max_length]
    
    print(f"\n开始滚动预测（总长度: {max_length} 步）...")
    
    # 执行滚动预测：step_size=1实现密集预测，每100步重置hidden_state
    all_predictions, prediction_times = rolling_predict(
        model, sequence, seq_len, pred_len, device, 
        step_size=1,  # 每次移动1步，实现密集预测
        reset_hidden_every=100  # 每100步重置hidden_state，避免长期依赖问题
    )
    
    print(f"✓ 完成 {len(all_predictions)} 次预测")
    
    # 创建图形：2行4列（第一行GPU0，第二行GPU1；每列一个专家）
    fig, axes = plt.subplots(len(gpus), len(experts), figsize=(16, 8))
    if len(gpus) == 1:
        axes = axes.reshape(1, -1)
    if len(experts) == 1:
        axes = axes.reshape(-1, 1)
    
    time_steps = np.arange(max_length)
    
    for gpu_idx, gpu in enumerate(gpus):
        for exp_idx, expert in enumerate(experts):
            ax = axes[gpu_idx, exp_idx]
            
            # 提取真实值（该专家-GPU组合的token比例）
            true_values = extract_expert_gpu_features(sequence, n_experts, n_gpus, expert, gpu)
            
            # 绘制历史输入部分（蓝色，更粗）
            hist_end = seq_len
            ax.plot(time_steps[:hist_end], true_values[:hist_end], 'b-', 
                   label='历史输入', linewidth=2, alpha=0.9)
            
            # 绘制预测结果（拼接所有预测）
            all_pred_values = []
            all_pred_times = []
            all_true_future_times = []
            all_true_future_values = []
            
            for pred, (start_time, end_time) in zip(all_predictions, prediction_times):
                # 从预测中提取该专家-GPU的特征
                pred_feature = extract_expert_gpu_features(
                    pred.reshape(pred_len, -1), n_experts, n_gpus, expert, gpu
                )
                pred_times = np.arange(start_time, end_time)
                
                all_pred_values.extend(pred_feature)
                all_pred_times.extend(pred_times)
                
                # 收集真实未来值（用于对比）
                if end_time <= max_length:
                    future_times = np.arange(start_time, end_time)
                    future_values = true_values[start_time:end_time]
                    all_true_future_times.extend(future_times)
                    all_true_future_values.extend(future_values)
            
            if len(all_pred_values) > 0:
                # 绘制真实未来值（蓝色，用于对比）
                if len(all_true_future_times) > 0:
                    ax.plot(all_true_future_times, all_true_future_values, 'b-', 
                           label='真实未来', linewidth=1.5, alpha=0.7)
                
                # 绘制预测值（黄色）
                ax.plot(all_pred_times, all_pred_values, 'y-', 
                       label='预测值', linewidth=1.5, alpha=0.8, linestyle='--')
            
            # 标记预测起点
            ax.axvline(x=seq_len - 0.5, color='gray', linestyle='--', 
                      alpha=0.5, linewidth=1)
            
            ax.set_xlabel('时间步', fontsize=10)
            ax.set_ylabel('Token比例', fontsize=10)
            ax.set_title(f'专家{expert} @ GPU{gpu}', fontsize=11, fontweight='bold')
            ax.legend(loc='best', fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, max_length)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✓ 保存可视化结果: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='长时间步预测可视化')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型checkpoint路径')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='数据目录')
    parser.add_argument('--output_path', type=str, 
                       default='./long_term_prediction_visualization.png',
                       help='输出图像路径')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='设备')
    parser.add_argument('--seq_len', type=int, default=None,
                       help='输入序列长度（从checkpoint读取，如果未指定）')
    parser.add_argument('--pred_len', type=int, default=None,
                       help='预测步数（从checkpoint读取，如果未指定）')
    parser.add_argument('--total_steps', type=int, default=1500,
                       help='要可视化的总时间步数（默认：1500）')
    parser.add_argument('--experts', type=int, nargs='+', default=[0, 1, 2, 3],
                       help='要可视化的专家列表（默认：0,1,2,3）')
    parser.add_argument('--gpus', type=int, nargs='+', default=[0, 1],
                       help='要可视化的GPU列表（默认：0,1）')
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device.startswith('cuda') and torch.cuda.is_available():
        try:
            device_id = int(args.device.split(':')[1]) if ':' in args.device else 0
            if device_id >= torch.cuda.device_count():
                device = torch.device('cuda:0')
            else:
                device = torch.device(args.device)
        except:
            device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')
    
    print(f"使用设备: {device}")
    
    # 先加载轨迹数据以获取维度信息
    print(f"\n加载轨迹数据: {args.data_dir}")
    sequence, n_experts, n_gpus = load_trajectory_data(
        args.data_dir, seq_len=20, max_length=args.total_steps + 100  # 预留一些额外长度
    )
    input_size = sequence.shape[1]  # n_experts * n_gpus
    
    # 加载模型（使用正确的input_size）
    print(f"\n加载模型: {args.checkpoint}")
    model, model_args, model_input_size = load_model(args.checkpoint, device, input_size=input_size)
    
    # 确保模型输入维度匹配
    if model_input_size != input_size:
        print(f"警告: 模型输入维度 ({model_input_size}) 与数据维度 ({input_size}) 不匹配")
        print(f"尝试调整数据维度...")
        # 如果维度不匹配，可能需要重新创建模型
        raise ValueError(f"输入维度不匹配: 模型={model_input_size}, 数据={input_size}")
    
    seq_len = args.seq_len if args.seq_len is not None else model_args.get('seq_len', 20)
    pred_len = args.pred_len if args.pred_len is not None else model_args.get('pred_len', 5)
    
    # 检查专家和GPU索引是否有效
    max_expert = max(args.experts)
    max_gpu = max(args.gpus)
    if max_expert >= n_experts:
        print(f"警告: 最大专家索引 {max_expert} >= 专家数量 {n_experts}，调整专家列表")
        args.experts = [e for e in args.experts if e < n_experts][:4]
    if max_gpu >= n_gpus:
        print(f"警告: 最大GPU索引 {max_gpu} >= GPU数量 {n_gpus}，调整GPU列表")
        args.gpus = [g for g in args.gpus if g < n_gpus][:2]
    
    # 执行可视化
    print(f"\n开始可视化...")
    visualize_long_term_predictions(
        model=model,
        sequence=sequence,
        n_experts=n_experts,
        n_gpus=n_gpus,
        seq_len=seq_len,
        pred_len=pred_len,
        device=device,
        output_path=args.output_path,
        experts=args.experts,
        gpus=args.gpus,
        total_steps=args.total_steps
    )
    
    print(f"\n{'='*60}")
    print("可视化完成！")
    print(f"{'='*60}")
    print(f"输出文件: {args.output_path}")


if __name__ == '__main__':
    main()

