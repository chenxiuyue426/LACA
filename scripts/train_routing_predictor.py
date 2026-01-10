#!/usr/bin/env python3
"""
路由预测器预训练脚本

使用收集的路由数据训练LSTM预测器，学习预测未来N步的路由分布。
训练完成后，可以将LSTM权重迁移到EXPERT_ACTOR中。

用法:
    python3 train_routing_predictor.py \
        --data_dir /path/to/routing_data \
        --output_dir ./saved_models \
        --seq_len 10 \
        --pred_len 5 \
        --epochs 50 \
        --batch_size 64
"""

import sys
import os
import argparse
import time
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，用于服务器环境
import matplotlib.pyplot as plt

from fmoe.models.routing_predictor import RoutingPredictor
from fmoe.data.routing_data_loader import create_data_loaders


def train_epoch(model, train_loader, criterion, optimizer, device, clip_grad_norm=1.0, 
                use_amp=False, scaler=None, loss_weights=None):
    """训练一个epoch - 优化版本"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for x, y in tqdm(train_loader, desc="Training"):
        x = x.to(device)  # [batch, seq_len, feature_dim]
        y = y.to(device)  # [batch, pred_len, feature_dim]
        
        optimizer.zero_grad()
        
        # 混合精度训练
        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                pred, _ = model(x)
                loss = criterion(pred, y, weights=loss_weights)
            
            scaler.scale(loss).backward()
            if clip_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred, _ = model(x)
            loss = criterion(pred, y, weights=loss_weights)
            loss.backward()
            
            if clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def validate(model, val_loader, criterion, device, loss_weights=None):
    """验证"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for x, y in tqdm(val_loader, desc="Validating"):
            x = x.to(device)
            y = y.to(device)
            
            pred, _ = model(x)
            loss = criterion(pred, y, weights=loss_weights)
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def visualize_predictions(model, val_loader, device, output_dir, num_samples=5):
    """
    可视化预测结果：真实 vs 预测
    
    Args:
        model: 训练好的模型
        val_loader: 验证数据加载器
        device: 设备
        output_dir: 输出目录
        num_samples: 可视化的样本数量
    """
    model.eval()
    
    # 获取一些验证样本
    sample_x, sample_y = None, None
    sample_pred = None
    
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)
            
            pred, _ = model(x)
            
            # 取前几个样本
            batch_size = min(x.size(0), num_samples)
            sample_x = x[:batch_size].cpu().numpy()
            sample_y = y[:batch_size].cpu().numpy()
            sample_pred = pred[:batch_size].cpu().numpy()
            break
    
    if sample_x is None:
        print("警告: 无法获取验证样本用于可视化")
        return
    
    # 创建可视化图
    fig, axes = plt.subplots(num_samples, 1, figsize=(12, 3 * num_samples))
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        ax = axes[i]
        
        # 输入序列（历史）
        seq_len = sample_x[i].shape[0]
        pred_len = sample_y[i].shape[0]
        
        # 取前几个维度用于可视化（避免维度太多）
        max_dims = min(5, sample_x[i].shape[1])
        
        x_hist = np.arange(seq_len)
        x_pred = np.arange(seq_len, seq_len + pred_len)
        
        # 绘制历史序列（均值）
        hist_mean = sample_x[i][:, :max_dims].mean(axis=1)
        ax.plot(x_hist, hist_mean, 'b-', label='历史序列', linewidth=2)
        
        # 绘制真实未来序列（均值）
        true_mean = sample_y[i][:, :max_dims].mean(axis=1)
        ax.plot(x_pred, true_mean, 'g-', label='真实未来', linewidth=2, marker='o')
        
        # 绘制预测未来序列（均值）
        pred_mean = sample_pred[i][:, :max_dims].mean(axis=1)
        ax.plot(x_pred, pred_mean, 'r--', label='预测未来', linewidth=2, marker='x')
        
        ax.axvline(x=seq_len - 0.5, color='gray', linestyle='--', alpha=0.5, label='预测起点')
        ax.set_xlabel('时间步')
        ax.set_ylabel('特征值（均值）')
        ax.set_title(f'样本 {i+1}: 真实 vs 预测对比')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'prediction_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存预测可视化: {output_dir / 'prediction_visualization.png'}")


def plot_training_curves(train_losses, val_losses, learning_rates, output_dir):
    """
    绘制训练曲线：损失曲线和学习率曲线
    
    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        learning_rates: 学习率列表
        output_dir: 输出目录
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # 损失曲线
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('损失')
    ax1.set_title('训练和验证损失曲线')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 学习率曲线
    if learning_rates:
        ax2.plot(epochs, learning_rates, 'g-', label='学习率', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('学习率')
        ax2.set_title('学习率变化曲线')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')  # 使用对数刻度
    
    plt.tight_layout()
    plt.savefig(output_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存训练曲线: {output_dir / 'training_curves.png'}")


def main():
    parser = argparse.ArgumentParser(description='训练路由预测器')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, required=True,
                       help='路由数据目录（包含routing_data.traj_*.npz文件）')
    parser.add_argument('--seq_len', type=int, default=10,
                       help='输入序列长度（默认：10）')
    parser.add_argument('--pred_len', type=int, default=5,
                       help='预测未来步数（默认：5）')
    parser.add_argument('--feature_mode', type=str, default='flatten',
                       choices=['flatten', 'expert'],
                       help='特征模式：flatten（展平）或expert（按专家聚合）')
    parser.add_argument('--max_trajectories', type=int, default=None,
                       help='最多加载的轨迹数（None表示全部）')
    
    # 模型参数
    parser.add_argument('--hidden_size', type=int, default=64,
                       help='LSTM隐藏层维度（默认：64，比EXPERT_ACTOR的48稍大）')
    parser.add_argument('--num_layers', type=int, default=3,
                       help='LSTM层数（默认：3，比EXPERT_ACTOR的5层少）')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout率（默认：0.1）')
    parser.add_argument('--use_bidirectional', action='store_true',
                       help='是否使用双向LSTM')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=50,
                       help='训练轮数（默认：50）')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch大小（默认：64）')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='学习率（默认：0.001）')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='权重衰减（默认：1e-5）')
    parser.add_argument('--clip_grad_norm', type=float, default=1.0,
                       help='梯度裁剪阈值（默认：1.0）')
    parser.add_argument('--scheduler', type=str, default='cosine_warmup',
                       choices=['step', 'cosine', 'cosine_warmup', 'none'],
                       help='学习率调度器（默认：cosine_warmup）')
    parser.add_argument('--scheduler_step_size', type=int, default=10,
                       help='StepLR的step_size（默认：10）')
    parser.add_argument('--scheduler_gamma', type=float, default=0.9,
                       help='StepLR的gamma（默认：0.9）')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                       help='Warmup轮数（默认：5）')
    
    # 损失函数参数
    parser.add_argument('--use_huber_loss', action='store_true',
                       help='使用Huber Loss代替MSE（对异常值更鲁棒）')
    parser.add_argument('--huber_delta', type=float, default=0.1,
                       help='Huber Loss的delta参数（默认：0.1）')
    
    # 训练优化参数
    parser.add_argument('--use_amp', action='store_true',
                       help='使用混合精度训练（AMP）')
    
    # 其他参数
    parser.add_argument('--output_dir', type=str, default='./saved_models',
                       help='模型保存目录（默认：./saved_models）')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='训练设备（默认：cuda:0）')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载线程数（默认：4）')
    parser.add_argument('--save_interval', type=int, default=10,
                       help='每N个epoch保存一次模型（默认：10）')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的checkpoint路径')
    
    # 早停参数
    parser.add_argument('--early_stopping', action='store_true',
                       help='启用早停（Early Stopping）')
    parser.add_argument('--patience', type=int, default=10,
                       help='早停耐心值：验证损失连续N轮不下降时停止（默认：10）')
    parser.add_argument('--min_delta', type=float, default=0.0,
                       help='早停最小改善阈值：验证损失改善小于此值时不计为改善（默认：0.0）')
    
    # 为向后兼容，设置默认值
    args = parser.parse_args()
    if not hasattr(args, 'use_huber_loss'):
        args.use_huber_loss = False
    if not hasattr(args, 'huber_delta'):
        args.huber_delta = 0.1
    if not hasattr(args, 'use_amp'):
        args.use_amp = False
    if not hasattr(args, 'warmup_epochs'):
        args.warmup_epochs = 5
    
    # 设置设备（智能选择可用设备）
    if args.device == 'cpu':
        device = torch.device('cpu')
        args.use_amp = False  # CPU不支持AMP
        print("使用设备: CPU")
    elif torch.cuda.is_available():
        # 解析设备编号
        if args.device.startswith('cuda:'):
            try:
                device_id = int(args.device.split(':')[1])
                # 检查设备是否存在
                if device_id >= torch.cuda.device_count():
                    print(f"警告: 设备 {args.device} 不存在（共{torch.cuda.device_count()}个设备），使用 cuda:0")
                    device = torch.device('cuda:0')
                else:
                    device = torch.device(args.device)
            except (ValueError, IndexError):
                print(f"警告: 无效的设备格式 {args.device}，使用 cuda:0")
                device = torch.device('cuda:0')
        elif args.device == 'cuda':
            device = torch.device('cuda:0')
        else:
            print(f"警告: 未知设备格式 {args.device}，使用 cuda:0")
            device = torch.device('cuda:0')
        
        print(f"使用设备: {device}")
        print(f"设备名称: {torch.cuda.get_device_name(device.index)}")
    else:
        print("警告: CUDA不可用，使用CPU")
        device = torch.device('cpu')
        args.use_amp = False  # CPU不支持AMP
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    print(f"\n加载数据从: {args.data_dir}")
    train_loader, val_loader = create_data_loaders(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        feature_mode=args.feature_mode,
        normalize=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_trajectories=args.max_trajectories
    )
    
    # 获取特征维度（从第一个样本）
    sample_x, sample_y = next(iter(train_loader))
    input_size = sample_x.size(-1)
    output_size = sample_y.size(-1)
    
    print(f"\n数据统计:")
    print(f"  - 训练样本数: {len(train_loader.dataset)}")
    print(f"  - 验证样本数: {len(val_loader.dataset)}")
    print(f"  - 输入特征维度: {input_size}")
    print(f"  - 输出特征维度: {output_size}")
    
    # 创建模型
    try:
        model = RoutingPredictor(
            input_size=input_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            pred_len=args.pred_len,
            dropout=args.dropout,
            use_bidirectional=args.use_bidirectional,
            output_dim=output_size
        )
        # 确保设备设置正确后再移动模型
        if device.type == 'cuda':
            torch.cuda.set_device(device.index)
        model = model.to(device)
    except RuntimeError as e:
        if 'CUDA' in str(e):
            print(f"错误: CUDA设备初始化失败: {e}")
            print(f"尝试使用CPU...")
            device = torch.device('cpu')
            args.use_amp = False
            model = RoutingPredictor(
                input_size=input_size,
                hidden_size=args.hidden_size,
                num_layers=args.num_layers,
                pred_len=args.pred_len,
                dropout=args.dropout,
                use_bidirectional=args.use_bidirectional,
                output_dim=output_size
            ).to(device)
        else:
            raise
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型统计:")
    print(f"  - 总参数量: {total_params:,}")
    print(f"  - 可训练参数量: {trainable_params:,}")
    
    # 改进的损失函数：加权MSE + Huber Loss（对异常值更鲁棒）
    class WeightedLoss(nn.Module):
        def __init__(self, use_huber=False, huber_delta=0.1):
            super().__init__()
            self.mse = nn.MSELoss(reduction='none')
            self.huber = nn.HuberLoss(reduction='none', delta=huber_delta)
            self.use_huber = use_huber
        
        def forward(self, pred, target, weights=None):
            # weights: [pred_len] 或 None，用于加权不同预测步数
            if self.use_huber:
                loss = self.huber(pred, target)  # [batch, pred_len, dim]
            else:
                loss = self.mse(pred, target)  # [batch, pred_len, dim]
            
            # 对特征维度求平均
            loss = loss.mean(dim=-1)  # [batch, pred_len]
            
            # 对不同预测步数加权（早期步数权重更大，因为更准确且更重要）
            if weights is not None:
                loss = loss * weights.unsqueeze(0)  # [batch, pred_len]
            
            return loss.mean()
    
    criterion = WeightedLoss(use_huber=args.use_huber_loss, huber_delta=args.huber_delta)
    
    # 预测步数权重：早期步数权重更大（指数衰减）
    loss_weights = torch.exp(-torch.arange(args.pred_len, dtype=torch.float32) * 0.1).to(device)
    loss_weights = loss_weights / loss_weights.sum() * args.pred_len  # 归一化但保持总和为pred_len
    
    # 优化器：使用AdamW（更好的权重衰减）
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    # 混合精度训练
    use_amp = args.use_amp and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    # 改进的学习率调度器：Warmup + Cosine Annealing
    if args.scheduler == 'cosine_warmup':
        from torch.optim.lr_scheduler import LambdaLR
        warmup_epochs = min(args.warmup_epochs, args.epochs // 4)
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs  # 线性warmup
            else:
                # Cosine annealing
                progress = (epoch - warmup_epochs) / (args.epochs - warmup_epochs)
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        scheduler = LambdaLR(optimizer, lr_lambda)
    elif args.scheduler == 'step':
        scheduler = StepLR(optimizer, step_size=args.scheduler_step_size, gamma=args.scheduler_gamma)
    elif args.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None
    
    # 恢复训练
    start_epoch = 0
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    
    if args.resume:
        print(f"\n恢复训练从: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        best_epoch = checkpoint.get('epoch', 0)
        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    # 训练循环
    print(f"\n开始训练...")
    if args.early_stopping:
        print(f"早停已启用: patience={args.patience}, min_delta={args.min_delta}")
    
    train_losses = []
    val_losses = []
    learning_rates = []
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*60}")
        
        # 训练
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, args.clip_grad_norm,
            use_amp=use_amp, scaler=scaler, loss_weights=loss_weights
        )
        train_losses.append(train_loss)
        
        # 验证
        val_loss = validate(model, val_loader, criterion, device, loss_weights=loss_weights)
        val_losses.append(val_loss)
        
        # 更新学习率
        if scheduler:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = optimizer.param_groups[0]['lr']
        learning_rates.append(current_lr)
        
        print(f"\nEpoch {epoch+1} 结果:")
        print(f"  - 训练损失: {train_loss:.6f}")
        print(f"  - 验证损失: {val_loss:.6f}")
        print(f"  - 学习率: {current_lr:.8f}")
        
        # 定期保存可视化（每5个epoch或最后一个epoch）
        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs:
            plot_training_curves(train_losses, val_losses, learning_rates, output_dir)
        
        # 保存最佳模型和早停检查
        improved = False
        if val_loss < best_val_loss - args.min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            improved = True
            
            best_model_path = output_dir / 'best_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'best_val_loss': best_val_loss,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'args': vars(args)
            }, best_model_path)
            print(f"  ✓ 保存最佳模型: {best_model_path} (验证损失: {best_val_loss:.8f})")
        else:
            if args.early_stopping:
                patience_counter += 1
                print(f"  ⚠ 验证损失未改善 ({patience_counter}/{args.patience})")
        
        # 早停检查
        if args.early_stopping and patience_counter >= args.patience:
            print(f"\n{'='*60}")
            print(f"早停触发！")
            print(f"{'='*60}")
            print(f"验证损失连续 {args.patience} 轮未改善")
            print(f"最佳验证损失: {best_val_loss:.8f} (Epoch {best_epoch + 1})")
            print(f"当前验证损失: {val_loss:.8f}")
            print(f"总训练轮数: {epoch + 1}/{args.epochs}")
            break
        
        # 定期保存checkpoint
        if (epoch + 1) % args.save_interval == 0:
            checkpoint_path = output_dir / f'checkpoint_epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'best_val_loss': best_val_loss,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'args': vars(args)
            }, checkpoint_path)
            print(f"  ✓ 保存checkpoint: {checkpoint_path}")
    
    # 保存最终模型
    final_model_path = output_dir / 'final_model.pth'
    torch.save({
        'epoch': args.epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_val_loss': best_val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'args': vars(args)
    }, final_model_path)
    print(f"\n✓ 保存最终模型: {final_model_path}")
    
    # 保存LSTM权重（用于迁移）
    lstm_weights_path = output_dir / 'lstm_weights_for_transfer.pth'
    torch.save(model.get_lstm_state_dict(), lstm_weights_path)
    print(f"✓ 保存LSTM权重（用于迁移）: {lstm_weights_path}")
    
    # 最终可视化
    print(f"\n生成最终可视化...")
    plot_training_curves(train_losses, val_losses, learning_rates, output_dir)
    visualize_predictions(model, val_loader, device, output_dir, num_samples=5)
    
    print(f"\n{'='*60}")
    print(f"训练完成！")
    print(f"{'='*60}")
    print(f"总训练轮数: {len(train_losses)}/{args.epochs}")
    print(f"最佳验证损失: {best_val_loss:.8f} (Epoch {best_epoch + 1})")
    if args.early_stopping and len(train_losses) < args.epochs:
        print(f"✓ 早停生效，节省了 {args.epochs - len(train_losses)} 轮训练")
    print(f"\n保存的文件:")
    print(f"  - 最佳模型: {output_dir / 'best_model.pth'}")
    print(f"  - 最终模型: {output_dir / 'final_model.pth'}")
    print(f"  - LSTM权重: {lstm_weights_path}")
    print(f"  - 训练曲线: {output_dir / 'training_curves.png'}")
    print(f"  - 预测可视化: {output_dir / 'prediction_visualization.png'}")


if __name__ == '__main__':
    main()

