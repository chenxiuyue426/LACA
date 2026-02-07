#!/usr/bin/env python3
"""
Routing predictor pretraining script

Train LSTM predictor using collected routing data to predict future N-step routing distribution.
After training, LSTM weights can be transferred to EXPERT_ACTOR.

Usage:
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

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from fmoe.models.routing_predictor import RoutingPredictor
from fmoe.data.routing_data_loader import create_data_loaders


def train_epoch(model, train_loader, criterion, optimizer, device, clip_grad_norm=1.0, 
                use_amp=False, scaler=None, loss_weights=None):
    """Train one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for x, y in tqdm(train_loader, desc="Training"):
        x = x.to(device)
        y = y.to(device)
        
        optimizer.zero_grad()
        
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
    """Validate"""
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
    Visualize prediction results: ground truth vs predictions
    
    Args:
        model: Trained model
        val_loader: Validation data loader
        device: Device
        output_dir: Output directory
        num_samples: Number of samples to visualize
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
        print("Warning: Unable to get validation samples for visualization")
        return
    
    fig, axes = plt.subplots(num_samples, 1, figsize=(12, 3 * num_samples))
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        ax = axes[i]
        
        seq_len = sample_x[i].shape[0]
        pred_len = sample_y[i].shape[0]
        
        max_dims = min(5, sample_x[i].shape[1])
        
        x_hist = np.arange(seq_len)
        x_pred = np.arange(seq_len, seq_len + pred_len)
        
        hist_mean = sample_x[i][:, :max_dims].mean(axis=1)
        ax.plot(x_hist, hist_mean, 'b-', label='History', linewidth=2)
        
        true_mean = sample_y[i][:, :max_dims].mean(axis=1)
        ax.plot(x_pred, true_mean, 'g-', label='Ground Truth', linewidth=2, marker='o')
        
        pred_mean = sample_pred[i][:, :max_dims].mean(axis=1)
        ax.plot(x_pred, pred_mean, 'r--', label='Prediction', linewidth=2, marker='x')
        
        ax.axvline(x=seq_len - 0.5, color='gray', linestyle='--', alpha=0.5, label='Prediction Start')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Feature Value (Mean)')
        ax.set_title(f'Sample {i+1}: Ground Truth vs Prediction')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'prediction_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved prediction visualization: {output_dir / 'prediction_visualization.png'}")


def plot_training_curves(train_losses, val_losses, learning_rates, output_dir):
    """
    Plot training curves: loss curves and learning rate curves
    
    Args:
        train_losses: List of training losses
        val_losses: List of validation losses
        learning_rates: List of learning rates
        output_dir: Output directory
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    if learning_rates:
        ax2.plot(epochs, learning_rates, 'g-', label='Learning Rate', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved training curves: {output_dir / 'training_curves.png'}")


def main():
    parser = argparse.ArgumentParser(description='Train routing predictor')
    
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Routing data directory (contains routing_data.traj_*.npz files)')
    parser.add_argument('--seq_len', type=int, default=10,
                       help='Input sequence length (default: 10)')
    parser.add_argument('--pred_len', type=int, default=5,
                       help='Number of future steps to predict (default: 5)')
    parser.add_argument('--feature_mode', type=str, default='flatten',
                       choices=['flatten', 'expert'],
                       help='Feature mode: flatten or expert (aggregate by expert)')
    parser.add_argument('--max_trajectories', type=int, default=None,
                       help='Maximum number of trajectories to load (None for all)')
    parser.add_argument('--num_layers_total', type=int, default=12,
                       help='Total number of layers (for splitting by layer along time axis, default: 12)')
    parser.add_argument('--layer_start', type=int, default=0,
                       help='Starting layer index (inclusive, default: 0)')
    parser.add_argument('--layer_end', type=int, default=None,
                       help='Ending layer index (inclusive, default: num_layers_total-1)')
    parser.add_argument('--train_mode', type=str, default='mixed_layers',
                       choices=['mixed_layers', 'sequential_layers'],
                       help='Training mode: mixed_layers (all layers mixed, train one model) or '
                            'sequential_layers (train one model sequentially by layer)')
    
    parser.add_argument('--hidden_size', type=int, default=64,
                       help='LSTM hidden dimension (default: 64)')
    parser.add_argument('--num_layers', type=int, default=3,
                       help='Number of LSTM layers (default: 3)')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate (default: 0.1)')
    parser.add_argument('--use_bidirectional', action='store_true',
                       help='Use bidirectional LSTM')
    
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size (default: 64)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay (default: 1e-5)')
    parser.add_argument('--clip_grad_norm', type=float, default=1.0,
                       help='Gradient clipping threshold (default: 1.0)')
    parser.add_argument('--scheduler', type=str, default='cosine_warmup',
                       choices=['step', 'cosine', 'cosine_warmup', 'none'],
                       help='Learning rate scheduler (default: cosine_warmup)')
    parser.add_argument('--scheduler_step_size', type=int, default=10,
                       help='StepLR step_size (default: 10)')
    parser.add_argument('--scheduler_gamma', type=float, default=0.9,
                       help='StepLR gamma (default: 0.9)')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                       help='Warmup epochs (default: 5)')
    
    parser.add_argument('--use_huber_loss', action='store_true',
                       help='Use Huber Loss instead of MSE (more robust to outliers)')
    parser.add_argument('--huber_delta', type=float, default=0.1,
                       help='Huber Loss delta parameter (default: 0.1)')
    
    parser.add_argument('--use_amp', action='store_true',
                       help='Use mixed precision training (AMP)')
    
    parser.add_argument('--output_dir', type=str, default='./saved_models',
                       help='Model save directory (default: ./saved_models)')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Training device (default: cuda:0)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers (default: 4)')
    parser.add_argument('--save_interval', type=int, default=10,
                       help='Save model every N epochs (default: 10)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Checkpoint path to resume training')
    
    parser.add_argument('--early_stopping', action='store_true',
                       help='Enable early stopping')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience: stop if validation loss does not improve for N epochs (default: 10)')
    parser.add_argument('--min_delta', type=float, default=0.0,
                       help='Early stopping min delta: improvement less than this is not counted (default: 0.0)')
    
    args = parser.parse_args()
    if not hasattr(args, 'use_huber_loss'):
        args.use_huber_loss = False
    if not hasattr(args, 'huber_delta'):
        args.huber_delta = 0.1
    if not hasattr(args, 'use_amp'):
        args.use_amp = False
    if not hasattr(args, 'warmup_epochs'):
        args.warmup_epochs = 5
    
    if args.train_mode == 'sequential_layers':
        if args.layer_end is None:
            args.layer_end = args.num_layers_total - 1
        if not (0 <= args.layer_start <= args.layer_end < args.num_layers_total):
            raise ValueError(
                f"Invalid layer range: layer_start={args.layer_start}, "
                f"layer_end={args.layer_end}, num_layers_total={args.num_layers_total}"
            )
    
    if args.device == 'cpu':
        device = torch.device('cpu')
        args.use_amp = False
        print("Using device: CPU")
    elif torch.cuda.is_available():
        if args.device.startswith('cuda:'):
            try:
                device_id = int(args.device.split(':')[1])
                if device_id >= torch.cuda.device_count():
                    print(f"Warning: Device {args.device} does not exist ({torch.cuda.device_count()} devices available), using cuda:0")
                    device = torch.device('cuda:0')
                else:
                    device = torch.device(args.device)
            except (ValueError, IndexError):
                print(f"Warning: Invalid device format {args.device}, using cuda:0")
                device = torch.device('cuda:0')
        elif args.device == 'cuda':
            device = torch.device('cuda:0')
        else:
            print(f"Warning: Unknown device format {args.device}, using cuda:0")
            device = torch.device('cuda:0')
        
        print(f"Using device: {device}")
        print(f"Device name: {torch.cuda.get_device_name(device.index)}")
    else:
        print("Warning: CUDA not available, using CPU")
        device = torch.device('cpu')
        args.use_amp = False
    
    base_output_dir = Path(args.output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    
    class WeightedLoss(nn.Module):
        def __init__(self, use_huber=False, huber_delta=0.1):
            super().__init__()
            self.mse = nn.MSELoss(reduction='none')
            self.huber = nn.HuberLoss(reduction='none', delta=huber_delta)
            self.use_huber = use_huber
        
        def forward(self, pred, target, weights=None):
            if self.use_huber:
                loss = self.huber(pred, target)
            else:
                loss = self.mse(pred, target)
            
            loss = loss.mean(dim=-1)
            
            if weights is not None:
                loss = loss * weights.unsqueeze(0)
            
            return loss.mean()
    
    criterion = WeightedLoss(use_huber=args.use_huber_loss, huber_delta=args.huber_delta)
    
    loss_weights = torch.ones(args.pred_len, dtype=torch.float32).to(device)
    
    if args.train_mode == 'mixed_layers':
        print("\n==============================================")
        print("Training mode: mixed_layers (all layers mixed, train one LSTM)")
        print("Do not split by layer along time axis, use raw trajectory data.")
        print("==============================================")
        
        output_dir = base_output_dir
        
        print(f"\nLoading data from: {args.data_dir}")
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
        
        sample_x, sample_y = next(iter(train_loader))
        input_size = sample_x.size(-1)
        output_size = sample_y.size(-1)
        
        print(f"\nData statistics (mixed_layers):")
        print(f"  - Training samples: {len(train_loader.dataset)}")
        print(f"  - Validation samples: {len(val_loader.dataset)}")
        print(f"  - Input feature dim: {input_size}")
        print(f"  - Output feature dim: {output_size}")
        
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
            if device.type == 'cuda':
                torch.cuda.set_device(device.index)
            model = model.to(device)
        except RuntimeError as e:
            if 'CUDA' in str(e):
                print(f"Error: CUDA device initialization failed: {e}")
                print(f"Trying CPU...")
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
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\nModel statistics (mixed_layers):")
        print(f"  - Total parameters: {total_params:,}")
        print(f"  - Trainable parameters: {trainable_params:,}")
        
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        use_amp = args.use_amp and device.type == 'cuda'
        scaler = torch.cuda.amp.GradScaler() if use_amp else None
        
        if args.scheduler == 'cosine_warmup':
            from torch.optim.lr_scheduler import LambdaLR
            warmup_epochs = min(args.warmup_epochs, args.epochs // 4)
            
            def lr_lambda(epoch):
                if epoch < warmup_epochs:
                    return (epoch + 1) / warmup_epochs
                else:
                    progress = (epoch - warmup_epochs) / (args.epochs - warmup_epochs)
                    return 0.5 * (1 + np.cos(np.pi * progress))
            
            scheduler = LambdaLR(optimizer, lr_lambda)
        elif args.scheduler == 'step':
            scheduler = StepLR(optimizer, step_size=args.scheduler_step_size, gamma=args.scheduler_gamma)
        elif args.scheduler == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
        else:
            scheduler = None
        
        start_epoch = 0
        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0
        
        if args.resume:
            print(f"\nResuming training from: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            best_epoch = checkpoint.get('epoch', 0)
            if scheduler and 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"\nStarting training (mixed_layers)...")
        if args.early_stopping:
            print(f"Early stopping enabled: patience={args.patience}, min_delta={args.min_delta}")
        
        train_losses = []
        val_losses = []
        learning_rates = []
        
        for epoch in range(start_epoch, args.epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{args.epochs}")
            print(f"{'='*60}")
            
            train_loss = train_epoch(
                model, train_loader, criterion, optimizer, device, args.clip_grad_norm,
                use_amp=use_amp, scaler=scaler, loss_weights=loss_weights
            )
            train_losses.append(train_loss)
            
            val_loss = validate(model, val_loader, criterion, device, loss_weights=loss_weights)
            val_losses.append(val_loss)
            
            if scheduler:
                scheduler.step()
                current_lr = scheduler.get_last_lr()[0]
            else:
                current_lr = optimizer.param_groups[0]['lr']
            learning_rates.append(current_lr)
            
            print(f"\nEpoch {epoch+1} results:")
            print(f"  - Train loss: {train_loss:.6f}")
            print(f"  - Val loss: {val_loss:.6f}")
            print(f"  - Learning rate: {current_lr:.8f}")
            
            if (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs:
                plot_training_curves(train_losses, val_losses, learning_rates, output_dir)
            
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
                    'args': vars(args),
                }, best_model_path)
                print(f"  ✓ Saved best model: {best_model_path} (val loss: {best_val_loss:.8f})")
            else:
                if args.early_stopping:
                    patience_counter += 1
                    print(f"  ⚠ Validation loss not improved ({patience_counter}/{args.patience})")
            
            if args.early_stopping and patience_counter >= args.patience:
                print(f"\n{'='*60}")
                print("Early stopping triggered! (mixed_layers)")
                print(f"{'='*60}")
                print(f"Validation loss did not improve for {args.patience} consecutive epochs")
                print(f"Best validation loss: {best_val_loss:.8f} (Epoch {best_epoch + 1})")
                print(f"Current validation loss: {val_loss:.8f}")
                print(f"Total training epochs: {epoch + 1}/{args.epochs}")
                break
            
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
                    'args': vars(args),
                }, checkpoint_path)
                print(f"  ✓ Saved checkpoint: {checkpoint_path}")
        
        final_model_path = output_dir / 'final_model.pth'
        torch.save({
            'epoch': args.epochs - 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'args': vars(args),
        }, final_model_path)
        print(f"\n✓ Saved final model (mixed_layers): {final_model_path}")
        
        lstm_weights_path = output_dir / 'lstm_weights_for_transfer.pth'
        torch.save(model.get_lstm_state_dict(), lstm_weights_path)
        print(f"✓ Saved LSTM weights (for transfer, mixed_layers): {lstm_weights_path}")
        
        print(f"\nGenerating final visualizations (mixed_layers)...")
        plot_training_curves(train_losses, val_losses, learning_rates, output_dir)
        visualize_predictions(model, val_loader, device, output_dir, num_samples=5)
        
        print(f"\n{'='*60}")
        print("mixed_layers mode training completed!")
        print(f"{'='*60}")
        print(f"Total training epochs: {len(train_losses)}/{args.epochs}")
        print(f"Best validation loss: {best_val_loss:.8f} (Epoch {best_epoch + 1})")
        if args.early_stopping and len(train_losses) < args.epochs:
            print(f"✓ Early stopping saved {args.epochs - len(train_losses)} training epochs")
        print(f"\nSaved files (mixed_layers):")
        print(f"  - Best model: {output_dir / 'best_model.pth'}")
        print(f"  - Final model: {final_model_path}")
        print(f"  - LSTM weights: {lstm_weights_path}")
        print(f"  - Training curves: {output_dir / 'training_curves.png'}")
        print(f"  - Prediction visualization: {output_dir / 'prediction_visualization.png'}")
        
        return
    
    # 按layer依次使用不同layer的数据训练同一个 LSTM 预测器（通用模型，sequential_layers模式）
    model = None
    optimizer = None
    scheduler = None
    use_amp = args.use_amp and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    # 说明：我们不在layer之间重置model/optimizer/scheduler，
    # 从而让同一个LSTM依次在layer 0..N 上进行“连续训练”，得到一个通用模型。
    
    # 按layer依次训练
    for layer_idx in range(args.layer_start, args.layer_end + 1):
        print(f"\n{'='*60}")
        print(f"开始训练 layer {layer_idx} 的路由预测器")
        print(f"{'='*60}")
        
        # 为当前layer创建独立输出目录
        output_dir = base_output_dir / f"layer_{layer_idx}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载数据（按layer拆分）
        print(f"\n加载数据从: {args.data_dir}")
        print(f"按layer拆分: num_layers_total={args.num_layers_total}, layer_index={layer_idx}")
        train_loader, val_loader = create_data_loaders(
            data_dir=args.data_dir,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            feature_mode=args.feature_mode,
            normalize=True,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_trajectories=args.max_trajectories,
            num_layers=args.num_layers_total,
            layer_index=layer_idx
        )
        
        # 获取特征维度（从第一个样本）
        sample_x, sample_y = next(iter(train_loader))
        input_size = sample_x.size(-1)
        output_size = sample_y.size(-1)
        
        print(f"\n数据统计 (layer {layer_idx}):")
        print(f"  - 训练样本数: {len(train_loader.dataset)}")
        print(f"  - 验证样本数: {len(val_loader.dataset)}")
        print(f"  - 输入特征维度: {input_size}")
        print(f"  - 输出特征维度: {output_size}")
        
        # 仅在第一个layer上创建模型和优化器，后续layer继续在同一个模型上训练
        if model is None:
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
                    use_amp = False
                    scaler = None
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
            
            # 计算参数量（只打印一次，模型结构相同）
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\n模型统计 (通用LSTM):")
            print(f"  - 总参数量: {total_params:,}")
            print(f"  - 可训练参数量: {trainable_params:,}")
            
            # 为通用模型创建优化器和调度器（只创建一次）
            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay,
                betas=(0.9, 0.999),
                eps=1e-8
            )
            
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
        else:
            print("\n继续使用上一层训练得到的LSTM权重，作为当前layer训练的初始化。")
        
        # 对当前layer，计算参数量（同一个模型，不会变化）
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n模型统计 (layer {layer_idx}):")
        print(f"  - 总参数量: {total_params:,}")
        print(f"  - 可训练参数量: {trainable_params:,}")
        
        # 恢复训练（如果提供resume，则对每个layer都尝试同一个checkpoint，需用户自行控制）
        start_epoch = 0
        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0
        
        if args.resume and layer_idx == args.layer_start:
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
        print(f"\n开始训练 (layer {layer_idx})...")
        if args.early_stopping:
            print(f"早停已启用: patience={args.patience}, min_delta={args.min_delta}")
        
        train_losses = []
        val_losses = []
        learning_rates = []
        
        for epoch in range(start_epoch, args.epochs):
            print(f"\n{'='*60}")
            print(f"Layer {layer_idx} - Epoch {epoch+1}/{args.epochs}")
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
            
            print(f"\nLayer {layer_idx} - Epoch {epoch+1} 结果:")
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
                    'args': vars(args),
                    'layer_index': layer_idx,
                }, best_model_path)
                print(f"  ✓ Saved best model: {best_model_path} (val loss: {best_val_loss:.8f})")
            else:
                if args.early_stopping:
                    patience_counter += 1
                    print(f"  ⚠ Validation loss not improved ({patience_counter}/{args.patience})")
            
            # 早停检查
            if args.early_stopping and patience_counter >= args.patience:
                print(f"\n{'='*60}")
                print(f"早停触发！（layer {layer_idx}）")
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
                    'args': vars(args),
                    'layer_index': layer_idx,
                }, checkpoint_path)
                print(f"  ✓ Saved checkpoint: {checkpoint_path}")
        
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
            'args': vars(args),
            'layer_index': layer_idx,
        }, final_model_path)
        print(f"\n✓ 保存最终模型 (layer {layer_idx}): {final_model_path}")
        
        # 保存LSTM权重（用于迁移）
        lstm_weights_path = output_dir / 'lstm_weights_for_transfer.pth'
        torch.save(model.get_lstm_state_dict(), lstm_weights_path)
        print(f"✓ 保存LSTM权重（用于迁移，layer {layer_idx}）: {lstm_weights_path}")
        
        # 最终可视化
        print(f"\n生成最终可视化 (layer {layer_idx})...")
        plot_training_curves(train_losses, val_losses, learning_rates, output_dir)
        visualize_predictions(model, val_loader, device, output_dir, num_samples=5)
        
        print(f"\n{'='*60}")
        print(f"layer {layer_idx} 训练完成！")
        print(f"{'='*60}")
        print(f"总训练轮数: {len(train_losses)}/{args.epochs}")
        print(f"最佳验证损失: {best_val_loss:.8f} (Epoch {best_epoch + 1})")
        if args.early_stopping and len(train_losses) < args.epochs:
            print(f"✓ 早停生效，节省了 {args.epochs - len(train_losses)} 轮训练")
        print(f"\n保存的文件 (layer {layer_idx}):")
        print(f"  - 最佳模型: {output_dir / 'best_model.pth'}")
        print(f"  - 最终模型: {final_model_path}")
        print(f"  - LSTM权重: {lstm_weights_path}")
        print(f"  - 训练曲线: {output_dir / 'training_curves.png'}")
        print(f"  - 预测可视化: {output_dir / 'prediction_visualization.png'}")


if __name__ == '__main__':
    main()

