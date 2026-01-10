#!/usr/bin/env python3
"""检查训练是否过拟合"""
import sys
from pathlib import Path

def check_overfitting(checkpoint_dir):
    """从training_curves.png和checkpoint文件分析过拟合"""
    checkpoint_dir = Path(checkpoint_dir)
    
    # 检查文件
    training_curves = checkpoint_dir / 'training_curves.png'
    best_model = checkpoint_dir / 'best_model.pth'
    final_model = checkpoint_dir / 'final_model.pth'
    
    print("="*60)
    print(f"过拟合检查: {checkpoint_dir.name}")
    print("="*60)
    
    if not best_model.exists():
        print("❌ 找不到best_model.pth")
        return
    
    if not training_curves.exists():
        print("❌ 找不到training_curves.png")
        return
    
    # 尝试直接读取checkpoint（避免numpy问题）
    try:
        import torch
        import pickle
        
        # 直接解压zip读取
        import zipfile
        with zipfile.ZipFile(best_model, 'r') as zf:
            # 查找pkl文件
            pkl_files = [f for f in zf.namelist() if 'pkl' in f or 'pickle' in f]
            
            # 尝试读取metadata
            try:
                checkpoint = torch.load(best_model, map_location='cpu', weights_only=False)
            except:
                checkpoint = torch.load(best_model, map_location='cpu')
        
        print("\n最佳模型信息:")
        if 'best_val_loss' in checkpoint:
            print(f"  最佳验证损失: {checkpoint['best_val_loss']:.8f}")
        if 'train_loss' in checkpoint:
            print(f"  训练损失: {checkpoint['train_loss']:.8f}")
        if 'val_loss' in checkpoint:
            print(f"  验证损失: {checkpoint['val_loss']:.8f}")
        
        # 读取完整训练曲线
        if final_model.exists():
            try:
                final_checkpoint = torch.load(final_model, map_location='cpu', weights_only=False)
            except:
                final_checkpoint = torch.load(final_model, map_location='cpu')
            
            if 'train_losses' in final_checkpoint and 'val_losses' in final_checkpoint:
                train_losses = final_checkpoint['train_losses']
                val_losses = final_checkpoint['val_losses']
                
                print(f"\n完整训练过程:")
                print(f"  初始训练损失: {train_losses[0]:.8f}")
                print(f"  最终训练损失: {train_losses[-1]:.8f}")
                print(f"  初始验证损失: {val_losses[0]:.8f}")
                print(f"  最终验证损失: {val_losses[-1]:.8f}")
                print(f"  最低验证损失: {min(val_losses):.8f} (Epoch {val_losses.index(min(val_losses))+1})")
                
                # 过拟合分析
                final_train = train_losses[-1]
                final_val = val_losses[-1]
                gap = final_val - final_train
                ratio = final_val / final_train if final_train > 0 else 0
                
                print(f"\n过拟合判断:")
                print(f"  训练/验证损失差距: {gap:.8f}")
                print(f"  验证/训练损失比例: {ratio:.3f}")
                
                if ratio > 1.5:
                    print(f"  ❌ 严重过拟合：验证损失是训练损失的 {ratio:.2f} 倍")
                elif ratio > 1.2:
                    print(f"  ⚠ 轻微过拟合：验证损失是训练损失的 {ratio:.2f} 倍")
                elif abs(gap) < 0.00001:
                    print(f"  ✓ 无明显过拟合：训练和验证损失非常接近")
                elif ratio < 1.0:
                    print(f"  ✓ 验证损失低于训练损失（可能是由于正则化或数据分布）")
                else:
                    print(f"  ✓ 训练状态正常：差距在合理范围内")
                
                # 检查最近趋势
                if len(val_losses) >= 10:
                    early_val = val_losses[:10]
                    recent_val = val_losses[-10:]
                    early_avg = sum(early_val) / len(early_val)
                    recent_avg = sum(recent_val) / len(recent_val)
                    
                    print(f"\n趋势分析（最近10轮）:")
                    print(f"  验证损失平均: {recent_avg:.8f}")
                    if recent_avg > min(val_losses) * 1.1:
                        print(f"  ⚠ 警告：最近验证损失高于最低点 {min(val_losses):.8f}，可能过拟合")
                    else:
                        print(f"  ✓ 验证损失稳定")
                
        # 模型配置
        if 'args' in checkpoint:
            args = checkpoint['args']
            print(f"\n模型配置:")
            print(f"  hidden_size: {args.get('hidden_size', 'N/A')}")
            print(f"  num_layers: {args.get('num_layers', 'N/A')}")
            print(f"  dropout: {args.get('dropout', 'N/A')}")
            print(f"  weight_decay: {args.get('weight_decay', 'N/A')}")
            
            # 根据配置判断过拟合风险
            hidden_size = args.get('hidden_size', 128)
            dropout = args.get('dropout', 0.1)
            weight_decay = args.get('weight_decay', 1e-5)
            
            print(f"\n过拟合风险评估:")
            risk_factors = []
            if hidden_size >= 256:
                risk_factors.append(f"模型容量大 (hidden_size={hidden_size})")
            if dropout < 0.15:
                risk_factors.append(f"Dropout较小 (dropout={dropout})")
            if weight_decay < 1e-4:
                risk_factors.append(f"权重衰减较小 (weight_decay={weight_decay})")
            
            if risk_factors:
                print(f"  ⚠ 高风险因素:")
                for factor in risk_factors:
                    print(f"    - {factor}")
            else:
                print(f"  ✓ 正则化设置合理")
        
        print(f"\n建议查看: {training_curves}")
        print(f"  如果验证损失曲线明显高于训练损失曲线，说明过拟合")
        print(f"  如果两条曲线分离且差距增大，说明过拟合")
        
    except Exception as e:
        print(f"❌ 无法读取checkpoint: {e}")
        print(f"\n请手动查看: {training_curves}")
        print("  过拟合特征:")
        print("  - 验证损失明显高于训练损失")
        print("  - 训练损失持续下降但验证损失上升或持平")
        print("  - 两条曲线差距逐渐增大")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint_dir', type=str, 
                       default='saved_models/routing_predictor_v3',
                       nargs='?')
    args = parser.parse_args()
    check_overfitting(args.checkpoint_dir)

