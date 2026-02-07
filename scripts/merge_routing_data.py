#!/usr/bin/env python3
"""
合并路由数据轨迹文件为单个文件，用于RL训练

用法:
    python merge_routing_data.py [--input_dir <dir>] [--output_path <path>]
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

def merge_routing_trajectories(input_dir, output_path=None):
    """
    合并所有轨迹文件为单个文件
    
    Args:
        input_dir: 输入目录（包含轨迹文件和metadata.json）
        output_path: 输出文件路径（如果为None，使用input_dir/routing_data.merged.npy）
    """
    input_dir = Path(input_dir)
    
    # 读取元数据
    metadata_path = input_dir / "routing_data.metadata.json"
    if not metadata_path.exists():
        print(f"错误: 元数据文件不存在: {metadata_path}")
        return False
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    trajectory_ids = metadata.get('trajectory_ids', [])
    num_trajectories = len(trajectory_ids)
    
    if num_trajectories == 0:
        print("错误: 没有轨迹需要合并")
        return False
    
    print(f"开始合并 {num_trajectories} 个轨迹...")
    
    # 确定输出路径
    if output_path is None:
        output_path = input_dir / "routing_data.merged.npy"
    else:
        output_path = Path(output_path)
    
    # 加载所有轨迹
    trajectories = []
    base_path = input_dir / "routing_data"
    
    for traj_id in trajectory_ids:
        traj_path = base_path.with_name(f"routing_data.traj_{traj_id:06d}.npz")
        
        if not traj_path.exists():
            print(f"警告: 轨迹文件不存在，跳过: {traj_path}")
            continue
        
        try:
            traj_data = np.load(traj_path)
            
            if 'trajectory' not in traj_data:
                print(f"警告: 轨迹 {traj_id} 中缺少 'trajectory' 键，跳过")
                continue
            
            trajectory = traj_data['trajectory']
            
            # 验证形状: 应该是 [train_step, n_e, n_g]
            if len(trajectory.shape) != 3:
                print(f"警告: 轨迹 {traj_id} 形状不正确: {trajectory.shape}，期望 [train_step, n_e, n_g]，跳过")
                continue
            
            # 检查第一个轨迹以获取配置信息
            if len(trajectories) == 0:
                train_step, n_e, n_g = trajectory.shape
                print(f"轨迹形状: [train_step={train_step}, n_e={n_e}, n_g={n_g}]")
                
                # 保存配置信息（确保所有值都是 Python 原生类型）
                num_experts_val = traj_data.get('num_experts', n_e)
                num_gpus_val = traj_data.get('num_gpus', n_g)
                # 确保所有值都转换为 Python 原生类型（处理 numpy 标量）
                if hasattr(num_experts_val, 'item'):
                    num_experts_val = num_experts_val.item()
                if hasattr(num_gpus_val, 'item'):
                    num_gpus_val = num_gpus_val.item()
                if hasattr(train_step, 'item'):
                    train_step = train_step.item()
                config_info = {
                    'num_experts': int(num_experts_val),
                    'num_gpus': int(num_gpus_val),
                    'train_step': int(train_step)
                }
            else:
                # 验证后续轨迹的形状是否一致
                if trajectory.shape != (train_step, n_e, n_g):
                    print(f"警告: 轨迹 {traj_id} 形状不匹配: {trajectory.shape}，期望 ({train_step}, {n_e}, {n_g})，跳过")
                    continue
            
            trajectories.append(trajectory)
            
        except Exception as e:
            print(f"警告: 加载轨迹 {traj_id} 失败: {e}，跳过")
            continue
    
    if len(trajectories) == 0:
        print("错误: 没有有效的轨迹可以合并")
        return False
    
    print(f"\n成功加载 {len(trajectories)} 个轨迹")
    
    # 堆叠所有轨迹: [num_samples, train_step, n_e, n_g]
    all_trajectories = np.stack(trajectories, axis=0)
    
    print(f"合并后形状: {all_trajectories.shape}")
    print(f"数据类型: {all_trajectories.dtype}")
    print(f"数值范围: [{all_trajectories.min()}, {all_trajectories.max()}]")
    
    # 保存为.npy格式（RL训练所需的格式）
    np.save(output_path, all_trajectories)
    
    data_size_mb = all_trajectories.nbytes / 1024 / 1024
    print(f"\n保存完成: {output_path}")
    print(f"文件大小: {data_size_mb:.2f} MB")
    
    # 保存配置信息
    config_path = output_path.with_suffix('.config.json')
    
    # 确保所有配置值都是 JSON 可序列化的 Python 原生类型
    # 1. 转换 num_trajectories
    config_info['num_trajectories'] = int(len(trajectories))
    
    # 2. 确保 trajectory_ids 是 Python 列表（不是 numpy 数组）
    trajectory_ids_list = trajectory_ids[:len(trajectories)]
    if isinstance(trajectory_ids_list, np.ndarray):
        trajectory_ids_list = trajectory_ids_list.tolist()
    elif not isinstance(trajectory_ids_list, list):
        trajectory_ids_list = list(trajectory_ids_list)
    
    # 3. 确保列表中的元素也是 Python 原生类型（int）
    # 处理 numpy 标量类型
    def to_python_int(x):
        if hasattr(x, 'item'):
            return int(x.item())
        elif isinstance(x, (np.integer, np.int32, np.int64)):
            return int(x)
        else:
            return int(x)
    
    config_info['trajectory_ids'] = [to_python_int(x) for x in trajectory_ids_list]
    
    # 4. 确保 config_info 中的所有值都是 Python 原生类型
    def convert_to_python(obj):
        """递归转换 numpy 类型为 Python 原生类型"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_python(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_python(item) for item in obj]
        else:
            return obj
    
    config_info = convert_to_python(config_info)
    
    with open(config_path, 'w') as f:
        json.dump(config_info, f, indent=2)
    
    print(f"配置信息已保存: {config_path}")
    
    # 评估数据量
    print(f"\n=== 数据量评估 ===")
    print(f"轨迹数量: {len(trajectories)}")
    print(f"每个轨迹步数: {train_step}")
    print(f"总样本步数: {len(trajectories) * train_step:,}")
    
    print(f"\n=== 建议 ===")
    if len(trajectories) < 1000:
        print(f"⚠️  当前数据量 ({len(trajectories)}个轨迹) 可能不足以进行有效的RL训练")
        print(f"建议:")
        print(f"  - 最少需要 1000-2000 个轨迹才能进行基础训练")
        print(f"  - 目标收集 3000 个轨迹以获得更好的训练效果")
        print(f"  - 可以先用当前数据进行初步训练，然后继续收集数据")
    elif len(trajectories) < 2000:
        print(f"✓ 当前数据量 ({len(trajectories)}个轨迹) 可以用于基础RL训练")
        print(f"建议:")
        print(f"  - 可以开始训练，但建议继续收集到 2000-3000 个轨迹")
    else:
        print(f"✓ 当前数据量 ({len(trajectories)}个轨迹) 充足，可以开始RL训练")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='合并路由数据轨迹文件')
    parser.add_argument('--input_dir', type=str, 
                       default='/root/workspace/fastmoe/gates_data/bert_fastmoe_rlopt',
                       help='输入目录（包含轨迹文件和metadata.json）')
    parser.add_argument('--output_path', type=str, default=None,
                       help='输出文件路径（如果为None，使用input_dir/routing_data.merged.npy）')
    
    args = parser.parse_args()
    
    success = merge_routing_trajectories(args.input_dir, args.output_path)
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

