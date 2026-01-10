#!/usr/bin/env python3
"""
准备RL训练：合并数据并更新配置文件

用法:
    python3 prepare_rl_training.py [--input_dir <dir>] [--output_path <path>] [--n_e <n_e>] [--n_g <n_g>]
"""

import sys
import os
import argparse
import json
import re

# 添加fastmoe-RLopt到路径
FASTMOE_RLOPT_ROOT = '/root/workspace/fastmoe-RLopt'
sys.path.insert(0, FASTMOE_RLOPT_ROOT)

def merge_data(input_dir, output_path):
    """合并路由数据轨迹文件"""
    try:
        from scripts.merge_routing_data import merge_routing_trajectories
        return merge_routing_trajectories(input_dir, output_path)
    except Exception as e:
        print(f"合并数据失败: {e}")
        return False

def update_params(data_path, n_e, n_g, device='cuda:0', batch_size=32, ckpt_path=None, result_path=None):
    """更新Params.py配置文件"""
    params_file = os.path.join(FASTMOE_RLOPT_ROOT, 'fmoe', 'Params.py')
    
    with open(params_file, 'r') as f:
        content = f.read()
    
    # 修改配置
    content = re.sub(r"device=\"cpu\"", f'device="{device}"', content)
    content = re.sub(r"device='cpu'", f"device='{device}'", content)
    
    content = re.sub(
        r"data_path='[^']*'",
        f"data_path='{data_path}'",
        content
    )
    
    content = re.sub(r"n_e=\d+", f"n_e={n_e}", content)
    content = re.sub(r"n_g=\d+", f"n_g={n_g}", content)
    
    content = re.sub(r"batch_size=\d+", f"batch_size={batch_size}", content)
    
    if ckpt_path:
        content = re.sub(r"ckpt_path='[^']*'", f"ckpt_path='{ckpt_path}'", content)
        content = re.sub(r'ckpt_path="[^"]*"', f'ckpt_path="{ckpt_path}"', content)
    else:
        content = re.sub(r"ckpt_path='[^']*'", "ckpt_path=None", content)
        content = re.sub(r'ckpt_path="[^"]*"', "ckpt_path=None", content)
    
    # 更新 result_path（支持从 None 或任何值更新）
    if result_path:
        # 先匹配 result_path=None
        content = re.sub(r"result_path=None", f"result_path='{result_path}'", content)
        # 再匹配 result_path='...' 或 result_path="..."
        content = re.sub(r"result_path='[^']*'", f"result_path='{result_path}'", content)
        content = re.sub(r'result_path="[^"]*"', f'result_path="{result_path}"', content)
    else:
        # 如果 result_path 为 None，保持原值或设置为 None
        content = re.sub(r"result_path='[^']*'", "result_path=None", content)
        content = re.sub(r'result_path="[^"]*"', "result_path=None", content)
    
    content = re.sub(r"use_data=\w+", "use_data=True", content)
    
    with open(params_file, 'w') as f:
        f.write(content)
    
    print(f"已更新 {params_file}")
    return True

def main():
    parser = argparse.ArgumentParser(description='准备RL训练：合并数据并更新配置')
    parser.add_argument('--input_dir', type=str,
                       default='/root/workspace/fastmoe/gates_data/bert_fastmoe_rlopt',
                       help='输入目录（包含轨迹文件和metadata.json）')
    parser.add_argument('--output_path', type=str,
                       default='/root/workspace/fastmoe/gates_data/bert_fastmoe_rlopt/routing_data.merged.npy',
                       help='输出文件路径')
    parser.add_argument('--n_e', type=int, default=4, help='每个GPU的expert数量')
    parser.add_argument('--n_g', type=int, default=8, help='GPU数量')
    parser.add_argument('--device', type=str, default='cuda:0', help='训练设备')
    parser.add_argument('--batch_size', type=int, default=32, help='训练batch size')
    parser.add_argument('--ckpt_path', type=str, default=None, help='Checkpoint路径（None表示从头训练）')
    parser.add_argument('--result_path', type=str,
                       default='/root/workspace/fastmoe-RLopt/saved_network/RL_pretrain_from_collected',
                       help='结果保存路径')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("准备RL训练")
    print("=" * 60)
    
    # 1. 合并数据
    print(f"\n1. 合并路由数据...")
    print(f"   输入目录: {args.input_dir}")
    print(f"   输出路径: {args.output_path}")
    
    if not os.path.exists(args.input_dir):
        print(f"错误: 输入目录不存在: {args.input_dir}")
        return 1
    
    if merge_data(args.input_dir, args.output_path):
        print(f"✓ 数据合并成功: {args.output_path}")
    else:
        print(f"✗ 数据合并失败")
        return 1
    
    # 2. 更新配置文件
    print(f"\n2. 更新配置文件...")
    print(f"   数据路径: {args.output_path}")
    print(f"   模型配置: n_e={args.n_e}, n_g={args.n_g}")
    print(f"   训练配置: device={args.device}, batch_size={args.batch_size}")
    print(f"   Checkpoint: {args.ckpt_path if args.ckpt_path else 'None (从头训练)'}")
    print(f"   结果路径: {args.result_path}")
    
    if update_params(args.output_path, args.n_e, args.n_g, args.device, args.batch_size,
                     args.ckpt_path, args.result_path):
        print(f"✓ 配置文件更新成功")
    else:
        print(f"✗ 配置文件更新失败")
        return 1
    
    print(f"\n" + "=" * 60)
    print("准备完成！")
    print("=" * 60)
    print(f"\n下一步：")
    print(f"  运行训练脚本:")
    print(f"    cd {FASTMOE_RLOPT_ROOT}/fmoe")
    print(f"    python3 PPOwithValue.py")
    print(f"\n或者使用训练脚本:")
    print(f"    {FASTMOE_RLOPT_ROOT}/scripts/train_rl_from_collected_data.sh")
    print()
    
    return 0

if __name__ == '__main__':
    sys.exit(main())

