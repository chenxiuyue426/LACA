#!/usr/bin/env python3
"""
训练诊断分析脚本
分析训练效果差的原因：
1. 检查副本创建情况
2. 分析reward组件贡献
3. 检查训练指标趋势
"""

import json
import pandas as pd
import numpy as np
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def analyze_replica_creation(replica_file):
    """分析副本创建情况"""
    print("=" * 80)
    print("1. 副本创建情况分析")
    print("=" * 80)
    
    if not os.path.exists(replica_file):
        print(f"❌ 文件不存在: {replica_file}")
        return None
    
    replica_stats = {
        'total_replicas': [],
        'replicas_per_expert': [],
        'replicas_per_gpu': [],
        'batches': []
    }
    
    with open(replica_file, 'r') as f:
        for line_idx, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                batch_idx = data.get('global_batch_idx', data.get('batch_idx', line_idx))
                
                # 获取layers中的replica_map
                layers = data.get('layers', {})
                if not layers:
                    continue
                
                # 聚合所有layer的副本统计
                batch_total_replicas = []
                batch_replicas_per_expert = []
                batch_replicas_per_gpu = []
                
                for layer_id, layer_data in layers.items():
                    avg_replica_map = layer_data.get('avg_replica_map', [])
                    if not avg_replica_map:
                        continue
                    
                    # avg_replica_map是二维数组: [n_e, n_g]
                    replica_map_array = np.array(avg_replica_map)
                    n_e, n_g = replica_map_array.shape
                    
                    # 计算每个expert的副本数（每行非零元素数）
                    replicas_per_expert = np.sum(replica_map_array > 0.5, axis=1)  # 阈值0.5，因为可能是浮点数
                    
                    # 计算每个GPU的副本数（每列非零元素数）
                    replicas_per_gpu = np.sum(replica_map_array > 0.5, axis=0)
                    
                    # 总副本数
                    total_replicas = np.sum(replica_map_array > 0.5)
                    
                    batch_total_replicas.append(total_replicas)
                    batch_replicas_per_expert.extend(replicas_per_expert.tolist())
                    batch_replicas_per_gpu.extend(replicas_per_gpu.tolist())
                
                if batch_total_replicas:
                    replica_stats['total_replicas'].append(np.mean(batch_total_replicas))
                    replica_stats['replicas_per_expert'].append(np.mean(batch_replicas_per_expert))
                    replica_stats['replicas_per_gpu'].append(np.mean(batch_replicas_per_gpu))
                    replica_stats['batches'].append(batch_idx)
                
            except Exception as e:
                if line_idx <= 5:  # 只打印前几个错误
                    print(f"⚠️  解析第{line_idx}行时出错: {e}")
                continue
    
    if not replica_stats['batches']:
        print("❌ 未能解析任何副本数据")
        return None
    
    # 打印统计信息
    total_replicas = replica_stats['total_replicas']
    if total_replicas:
        print(f"✅ 成功分析了 {len(total_replicas)} 个batch的副本数据")
        print(f"\n📊 副本统计:")
        print(f"   - 平均总副本数: {np.mean(total_replicas):.2f} (最小: {np.min(total_replicas):.0f}, 最大: {np.max(total_replicas):.0f})")
        print(f"   - 平均每个expert的副本数: {np.mean(replica_stats['replicas_per_expert']):.3f}")
        print(f"   - 平均每个GPU的副本数: {np.mean(replica_stats['replicas_per_gpu']):.3f}")
        
        # 检查趋势
        if len(total_replicas) > 10:
            early_mean = np.mean(total_replicas[:len(total_replicas)//3])
            late_mean = np.mean(total_replicas[-len(total_replicas)//3:])
            trend = "增加" if late_mean > early_mean * 1.1 else ("减少" if late_mean < early_mean * 0.9 else "稳定")
            print(f"   - 趋势: {trend} (早期: {early_mean:.1f}, 后期: {late_mean:.1f})")
        
        # 判断是否有足够的副本（理想情况：每个expert有1个副本在原始GPU）
        # 如果平均每个expert的副本数接近1.0，说明几乎没有创建额外副本
        avg_replicas_per_expert = np.mean(replica_stats['replicas_per_expert'])
        if avg_replicas_per_expert < 1.1:
            print(f"\n🚨 严重问题: 平均每个expert的副本数={avg_replicas_per_expert:.3f}，几乎等于1.0")
            print(f"   策略几乎没有创建额外副本！这解释了为什么speedup接近1.0")
            print(f"   建议: 检查策略输出逻辑，确保策略能够创建副本")
        elif avg_replicas_per_expert < 1.5:
            print(f"\n⚠️  警告: 平均每个expert的副本数={avg_replicas_per_expert:.3f}，副本创建不足")
            print(f"   策略可能没有充分利用副本优化")
        else:
            print(f"\n✅ 副本数在合理范围内")
    else:
        print("❌ 未能提取副本统计数据")
    
    return replica_stats


def analyze_reward_components(routing_file):
    """分析reward各组件的贡献"""
    print("\n" + "=" * 80)
    print("2. Reward组件贡献分析")
    print("=" * 80)
    
    if not os.path.exists(routing_file):
        print(f"❌ 文件不存在: {routing_file}")
        return None
    
    reward_components = {
        'speedup': [],
        'speedup_raw': [],
        'load_balance': [],
        'communication': [],
        'replica': [],
        'total': [],
        'latency_rl': [],
        'latency_baseline': [],
        'batches': []
    }
    
    with open(routing_file, 'r') as f:
        for line_idx, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                batch_idx = data.get('global_batch_idx', data.get('batch_idx', line_idx))
                
                # 从batch_stats中提取数据
                batch_stats = data.get('batch_stats', {})
                if batch_stats:
                    reward_components['latency_rl'].append(batch_stats.get('avg_latency_rl', 0))
                    reward_components['latency_baseline'].append(batch_stats.get('avg_latency_baseline', 0))
                    reward_components['speedup_raw'].append(batch_stats.get('avg_speedup', 1.0))
                    reward_components['batches'].append(batch_idx)
                
            except Exception as e:
                if line_idx <= 5:
                    print(f"⚠️  解析第{line_idx}行时出错: {e}")
                continue
    
    if not reward_components['batches']:
        print("❌ 未能解析任何reward数据")
        return None
    
    print(f"✅ 成功分析了 {len(reward_components['batches'])} 个batch的reward数据")
    
    # 分析各组件
    print(f"\n📊 Reward组件统计:")
    
    # Speedup相关
    if reward_components['speedup_raw']:
        speedup_raw = np.array(reward_components['speedup_raw'])
        speedup = np.array(reward_components['speedup']) if reward_components['speedup'] else []
        print(f"\n   🚀 Speedup组件:")
        print(f"      - 原始speedup: 均值={np.mean(speedup_raw):.4f}, 最小={np.min(speedup_raw):.4f}, 最大={np.max(speedup_raw):.4f}")
        print(f"      - Speedup reward: 均值={np.mean(speedup):.4f}, 范围=[{np.min(speedup):.4f}, {np.max(speedup):.4f}]" if len(speedup) > 0 else "")
        
        if np.mean(speedup_raw) < 1.01:
            print(f"      ⚠️  警告: speedup接近1.0，说明策略几乎没有带来加速")
        
        # 加权后的speedup贡献 (beta_speedup=5)
        if len(speedup) > 0:
            weighted_speedup = np.array(speedup) * 5.0
            print(f"      - 加权speedup贡献 (×5): 均值={np.mean(weighted_speedup):.4f}")
    
    # Load balance
    if reward_components['load_balance']:
        lb = np.array(reward_components['load_balance'])
        print(f"\n   ⚖️  Load Balance组件:")
        print(f"      - Load balance reward: 均值={np.mean(lb):.4f}, 范围=[{np.min(lb):.4f}, {np.max(lb):.4f}]")
        weighted_lb = lb * 0.05  # beta_balance=0.05
        print(f"      - 加权load balance贡献 (×0.05): 均值={np.mean(weighted_lb):.4f}")
    
    # Communication
    if reward_components['communication']:
        comm = np.array(reward_components['communication'])
        print(f"\n   📡 Communication组件:")
        print(f"      - Communication reward: 均值={np.mean(comm):.4f}, 范围=[{np.min(comm):.4f}, {np.max(comm):.4f}]")
        weighted_comm = comm * 0.1  # beta_reducecom=0.1
        print(f"      - 加权communication贡献 (×0.1): 均值={np.mean(weighted_comm):.4f}")
    
    # Replica penalty
    if reward_components['replica']:
        replica = np.array(reward_components['replica'])
        print(f"\n   📦 Replica组件:")
        print(f"      - Replica penalty: 均值={np.mean(replica):.4f}, 范围=[{np.min(replica):.4f}, {np.max(replica):.4f}]")
        weighted_replica = replica * 0.1  # beta_replicas=0.1
        print(f"      - 加权replica贡献 (×0.1): 均值={np.mean(weighted_replica):.4f}")
        
        if np.mean(replica) < -1.0:
            print(f"      ⚠️  警告: replica penalty过强，可能抑制副本创建")
    
    # Total reward
    if reward_components['total']:
        total = np.array(reward_components['total'])
        print(f"\n   📈 Total Reward:")
        print(f"      - Total reward: 均值={np.mean(total):.4f}, 范围=[{np.min(total):.4f}, {np.max(total):.4f}]")
        print(f"      - 标准差: {np.std(total):.4f}")
        
        if np.std(total) > 10:
            print(f"      ⚠️  警告: reward波动很大，训练不稳定")
    
    # Latency比较
    if reward_components['latency_rl'] and reward_components['latency_baseline']:
        latency_rl = np.array(reward_components['latency_rl'])
        latency_baseline = np.array(reward_components['latency_baseline'])
        print(f"\n   ⏱️  Latency比较:")
        print(f"      - RL策略延迟: 均值={np.mean(latency_rl):.6f}, 范围=[{np.min(latency_rl):.6f}, {np.max(latency_rl):.6f}]")
        print(f"      - Baseline延迟: 均值={np.mean(latency_baseline):.6f}, 范围=[{np.min(latency_baseline):.6f}, {np.max(latency_baseline):.6f}]")
        actual_speedup = np.mean(latency_baseline) / np.mean(latency_rl) if np.mean(latency_rl) > 1e-6 else 1.0
        print(f"      - 实际加速比: {actual_speedup:.4f}x")
        
        if actual_speedup < 1.01:
            print(f"      ⚠️  严重警告: 实际加速比接近1.0，策略未带来性能提升")
    
    return reward_components


def analyze_training_metrics(metrics_file):
    """分析训练指标趋势"""
    print("\n" + "=" * 80)
    print("3. 训练指标趋势分析")
    print("=" * 80)
    
    if not os.path.exists(metrics_file):
        print(f"❌ 文件不存在: {metrics_file}")
        return None
    
    df = pd.read_csv(metrics_file)
    
    print(f"✅ 成功读取 {len(df)} 条训练记录")
    
    # 分析各指标
    print(f"\n📊 关键指标统计:")
    
    # Expert loss
    if 'expert_loss' in df.columns:
        expert_loss = df['expert_loss'].values
        print(f"\n   🎯 Expert Loss:")
        print(f"      - 均值: {np.mean(expert_loss):.4f}")
        print(f"      - 范围: [{np.min(expert_loss):.4f}, {np.max(expert_loss):.4f}]")
        print(f"      - 标准差: {np.std(expert_loss):.4f}")
        
        # 趋势分析
        if len(expert_loss) > 10:
            early = np.mean(expert_loss[:len(expert_loss)//3])
            late = np.mean(expert_loss[-len(expert_loss)//3:])
            print(f"      - 趋势: 早期={early:.4f}, 后期={late:.4f} ({'下降' if late < early else '上升'})")
    
    # GPU loss
    if 'gpu_loss' in df.columns:
        gpu_loss = df['gpu_loss'].values
        print(f"\n   🎮 GPU Loss:")
        print(f"      - 均值: {np.mean(gpu_loss):.4f}")
        print(f"      - 范围: [{np.min(gpu_loss):.4f}, {np.max(gpu_loss):.4f}]")
        print(f"      - 标准差: {np.std(gpu_loss):.4f}")
    
    # Reward mean
    if 'reward_mean' in df.columns:
        reward_mean = df['reward_mean'].values
        print(f"\n   💰 Reward Mean:")
        print(f"      - 均值: {np.mean(reward_mean):.4f}")
        print(f"      - 范围: [{np.min(reward_mean):.4f}, {np.max(reward_mean):.4f}]")
        print(f"      - 标准差: {np.std(reward_mean):.4f}")
        
        if np.std(reward_mean) > 5:
            print(f"      ⚠️  警告: reward波动很大，训练不稳定")
    
    # Actual speedup
    if 'actual_speedup' in df.columns:
        actual_speedup = df['actual_speedup'].values
        print(f"\n   🚀 Actual Speedup:")
        print(f"      - 均值: {np.mean(actual_speedup):.4f}")
        print(f"      - 范围: [{np.min(actual_speedup):.4f}, {np.max(actual_speedup):.4f}]")
        print(f"      - 标准差: {np.std(actual_speedup):.4f}")
        
        # 趋势分析
        if len(actual_speedup) > 10:
            early = np.mean(actual_speedup[:len(actual_speedup)//3])
            late = np.mean(actual_speedup[-len(actual_speedup)//3:])
            improvement = ((late - early) / early) * 100 if early > 0 else 0
            print(f"      - 趋势: 早期={early:.4f}, 后期={late:.4f}, 变化={improvement:+.2f}%")
            
            if late < early * 1.01:
                print(f"      ⚠️  严重警告: speedup几乎没有提升，策略学习失败")
            elif improvement > 5:
                print(f"      ✅ speedup有明显提升")
            else:
                print(f"      ⚠️  speedup提升不明显")
    
    # Speedup raw
    if 'speedup_raw' in df.columns:
        speedup_raw = df['speedup_raw'].values
        print(f"\n   📈 Speedup Raw:")
        print(f"      - 均值: {np.mean(speedup_raw):.4f}")
        print(f"      - 范围: [{np.min(speedup_raw):.4f}, {np.max(speedup_raw):.4f}]")
    
    return df


def generate_diagnosis_report(replica_stats, reward_components, metrics_df):
    """生成诊断报告"""
    print("\n" + "=" * 80)
    print("4. 综合诊断报告")
    print("=" * 80)
    
    issues = []
    recommendations = []
    
    # 问题1: Speedup接近1.0
    if metrics_df is not None and 'actual_speedup' in metrics_df.columns:
        avg_speedup = np.mean(metrics_df['actual_speedup'].values)
        if avg_speedup < 1.01:
            issues.append("🚨 关键问题: actual_speedup接近1.0，策略几乎没有带来性能提升")
            recommendations.append("增强speedup奖励信号: 使用非线性变换(如log或平方)放大小的speedup改进")
            recommendations.append("检查副本创建逻辑: 确保策略能够创建副本")
    
    # 问题2: 副本数不足
    if replica_stats and replica_stats['total_replicas']:
        avg_replicas = np.mean(replica_stats['total_replicas'])
        if avg_replicas < 50:  # 假设理想值至少50
            issues.append(f"⚠️  副本数可能不足: 平均副本数={avg_replicas:.1f}")
            recommendations.append("降低replica_penalty权重或增加副本创建奖励")
    
    # 问题3: Reward波动大
    if metrics_df is not None and 'reward_mean' in metrics_df.columns:
        reward_std = np.std(metrics_df['reward_mean'].values)
        if reward_std > 5:
            issues.append(f"⚠️  Reward波动很大: 标准差={reward_std:.2f}")
            recommendations.append("调整reward缩放因子，减小reward范围")
            recommendations.append("检查advantage归一化是否正确")
    
    # 问题4: Speedup reward信号弱
    if reward_components and reward_components['speedup']:
        avg_speedup_reward = np.mean(reward_components['speedup'])
        if abs(avg_speedup_reward) < 0.1:
            issues.append(f"⚠️  Speedup reward信号很弱: 均值={avg_speedup_reward:.4f}")
            recommendations.append("增强speedup_reward计算: 使用非线性函数或增加缩放因子")
    
    # 问题5: Replica penalty过强
    if reward_components and reward_components['replica']:
        avg_replica_penalty = np.mean(reward_components['replica'])
        if avg_replica_penalty < -1.0:
            issues.append(f"⚠️  Replica penalty可能过强: 均值={avg_replica_penalty:.4f}")
            recommendations.append("降低beta_replicas权重或调整replica_penalty计算方式")
    
    # 打印问题
    print("\n🔍 发现的问题:")
    if issues:
        for i, issue in enumerate(issues, 1):
            print(f"   {i}. {issue}")
    else:
        print("   ✅ 未发现明显问题")
    
    # 打印建议
    print("\n💡 改进建议:")
    if recommendations:
        unique_recs = list(set(recommendations))  # 去重
        for i, rec in enumerate(unique_recs, 1):
            print(f"   {i}. {rec}")
    else:
        print("   - 继续观察训练过程")
    
    print("\n" + "=" * 80)


def main():
    """主函数"""
    base_dir = "/root/workspace/fastmoe-RLopt/fmoe/saved_finetune/training_metrics"
    
    replica_file = os.path.join(base_dir, "rl_replica_map.jsonl")
    routing_file = os.path.join(base_dir, "rl_routing_data.jsonl")
    metrics_file = os.path.join(base_dir, "training_metrics.csv")
    
    print("🔍 开始训练诊断分析...\n")
    
    # 1. 分析副本创建
    replica_stats = analyze_replica_creation(replica_file)
    
    # 2. 分析reward组件
    reward_components = analyze_reward_components(routing_file)
    
    # 3. 分析训练指标
    metrics_df = analyze_training_metrics(metrics_file)
    
    # 4. 生成综合报告
    generate_diagnosis_report(replica_stats, reward_components, metrics_df)
    
    print("\n✅ 诊断分析完成！")


if __name__ == "__main__":
    main()

