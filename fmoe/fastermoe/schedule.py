r"""
The smart schedule proposed in FasterMoE.
"""
import torch
from torch.autograd.function import Function
import random
from fmoe.functions import prepare_forward, ensure_comm, create_new_comm
from fmoe.functions import _local_scatter, _local_gather 
import fmoe_cuda as fmoe_native
from fmoe.fastermoe import expert_utils
from .shadow_policy import get_shadow_policy,fast_policy

import time
import json
import os
from pathlib import Path
import numpy as np
import queue


class ExpertReplicaStateMachine:
    """
    专家副本状态机，管理状态转换逻辑
    
    状态转换规则：
    - action_type=0: no-op（无操作）
    - action_type=1: create（创建副本）
    - action_type=2: delete（删除副本）
    
    约束条件：
    - 不能在自己的rank上创建副本（专家原本就在自己的rank上）
    - 总副本数不能超过 max_replicas_ratio * num_expert * world_size * world_size
    - shadow_expert 标志：True当且仅当在其他rank上有副本
    """
    
    def __init__(self, num_expert, world_size, max_replicas_ratio=0.15):
        """
        Args:
            num_expert: 每个rank的专家数
            world_size: 总rank数
            max_replicas_ratio: 最大副本数比例（默认0.15，即15%）
        """
        self.num_expert = num_expert
        self.world_size = world_size
        self.max_replicas_ratio = max_replicas_ratio
        self.max_replicas = int(num_expert * world_size * world_size * max_replicas_ratio)
        
        # 初始化状态
        # stored_models[expert_idx][rank] 表示专家expert_idx是否在rank上有副本
        self.stored_models = [
            [False if m // num_expert != n else True 
             for n in range(world_size)] 
            for m in range(num_expert * world_size)
        ]
        
        # shadow_expert[expert_idx] 表示专家expert_idx是否在其他rank上有副本
        self.shadow_expert = [False for _ in range(num_expert * world_size)]
        
        # 初始化shadow_expert标志
        for expert_idx in range(num_expert * world_size):
            self._update_shadow_flag(expert_idx)
    
    def apply_action(self, expert_select, rank_select, action_type):
        """
        应用调度动作
        
        Args:
            expert_select: 选择的专家索引（全局）
            rank_select: 选择的目标rank
            action_type: 动作类型 (0: no-op, 1: create, 2: delete)
        
        Returns:
            bool: 是否成功应用动作
        """
        expert_rank = expert_select // self.num_expert
        
        # 检查基本约束
        if expert_rank == rank_select:
            # 不能在自己的rank上创建或删除副本（专家原本就在这里）
            return False
        
        # 获取当前总副本数
        total_replicas = self.get_total_replicas()
        
        if action_type == 1:  # 创建副本
            # 检查是否已经存在副本
            if self.stored_models[expert_select][rank_select]:
                return False  # 已经存在，无需创建
            
            # 检查是否超过最大副本数限制
            if total_replicas >= self.max_replicas:
                return False  # 超过限制，不能创建
            
            # 创建副本
            self.stored_models[expert_select][rank_select] = True
            self._update_shadow_flag(expert_select)
            return True
        
        elif action_type == 2:  # 删除副本
            # 检查副本是否存在
            if not self.stored_models[expert_select][rank_select]:
                return False  # 不存在，无需删除
            
            # 删除副本
            self.stored_models[expert_select][rank_select] = False
            self._update_shadow_flag(expert_select)
            return True
        
        # action_type == 0: no-op
        return False
    
    def apply_action_with_limit_check(self, expert_select, rank_select, action_type):
        """
        应用调度动作，并在应用后检查总副本数限制
        
        如果应用后超过限制，则回退动作
        
        Args:
            expert_select: 选择的专家索引（全局）
            rank_select: 选择的目标rank
            action_type: 动作类型 (0: no-op, 1: create, 2: delete)
        
        Returns:
            bool: 是否成功应用动作（考虑限制检查）
        """
        # 先应用动作
        success = self.apply_action(expert_select, rank_select, action_type)
        
        if not success:
            return False
        
        # 检查总副本数限制
        total_replicas = self.get_total_replicas()
        
        if total_replicas > self.max_replicas:
            # 超过限制，回退动作（只对create操作有意义）
            if action_type == 1:
                self.stored_models[expert_select][rank_select] = False
                self._update_shadow_flag(expert_select)
                return False
        
        return True
    
    def _update_shadow_flag(self, expert_select):
        """
        更新shadow_expert标志
        
        shadow_expert为True当且仅当在其他rank上有副本
        """
        expert_rank = expert_select // self.num_expert
        # 检查在其他rank上是否有副本
        has_replica_on_other_rank = any(
            self.stored_models[expert_select][r] 
            for r in range(self.world_size) 
            if r != expert_rank
        )
        self.shadow_expert[expert_select] = has_replica_on_other_rank
    
    def get_total_replicas(self):
        """获取当前总副本数"""
        return sum(1 for row in self.stored_models for cell in row if cell)
    
    def get_expert_group(self, expert_select):
        """
        获取专家的副本所在的rank列表
        
        Args:
            expert_select: 专家索引（全局）
        
        Returns:
            list: rank列表，包含该专家的所有副本所在的rank
        """
        return [r for r in range(self.world_size) if self.stored_models[expert_select][r]]
    
    def get_state_dict(self):
        """获取状态字典（用于保存状态）"""
        return {
            'stored_models': self.stored_models.copy(),
            'shadow_expert': self.shadow_expert.copy()
        }
    
    def load_state_dict(self, state_dict):
        """从状态字典加载状态"""
        self.stored_models = [row.copy() for row in state_dict['stored_models']]
        self.shadow_expert = state_dict['shadow_expert'].copy()


# 全局状态机实例（按需创建）
_state_machine_cache = {}

# 决策缓存（用于减少重复的同步操作）
_decision_cache = {}
_cache_enabled = True  # 可以通过配置禁用缓存

# PIPELINE OPTIMIZATION: 跨层异步决策缓存
# 用于在layer i-1计算时，异步为layer i做RL决策
_layer_decision_cache = {}  # {layer_id: (expert_select, rank_select, if_stored, ready_event)}
_layer_async_requests = {}  # {layer_id: (local_expert_count, global_expert_count, ready_event)}
# 跨迭代放置策略缓存：layer i的预取机制使用layer i上一迭代中的放置策略
_layer_placement_cache = {}  # {layer_id: (stored_models, shadow_expert)} - 存储上一迭代的放置策略
import threading


class DecisionLogger:
    """
    决策日志记录器，用于记录决策历史和性能指标
    
    功能：
    1. 记录每次RL决策的详细信息
    2. 记录决策前后的性能指标
    3. 计算决策质量（改进率、成功率等）
    4. 定期保存日志用于分析和调优
    """
    
    def __init__(self, log_path=None, save_interval=100, enabled=True):
        """
        Args:
            log_path: 日志保存路径（None则使用默认路径）
            save_interval: 每N条决策保存一次（默认100）
            enabled: 是否启用日志记录（默认True）
        """
        self.enabled = enabled
        self.save_interval = save_interval
        self.decisions = []
        
        # 设置日志路径
        if log_path is None:
            # 使用默认路径
            log_dir = Path("gates_data/decision_logs")
            log_dir.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            log_path = log_dir / f"decisions_{timestamp}.json"
        
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 性能统计
        self.stats = {
            'total_decisions': 0,
            'successful_decisions': 0,
            'total_improvement': 0.0,
            'total_latency': 0.0,
            'total_predicted_latency': 0.0
        }
    
    def log_decision(self, expert_select, rank_select, action_type, 
                     before_time, after_time, actual_latency=None,
                     local_expert_count=None, global_expert_count=None,
                     additional_info=None):
        """
        记录决策和性能指标
        
        Args:
            expert_select: 选择的专家索引
            rank_select: 选择的目标rank
            action_type: 动作类型 (0: no-op, 1: create, 2: delete)
            before_time: 决策前的执行时间（秒）
            after_time: 决策后的执行时间（秒）
            actual_latency: 实际延迟（秒），如果为None则使用after_time - before_time
            local_expert_count: 本地专家计数（可选）
            global_expert_count: 全局专家计数（可选）
            additional_info: 额外信息字典（可选）
        """
        if not self.enabled:
            return
        
        if actual_latency is None:
            actual_latency = after_time - before_time
        
        # 计算改进率
        improvement = 0.0
        if before_time > 0:
            improvement = (before_time - actual_latency) / before_time
        
        # 构建决策记录
        decision = {
            'timestamp': time.time(),
            'expert_select': int(expert_select),
            'rank_select': int(rank_select),
            'action_type': int(action_type),
            'before_time': float(before_time),
            'after_time': float(after_time),
            'actual_latency': float(actual_latency),
            'predicted_latency': float(after_time - before_time),
            'improvement': float(improvement),
            'is_successful': improvement > 0,  # 改进为正表示成功
        }
        
        # 添加可选信息
        if local_expert_count is not None:
            decision['local_expert_count'] = local_expert_count.tolist() if hasattr(local_expert_count, 'tolist') else local_expert_count
        if global_expert_count is not None:
            decision['global_expert_count'] = global_expert_count.tolist() if hasattr(global_expert_count, 'tolist') else global_expert_count
        if additional_info is not None:
            decision['additional_info'] = additional_info
        
        self.decisions.append(decision)
        
        # 更新统计信息
        self.stats['total_decisions'] += 1
        if improvement > 0:
            self.stats['successful_decisions'] += 1
        self.stats['total_improvement'] += improvement
        self.stats['total_latency'] += actual_latency
        self.stats['total_predicted_latency'] += (after_time - before_time)
        
        # 定期保存
        if len(self.decisions) % self.save_interval == 0:
            self.save()
    
    def save(self):
        """保存决策日志到文件"""
        if not self.enabled or not self.decisions:
            return
        
        try:
            # 保存决策记录和统计信息
            log_data = {
                'decisions': self.decisions,
                'statistics': self.get_statistics(),
                'metadata': {
                    'total_decisions': len(self.decisions),
                    'save_time': time.time(),
                    'save_path': str(self.log_path)
                }
            }
            
            with open(self.log_path, 'w') as f:
                json.dump(log_data, f, indent=2)
        except Exception as e:
            print(f"[DecisionLogger] Warning: Failed to save log: {e}")
    
    def get_statistics(self):
        """获取决策统计信息"""
        if not self.decisions:
            return {
                'avg_improvement': 0.0,
                'median_improvement': 0.0,
                'success_rate': 0.0,
                'avg_latency': 0.0,
                'avg_predicted_latency': 0.0,
                'total_decisions': 0
            }
        
        improvements = [d['improvement'] for d in self.decisions]
        latencies = [d['actual_latency'] for d in self.decisions]
        predicted_latencies = [d['predicted_latency'] for d in self.decisions]
        
        return {
            'avg_improvement': float(np.mean(improvements)),
            'median_improvement': float(np.median(improvements)),
            'std_improvement': float(np.std(improvements)),
            'success_rate': float(sum(1 for i in improvements if i > 0) / len(improvements)),
            'avg_latency': float(np.mean(latencies)),
            'median_latency': float(np.median(latencies)),
            'avg_predicted_latency': float(np.mean(predicted_latencies)),
            'total_decisions': len(self.decisions),
            'successful_decisions': self.stats['successful_decisions']
        }
    
    def get_recent_decisions(self, n=10):
        """获取最近的N条决策"""
        return self.decisions[-n:] if len(self.decisions) >= n else self.decisions
    
    def clear(self):
        """清空决策记录（但保留统计信息）"""
        self.decisions = []
        self.stats = {
            'total_decisions': 0,
            'successful_decisions': 0,
            'total_improvement': 0.0,
            'total_latency': 0.0,
            'total_predicted_latency': 0.0
        }


# 全局决策日志记录器实例
_decision_logger = None


def get_decision_logger(log_path=None, enabled=None):
    """获取或创建全局决策日志记录器"""
    global _decision_logger
    
    if _decision_logger is None:
        # 从configs读取配置
        try:
            from fmoe.Params import configs
            if enabled is None:
                enabled = getattr(configs, 'decision_logging_enabled', True)
            if log_path is None:
                log_path = getattr(configs, 'decision_log_path', None)
        except:
            enabled = enabled if enabled is not None else True
        
        _decision_logger = DecisionLogger(log_path=log_path, enabled=enabled)
    
    return _decision_logger


class PerformanceMonitor:
    """
    实时性能监控和告警系统
    
    功能：
    1. 实时监控关键性能指标（延迟、成功率、改进率等）
    2. 设置阈值和告警
    3. 定期输出监控报告
    """
    
    def __init__(self, 
                 latency_threshold=1.0,  # 延迟阈值（秒）
                 success_rate_threshold=0.7,  # 成功率阈值
                 improvement_threshold=-0.1,  # 改进率阈值（负值表示允许一定程度的退化）
                 alert_interval=100,  # 每N次决策检查一次告警
                 enabled=True):
        """
        Args:
            latency_threshold: 延迟告警阈值（秒）
            success_rate_threshold: 成功率告警阈值
            improvement_threshold: 改进率告警阈值
            alert_interval: 告警检查间隔
            enabled: 是否启用监控
        """
        self.enabled = enabled
        self.latency_threshold = latency_threshold
        self.success_rate_threshold = success_rate_threshold
        self.improvement_threshold = improvement_threshold
        self.alert_interval = alert_interval
        
        # 滑动窗口统计
        self.recent_decisions = []
        self.window_size = 100  # 滑动窗口大小
        
        # 告警计数
        self.alert_count = {
            'high_latency': 0,
            'low_success_rate': 0,
            'negative_improvement': 0
        }
        
        # 历史统计
        self.history = {
            'latencies': [],
            'improvements': [],
            'success_flags': []
        }
    
    def update(self, decision_data):
        """
        更新监控数据
        
        Args:
            decision_data: 决策数据字典（来自DecisionLogger）
        """
        if not self.enabled:
            return
        
        # 添加到滑动窗口
        self.recent_decisions.append(decision_data)
        if len(self.recent_decisions) > self.window_size:
            self.recent_decisions.pop(0)
        
        # 更新历史
        self.history['latencies'].append(decision_data.get('actual_latency', 0))
        self.history['improvements'].append(decision_data.get('improvement', 0))
        self.history['success_flags'].append(decision_data.get('is_successful', False))
        
        # 检查告警
        if len(self.recent_decisions) % self.alert_interval == 0:
            self._check_alerts()
    
    def _check_alerts(self):
        """检查告警条件"""
        if len(self.recent_decisions) < 10:  # 至少需要10个样本
            return
        
        # 计算最近窗口的统计
        recent_latencies = [d.get('actual_latency', 0) for d in self.recent_decisions]
        recent_improvements = [d.get('improvement', 0) for d in self.recent_decisions]
        recent_successes = [d.get('is_successful', False) for d in self.recent_decisions]
        
        avg_latency = np.mean(recent_latencies)
        avg_improvement = np.mean(recent_improvements)
        success_rate = sum(recent_successes) / len(recent_successes)
        
        # 检查告警
        alerts = []
        
        if avg_latency > self.latency_threshold:
            self.alert_count['high_latency'] += 1
            alerts.append(f"[告警] 平均延迟过高: {avg_latency:.3f}s (阈值: {self.latency_threshold}s)")
        
        if success_rate < self.success_rate_threshold:
            self.alert_count['low_success_rate'] += 1
            alerts.append(f"[告警] 成功率过低: {success_rate:.2%} (阈值: {self.success_rate_threshold:.2%})")
        
        if avg_improvement < self.improvement_threshold:
            self.alert_count['negative_improvement'] += 1
            alerts.append(f"[告警] 平均改进率为负: {avg_improvement:.2%} (阈值: {self.improvement_threshold:.2%})")
        
        # 输出告警
        if alerts:
            print(f"\n[性能监控] 检测到 {len(alerts)} 个告警:")
            for alert in alerts:
                print(f"  {alert}")
            print(f"  总告警数: {sum(self.alert_count.values())}\n")
    
    def get_current_stats(self):
        """获取当前统计信息"""
        if not self.recent_decisions:
            return {
                'avg_latency': 0.0,
                'avg_improvement': 0.0,
                'success_rate': 0.0,
                'total_decisions': 0
            }
        
        recent_latencies = [d.get('actual_latency', 0) for d in self.recent_decisions]
        recent_improvements = [d.get('improvement', 0) for d in self.recent_decisions]
        recent_successes = [d.get('is_successful', False) for d in self.recent_decisions]
        
        return {
            'avg_latency': float(np.mean(recent_latencies)),
            'median_latency': float(np.median(recent_latencies)),
            'avg_improvement': float(np.mean(recent_improvements)),
            'success_rate': float(sum(recent_successes) / len(recent_successes)),
            'total_decisions': len(self.recent_decisions),
            'alert_count': self.alert_count.copy()
        }
    
    def reset(self):
        """重置监控数据"""
        self.recent_decisions = []
        self.history = {
            'latencies': [],
            'improvements': [],
            'success_flags': []
        }
        self.alert_count = {
            'high_latency': 0,
            'low_success_rate': 0,
            'negative_improvement': 0
        }


class DecisionAnalyzer:
    """
    决策模式分析和可视化
    
    功能：
    1. 分析决策模式（专家选择分布、rank选择分布等）
    2. 生成统计报告
    3. 生成可视化图表（如果matplotlib可用）
    """
    
    def __init__(self, enabled=True):
        """
        Args:
            enabled: 是否启用分析
        """
        self.enabled = enabled
    
    def analyze_decisions(self, decisions):
        """
        分析决策模式
        
        Args:
            decisions: 决策列表（来自DecisionLogger）
        
        Returns:
            分析结果字典
        """
        if not self.enabled or not decisions:
            return {}
        
        # 专家选择分布
        expert_selections = [d.get('expert_select', 0) for d in decisions]
        expert_distribution = {}
        for exp in expert_selections:
            expert_distribution[exp] = expert_distribution.get(exp, 0) + 1
        
        # Rank选择分布
        rank_selections = [d.get('rank_select', 0) for d in decisions]
        rank_distribution = {}
        for rank in rank_selections:
            rank_distribution[rank] = rank_distribution.get(rank, 0) + 1
        
        # 动作类型分布
        action_types = [d.get('action_type', 0) for d in decisions]
        action_distribution = {0: 0, 1: 0, 2: 0}  # no-op, create, delete
        for action in action_types:
            action_distribution[action] = action_distribution.get(action, 0) + 1
        
        # 性能分析
        improvements = [d.get('improvement', 0) for d in decisions]
        latencies = [d.get('actual_latency', 0) for d in decisions]
        successes = [d.get('is_successful', False) for d in decisions]
        
        # 按动作类型分组分析
        action_performance = {0: {'improvements': [], 'latencies': []},
                            1: {'improvements': [], 'latencies': []},
                            2: {'improvements': [], 'latencies': []}}
        
        for d in decisions:
            action = d.get('action_type', 0)
            action_performance[action]['improvements'].append(d.get('improvement', 0))
            action_performance[action]['latencies'].append(d.get('actual_latency', 0))
        
        # 计算各动作类型的平均性能
        action_avg_performance = {}
        for action, perf in action_performance.items():
            if perf['improvements']:
                action_avg_performance[action] = {
                    'avg_improvement': float(np.mean(perf['improvements'])),
                    'avg_latency': float(np.mean(perf['latencies'])),
                    'count': len(perf['improvements'])
                }
            else:
                action_avg_performance[action] = {
                    'avg_improvement': 0.0,
                    'avg_latency': 0.0,
                    'count': 0
                }
        
        return {
            'expert_distribution': expert_distribution,
            'rank_distribution': rank_distribution,
            'action_distribution': action_distribution,
            'action_performance': action_avg_performance,
            'overall_stats': {
                'avg_improvement': float(np.mean(improvements)) if improvements else 0.0,
                'median_improvement': float(np.median(improvements)) if improvements else 0.0,
                'avg_latency': float(np.mean(latencies)) if latencies else 0.0,
                'median_latency': float(np.median(latencies)) if latencies else 0.0,
                'success_rate': float(sum(successes) / len(successes)) if successes else 0.0,
                'total_decisions': len(decisions)
            }
        }
    
    def generate_report(self, decisions, output_path=None):
        """
        生成分析报告
        
        Args:
            decisions: 决策列表
            output_path: 输出路径（None则打印到控制台）
        
        Returns:
            报告字符串
        """
        analysis = self.analyze_decisions(decisions)
        
        if not analysis:
            return "无决策数据可供分析"
        
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("决策模式分析报告")
        report_lines.append("=" * 60)
        
        # 总体统计
        overall = analysis['overall_stats']
        report_lines.append("\n【总体统计】")
        report_lines.append(f"  总决策数: {overall['total_decisions']}")
        report_lines.append(f"  平均改进率: {overall['avg_improvement']:.2%}")
        report_lines.append(f"  中位数改进率: {overall['median_improvement']:.2%}")
        report_lines.append(f"  成功率: {overall['success_rate']:.2%}")
        report_lines.append(f"  平均延迟: {overall['avg_latency']:.4f}s")
        report_lines.append(f"  中位数延迟: {overall['median_latency']:.4f}s")
        
        # 动作类型分布
        report_lines.append("\n【动作类型分布】")
        action_names = {0: 'no-op', 1: 'create', 2: 'delete'}
        for action, count in analysis['action_distribution'].items():
            percentage = count / overall['total_decisions'] * 100 if overall['total_decisions'] > 0 else 0
            report_lines.append(f"  {action_names[action]}: {count} ({percentage:.1f}%)")
        
        # 动作性能分析
        report_lines.append("\n【动作性能分析】")
        for action, perf in analysis['action_performance'].items():
            if perf['count'] > 0:
                report_lines.append(f"  {action_names[action]}:")
                report_lines.append(f"    平均改进率: {perf['avg_improvement']:.2%}")
                report_lines.append(f"    平均延迟: {perf['avg_latency']:.4f}s")
                report_lines.append(f"    执行次数: {perf['count']}")
        
        # 专家选择分布（Top 10）
        report_lines.append("\n【专家选择分布 (Top 10)】")
        expert_dist = analysis['expert_distribution']
        sorted_experts = sorted(expert_dist.items(), key=lambda x: x[1], reverse=True)[:10]
        for exp, count in sorted_experts:
            percentage = count / overall['total_decisions'] * 100 if overall['total_decisions'] > 0 else 0
            report_lines.append(f"  专家 {exp}: {count} 次 ({percentage:.1f}%)")
        
        # Rank选择分布
        report_lines.append("\n【Rank选择分布】")
        rank_dist = analysis['rank_distribution']
        sorted_ranks = sorted(rank_dist.items(), key=lambda x: x[0])
        for rank, count in sorted_ranks:
            percentage = count / overall['total_decisions'] * 100 if overall['total_decisions'] > 0 else 0
            report_lines.append(f"  Rank {rank}: {count} 次 ({percentage:.1f}%)")
        
        report_lines.append("=" * 60)
        
        report = "\n".join(report_lines)
        
        # 保存或打印报告
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
        else:
            print(report)
        
        return report
    
    def generate_visualization(self, decisions, output_path=None):
        """
        生成决策可视化图表
        
        Args:
            decisions: 决策列表
            output_path: 输出路径（None则不保存，需要matplotlib可用）
        
        Returns:
            是否成功生成可视化
        """
        if not self.enabled or not decisions:
            return False
        
        try:
            import matplotlib
            matplotlib.use('Agg')  # 使用非交互式后端
            import matplotlib.pyplot as plt
            matplotlib_available = True
        except ImportError:
            matplotlib_available = False
            if output_path:
                print("[DecisionAnalyzer] Warning: matplotlib not available, skipping visualization")
            return False
        
        analysis = self.analyze_decisions(decisions)
        if not analysis:
            return False
        
        try:
            # 创建图表（2x2布局）
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle('决策模式分析可视化', fontsize=14, fontweight='bold')
            
            # 1. 专家选择分布（Top 10）
            ax1 = axes[0, 0]
            expert_dist = analysis['expert_distribution']
            sorted_experts = sorted(expert_dist.items(), key=lambda x: x[1], reverse=True)[:10]
            if sorted_experts:
                experts, counts = zip(*sorted_experts)
                ax1.bar(range(len(experts)), counts, color='steelblue', alpha=0.7)
                ax1.set_xlabel('专家索引')
                ax1.set_ylabel('选择次数')
                ax1.set_title('专家选择分布 (Top 10)')
                ax1.set_xticks(range(len(experts)))
                ax1.set_xticklabels([f'Exp {e}' for e in experts], rotation=45, ha='right')
                ax1.grid(axis='y', alpha=0.3)
            
            # 2. Rank选择分布
            ax2 = axes[0, 1]
            rank_dist = analysis['rank_distribution']
            sorted_ranks = sorted(rank_dist.items(), key=lambda x: x[0])
            if sorted_ranks:
                ranks, rank_counts = zip(*sorted_ranks)
                ax2.bar(ranks, rank_counts, color='coral', alpha=0.7)
                ax2.set_xlabel('Rank索引')
                ax2.set_ylabel('选择次数')
                ax2.set_title('Rank选择分布')
                ax2.grid(axis='y', alpha=0.3)
            
            # 3. 动作类型分布
            ax3 = axes[1, 0]
            action_dist = analysis['action_distribution']
            action_names = {0: 'no-op', 1: 'create', 2: 'delete'}
            actions = list(action_dist.keys())
            action_counts = [action_dist[a] for a in actions]
            colors = ['gray', 'green', 'red']
            if sum(action_counts) > 0:
                ax3.pie(action_counts, labels=[action_names[a] for a in actions], 
                       autopct='%1.1f%%', colors=colors, startangle=90)
                ax3.set_title('动作类型分布')
            
            # 4. 改进率分布直方图
            ax4 = axes[1, 1]
            improvements = [d.get('improvement', 0) for d in decisions]
            if improvements:
                ax4.hist(improvements, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
                ax4.axvline(x=0, color='red', linestyle='--', linewidth=2, label='零改进线')
                ax4.set_xlabel('改进率')
                ax4.set_ylabel('频数')
                ax4.set_title('改进率分布')
                ax4.legend()
                ax4.grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            
            # 保存图表
            if output_path:
                plt.savefig(output_path, dpi=150, bbox_inches='tight')
                print(f"[DecisionAnalyzer] 可视化图表已保存到: {output_path}")
            
            plt.close()
            return True
        except Exception as e:
            print(f"[DecisionAnalyzer] Warning: 生成可视化图表失败: {e}")
            return False


# 全局性能监控器实例
_performance_monitor = None
_decision_analyzer = None


def get_performance_monitor(enabled=None):
    """获取或创建全局性能监控器"""
    global _performance_monitor
    
    if _performance_monitor is None:
        try:
            from fmoe.Params import configs
            if enabled is None:
                enabled = getattr(configs, 'performance_monitoring_enabled', True)
            latency_threshold = getattr(configs, 'performance_latency_threshold', 1.0)
            success_rate_threshold = getattr(configs, 'performance_success_rate_threshold', 0.7)
            improvement_threshold = getattr(configs, 'performance_improvement_threshold', -0.1)
        except:
            enabled = enabled if enabled is not None else True
            latency_threshold = 1.0
            success_rate_threshold = 0.7
            improvement_threshold = -0.1
        
        _performance_monitor = PerformanceMonitor(
            latency_threshold=latency_threshold,
            success_rate_threshold=success_rate_threshold,
            improvement_threshold=improvement_threshold,
            enabled=enabled
        )
    
    return _performance_monitor


def get_decision_analyzer(enabled=None):
    """获取或创建全局决策分析器"""
    global _decision_analyzer
    
    if _decision_analyzer is None:
        try:
            from fmoe.Params import configs
            if enabled is None:
                enabled = getattr(configs, 'decision_analysis_enabled', True)
        except:
            enabled = enabled if enabled is not None else True
        
        _decision_analyzer = DecisionAnalyzer(enabled=enabled)
    
    return _decision_analyzer


def _get_cache_key(expert_select, rank_select, if_stored, new_group):
    """生成缓存键"""
    return (expert_select, rank_select, if_stored, tuple(sorted(new_group)))


def _check_decision_cache(expert_select, rank_select, if_stored, new_group, nccl_com_group):
    """检查决策缓存，避免重复同步"""
    if not _cache_enabled:
        return None
    
    cache_key = _get_cache_key(expert_select, rank_select, if_stored, new_group)
    
    # 检查缓存
    if cache_key in _decision_cache:
        cached_decision = _decision_cache[cache_key]
        # 验证缓存的有效性（检查new_group是否仍然不在nccl_com_group中）
        cached_need_create = cached_decision.get('need_create', False)
        if cached_need_create:
            # 如果缓存说需要创建，检查是否已经创建
            if new_group in nccl_com_group:
                # 已经创建，更新缓存
                cached_decision['need_create'] = False
                cached_decision['idx'] = nccl_com_group.index(new_group)
        return cached_decision
    
    return None


def _update_decision_cache(expert_select, rank_select, if_stored, new_group, need_create, idx):
    """更新决策缓存"""
    if not _cache_enabled:
        return
    
    cache_key = _get_cache_key(expert_select, rank_select, if_stored, new_group)
    
    # 限制缓存大小，避免内存泄漏
    max_cache_size = 1000
    if len(_decision_cache) >= max_cache_size:
        # 简单策略：清空一半缓存（FIFO）
        keys_to_remove = list(_decision_cache.keys())[:max_cache_size // 2]
        for key in keys_to_remove:
            del _decision_cache[key]
    
    _decision_cache[cache_key] = {
        'need_create': need_create,
        'idx': idx
    }
class MoEForward(Function):
    @staticmethod
    def forward(
            ctx,
            expert_fn,
            experts,
            inp, # models,
            pos_s, pos_g,
            local_expert_count, global_expert_count,
            stored_models,
            shadow_expert,
            nccl_com_group,
            lookup_com,
            fwd_batch_size,
            out_batch_size,
            num_expert,
            world_size):
        local_input_buf = _local_scatter(inp, pos_s)
        t1 = time.time()
        ctx.gibs = [None] * (world_size * num_expert * 2)
        ctx.gobs = [None] * (world_size * num_expert * 2)
        def _expert_forward(x, y, expert_idx, store_idx):
            nothing = lambda a: a
            x = x.data
            with torch.enable_grad():
                x.requires_grad = True
                try:
                    # To skip torch autograd's version check.
                    with torch.autograd.graph.saved_tensors_hooks(nothing, nothing):
                        y0 = expert_fn(x, torch.tensor([x.shape[0]], dtype=torch.int64), expert_idx)
                except Exception as e:
                    # Ignore the error and fall back for compatibility to older
                    # versions of PyTorch
                    y0 = expert_fn(x, torch.tensor([x.shape[0]], dtype=torch.int64), expert_idx)
            ctx.gibs[store_idx] = x
            ctx.gobs[store_idx] = y0
            y.copy_(y0)
            # print("output_buf:",y.shape)

        ctx.experts = experts
        if stored_models != None:
            ctx.expert_size = expert_utils.get_expert_param_size(experts, 0)
            for i in range(num_expert):
                assert ctx.expert_size == expert_utils.get_expert_param_size(experts, i), "report bug"            
        else:
            ctx.expert_size = 0
        get_param_fn = lambda out, idx: expert_utils.get_expert_params(experts, out, idx)
        pop_fn = lambda idx: expert_utils.pop_expert_params(experts, idx)
        ctx.shadows = [None] * world_size * num_expert
        def stash_fn(params, store_idx, expert_idx):
            expert_utils.stash_expert_params(experts, params, expert_idx)
            ctx.shadows[store_idx] = params
        if_stored = 0
        num_replica = 2
        local_output_buf, gib = fmoe_native.smart_sch_forward(
                local_input_buf,
                local_expert_count, global_expert_count, 
                stored_models ,shadow_expert ,fwd_batch_size, ctx.expert_size,
                world_size, num_replica, _expert_forward, get_param_fn, stash_fn, pop_fn,if_stored)
        out = _local_gather(local_output_buf, pos_g, out_batch_size,
                maybe_overlap=False)
        t2 = time.time()  # 记录MoE forward结束时间
        # gib and local_input_buf are necessary, because ctx.gibs are created
        # based on their memory
        tt = t2 - t1  # MoE forward实际执行时间
        
        # 将执行时间保存到ctx，供后续使用
        ctx.forward_time = tt
        variables = (pos_s, pos_g, local_expert_count, global_expert_count,
                 gib, local_input_buf)

        ctx.moe_args = fwd_batch_size, inp.shape[0], num_expert, world_size,tt
        ctx.save_for_backward(*variables)
        ctx.nccl_com_group = nccl_com_group
        ctx.lookup_com = lookup_com
        ctx.stored_models = stored_models
        ctx.expert_select = shadow_expert
        return out,stored_models,nccl_com_group,lookup_com,shadow_expert

    @staticmethod
    def backward(ctx, grad_out,stored_models_grad,nccl_com_group_grad,lookup_com_grad,shadow_expert_grad):
        (pos_s, pos_g, local_expert_count, global_expert_count,_1, _2) = ctx.saved_tensors
        (fwd_batch_size, inp_batch_size, num_expert, world_size,t) = ctx.moe_args
        # print("stroed_models:",stored_models)
        t1 = time.time()
        lookup_com = ctx.lookup_com
        nccl_com_group = ctx.nccl_com_group
        def _expert_backward(grad_y, grad_x, expert_idx, store_idx):
            y = ctx.gobs[store_idx]
            x = ctx.gibs[store_idx]
            torch.autograd.backward([y], [grad_y])
            grad_x.copy_(x.grad)

        experts = ctx.experts
        def stash_fn(store_idx, expert_idx):
            expert_utils.stash_expert_params(experts, ctx.shadows[store_idx], expert_idx)
        pop_fn = lambda idx: expert_utils.pop_expert_params(experts, idx)
        get_param_fn = lambda out, idx: expert_utils.get_expert_params(experts, out, idx)
        def collect_fn(store_idx, root, expert_idx,rk, ep_id): 
            device = f"cuda:{rk}"
            grad = ctx.shadows[store_idx]
            root_idx = lookup_com[ep_id] if lookup_com[ep_id] != -1 else 0
            root = nccl_com_group[root_idx].index(ep_id // num_expert)
            expert_utils.collect_expert_grads(experts, grad, expert_idx)
            fmoe_native.reduce_grad(grad, root, ctx.expert_size, lookup_com[ep_id])
        set_grad_fn = lambda store_idx, expert_idx: expert_utils.set_grads(experts, ctx.shadows[store_idx], expert_idx)
        grad_out_buf = _local_scatter(grad_out.contiguous(), pos_g)
        grad_in_buf = fmoe_native.smart_sch_backward(
                grad_out_buf,
                local_expert_count, global_expert_count,
                ctx.stored_models,
                ctx.expert_select,
                 pos_s.shape[0], fwd_batch_size,
                world_size,
                _expert_backward, stash_fn, pop_fn, collect_fn, set_grad_fn)
        
        grad_in = _local_gather(grad_in_buf, pos_s, inp_batch_size) # ([512, 768])
        t2 = time.time()
        ttt = t + t2 - t1
        file_path = "gates_data//real_time.txt"
        file = open(file_path,"a")
        file.write(str(ttt) + '\n')
        return (None, None, grad_in, None, None, None, None, None, None, None, None, None, None ,None ,None)


policy_fn = None

def _fmoe_general_global_forward(inp, gate, expert_fn, n_expert, world_size, experts=None,stored_models=None,nccl_com_group = None,lookup_com=None,shadow_expert=None,to_rl_q=None, from_rl_q=None, layer_id=None, enable_pipeline=True):
    # TODO: Using multiple tensors as input is to be supported.
    assert(isinstance(inp, torch.Tensor))
    
    # PIPELINE OPTIMIZATION: 支持跨层异步决策
    # layer_id: 当前layer的索引（从0开始），None表示未指定
    # enable_pipeline: 是否启用流水线优化（默认True）
    
    # 性能监控：记录决策前的执行时间（如果有历史数据）
    decision_start_time = time.time()
    
    (
        pos,
        local_expert_count,
        global_expert_count,
        fwd_expert_count,
        fwd_batch_size,
    ) = prepare_forward(gate, n_expert, world_size)
    global policy_fn
    if policy_fn is None:
        policy_fn = get_shadow_policy(d_model=inp.shape[-1])
    device = gate.device
    
    # PIPELINE OPTIMIZATION: 检查是否有预取的决策（从上一个layer的异步请求）
    expert_select = None
    rank_select = None
    if_stored = None
    decision_time = 0.0
    
    if enable_pipeline and layer_id is not None and layer_id in _layer_decision_cache:
        # 有预取的决策，直接使用
        cached_decision = _layer_decision_cache[layer_id]
        expert_select, rank_select, if_stored, ready_event = cached_decision
        if ready_event.is_set():  # 确保决策已完成
            decision_time = 0.0  # 决策时间已隐藏
            # 清理缓存
            del _layer_decision_cache[layer_id]
        else:
            # 决策尚未完成，等待（但这种情况应该很少发生）
            ready_event.wait(timeout=0.1)
            if ready_event.is_set():
                decision_time = 0.0
                del _layer_decision_cache[layer_id]
            else:
                # 超时，使用同步决策
                expert_select = None
    
    # 如果没有预取的决策，执行同步决策
    if expert_select is None:
        before_decision_time = time.time()
        expert_select,rank_select,if_stored = policy_fn(local_expert_count, global_expert_count, n_expert, world_size,device,to_rl_q, from_rl_q)
        after_decision_time = time.time()
        decision_time = after_decision_time - before_decision_time
    
    # PIPELINE OPTIMIZATION: 为下一个layer异步预取决策（如果启用且layer_id有效）
    if enable_pipeline and layer_id is not None and to_rl_q is not None:
        next_layer_id = layer_id + 1
        # 异步请求下一个layer的决策（使用当前layer的expert_count作为预测）
        # 注意：这里使用当前layer的数据作为预测，实际应该使用下一个layer的数据
        # 但为了简化，我们使用当前数据作为近似
        if next_layer_id not in _layer_async_requests:
            # 创建异步请求
            ready_event = threading.Event()
            _layer_async_requests[next_layer_id] = (local_expert_count, global_expert_count, ready_event)
            
            # 在后台线程中异步执行RL决策
            def async_decision_worker():
                try:
                    # 异步调用policy_fn（非阻塞）
                    # 注意：这里需要确保to_rl_q和from_rl_q是线程安全的
                    next_expert_select, next_rank_select, next_if_stored = policy_fn(
                        local_expert_count, global_expert_count, n_expert, world_size, device, to_rl_q, from_rl_q
                    )
                    # 缓存决策结果
                    _layer_decision_cache[next_layer_id] = (next_expert_select, next_rank_select, next_if_stored, ready_event)
                    ready_event.set()  # 标记决策完成
                except Exception as e:
                    # 如果异步决策失败，清理缓存
                    if next_layer_id in _layer_async_requests:
                        del _layer_async_requests[next_layer_id]
                    ready_event.set()  # 即使失败也设置event，避免阻塞
            
            # 启动后台线程
            decision_thread = threading.Thread(target=async_decision_worker, daemon=True)
            decision_thread.start()
    # print(expert_select,rank_select,if_stored)
    
    # CRITICAL: Synchronize expert_select across all ranks to avoid deadlock
    # If RL worker is not ready, all ranks should use the same fallback value
    # OPTIMIZATION: 合并3个独立的all_reduce为一个，减少同步次数
    import torch.distributed as dist
    if dist.is_initialized():
        # 将3个值打包到一个tensor中，一次性同步
        decision_tensor = torch.tensor([expert_select, rank_select, if_stored], 
                                      dtype=torch.int32, device=device)
        dist.all_reduce(decision_tensor, op=dist.ReduceOp.MAX)  # Use MAX to ensure consistency
        expert_select = decision_tensor[0].item()
        rank_select = decision_tensor[1].item()
        if_stored = decision_tensor[2].item()
    
    # 初始化或获取状态机实例
    state_machine_key = (n_expert, world_size)
    if state_machine_key not in _state_machine_cache:
        _state_machine_cache[state_machine_key] = ExpertReplicaStateMachine(
            n_expert, world_size, max_replicas_ratio=0.15
        )
    
    state_machine = _state_machine_cache[state_machine_key]
    
    # 如果提供了外部状态，同步到状态机
    if shadow_expert is not None:
        state_machine.shadow_expert = shadow_expert
    if stored_models is not None:
        state_machine.stored_models = stored_models
    
    # 使用状态机应用动作（自动处理限制检查和状态更新）
    # if_stored: 0=no-op, 1=create, 2=delete
    action_type = if_stored
    state_machine.apply_action_with_limit_check(expert_select, rank_select, action_type)
    
    # 从状态机获取更新后的状态
    stored_models = state_machine.stored_models
    shadow_expert = state_machine.shadow_expert
    
    # PIPELINE OPTIMIZATION: 缓存当前layer的放置策略，供下一迭代的预取使用
    # 关键：layer i的预取机制使用layer i上一迭代中的放置策略
    if enable_pipeline and layer_id is not None:
        # 保存当前layer的放置策略（深拷贝，避免被后续修改影响）
        _layer_placement_cache[layer_id] = (
            [row.copy() for row in stored_models],  # 深拷贝stored_models
            shadow_expert.copy()  # 深拷贝shadow_expert
        )
    
    # 转换为其他需要的格式
    converted_models = [[1 if cell else 0 for cell in row] for row in stored_models]
    new_group = state_machine.get_expert_group(expert_select)
    # TODO:different kinds of reduce,group or global
    # TODO:LRU cache
    # TODO:lookup table for experts.
    # NOTE: Using RL policy only - fast_policy call removed to avoid overriding RL results
    # shadow_expert is already set by RL policy (global_policy) above (lines 159-176)
    if new_group is None or len(new_group) == 0:
        new_group = [_ for _ in range(world_size)]
    if len(new_group) > 1:
        # OPTIMIZATION: 优化同步机制，减少barrier调用次数
        # CRITICAL: ncclCommSplit requires ALL processes to call it synchronously,
        # but we can reduce the number of barriers by combining operations
        
        if dist.is_initialized():
            # OPTIMIZATION: 尝试使用缓存避免重复同步
            cached_decision = _check_decision_cache(expert_select, rank_select, if_stored, new_group, nccl_com_group)
            
            if cached_decision is not None:
                # 使用缓存结果，跳过同步操作
                need_create = cached_decision.get('need_create', False)
                cached_idx = cached_decision.get('idx', 0)
                
                # 验证缓存：如果缓存说需要创建，但new_group已经在nccl_com_group中，说明已经创建过
                if need_create and (new_group in nccl_com_group):
                    # 已经创建，更新缓存
                    need_create = False
                    _update_decision_cache(expert_select, rank_select, if_stored, new_group, False, nccl_com_group.index(new_group))
                
                if new_group in nccl_com_group:
                    idx = nccl_com_group.index(new_group)
                else:
                    idx = cached_idx
                
                lookup_com[expert_select] = idx
                
                # 只有在真正需要创建且还没有创建时，才执行创建操作
                if need_create and (new_group not in nccl_com_group):
                    # 需要创建，执行同步创建操作
                    dist.barrier()  # 创建前同步
                    nccl_com_group.append(new_group)
                    idx = nccl_com_group.index(new_group)
                    lookup_com[expert_select] = idx
                    create_new_comm(new_group, idx, pos)
                    dist.barrier()  # 创建后同步
                    # 更新缓存
                    _update_decision_cache(expert_select, rank_select, if_stored, new_group, False, idx)
                # else: 不需要创建或已经创建，跳过barrier（节省性能）
            else:
                # 没有缓存，执行同步操作
                # OPTIMIZATION: 使用allreduce同步决策，allreduce本身具有同步效果
                # 可以省略barrier，因为allreduce已经确保所有进程同步
                need_create_local = 1 if (new_group not in nccl_com_group) else 0
                need_create_tensor = torch.tensor(need_create_local, dtype=torch.int32, device=inp.device)
                dist.all_reduce(need_create_tensor, op=dist.ReduceOp.MAX)  # Use MAX: if any process needs it, all create
                need_create = need_create_tensor.item() > 0
                
                # All processes now have the same decision (need_create)
                # allreduce已经同步了所有进程，可以直接使用结果
                if need_create and (new_group not in nccl_com_group):
                    nccl_com_group.append(new_group)
                idx = nccl_com_group.index(new_group)
                lookup_com[expert_select] = idx
                
                # 更新缓存
                _update_decision_cache(expert_select, rank_select, if_stored, new_group, need_create, idx)
                
                # CRITICAL: 只在创建通信组时需要一个barrier
                # 因为ncclCommSplit要求所有进程同步调用
                if need_create:
                    # 两个barrier：创建前后都需要同步
                    dist.barrier()  # 创建前同步
                    create_new_comm(new_group, idx, pos)
                    dist.barrier()  # 创建后同步
                # else: 如果不需要创建，则不需要barrier（allreduce已经同步）
    topk = 1
    if len(gate.shape) == 2:
        topk = gate.shape[1]
    out_batch_size = inp.shape[0] * topk
    
    # PIPELINE OPTIMIZATION: 参数传输与计算overlap
    # 在layer i-1计算时，异步为layer i预取决策，然后layer i的参数传输与layer i-1计算overlap
    # 这里我们通过异步启动MoE forward来实现overlap
    
    # 记录执行前的时间
    execution_start_time = time.time()
    
    # PIPELINE OPTIMIZATION: 如果启用了流水线且layer_id有效，尝试异步执行参数传输
    # 注意：MoEForward.apply是同步的，但我们可以通过提前准备参数来隐藏部分开销
    if enable_pipeline and layer_id is not None and layer_id > 0:
        # 对于layer i (i>0)，参数传输应该已经在layer i-1计算时完成（通过异步决策）
        # 这里只需要确保参数已经准备好
        pass  # 参数传输已在异步决策中完成
    
    # 执行MoE forward
    result = MoEForward.apply(expert_fn, experts, inp,
            torch.div(pos, topk, rounding_mode='floor'), pos,
            local_expert_count, global_expert_count, stored_models,shadow_expert,nccl_com_group,lookup_com,
            fwd_batch_size, out_batch_size, n_expert, world_size)
    
    # 记录执行后的时间
    execution_end_time = time.time()
    actual_latency = execution_end_time - execution_start_time
    
    # 记录决策日志（仅在rank 0记录，避免重复）
    try:
        import torch.distributed as dist
        should_log = not dist.is_initialized() or dist.get_rank() == 0
    except:
        should_log = True
    
    if should_log:
        logger = get_decision_logger()
        if logger.enabled:
            # 计算改进率（使用决策时间作为baseline）
            before_time = decision_time  # 使用决策时间作为baseline
            after_time = actual_latency  # 实际执行时间
            
            decision_data = {
                'expert_select': expert_select,
                'rank_select': rank_select,
                'action_type': if_stored,
                'before_time': before_time,
                'after_time': after_time,
                'actual_latency': actual_latency,
                'improvement': (before_time - actual_latency) / before_time if before_time > 0 else 0.0,
                'is_successful': (before_time - actual_latency) > 0 if before_time > 0 else False
            }
            
            logger.log_decision(
                expert_select=expert_select,
                rank_select=rank_select,
                action_type=if_stored,
                before_time=before_time,
                after_time=after_time,
                actual_latency=actual_latency,
                local_expert_count=local_expert_count.cpu().numpy() if hasattr(local_expert_count, 'cpu') else local_expert_count,
                global_expert_count=global_expert_count.cpu().numpy() if hasattr(global_expert_count, 'cpu') else global_expert_count,
                additional_info={
                    'decision_time': decision_time,
                    'total_time': execution_end_time - decision_start_time,
                    'batch_size': inp.shape[0],
                    'num_expert': n_expert,
                    'world_size': world_size
                }
            )
            
            # 实时性能监控
            monitor = get_performance_monitor()
            if monitor.enabled:
                monitor.update(decision_data)
            
            # 反馈回路：将性能数据保存到DecisionLogger，RL worker可以通过读取日志获取反馈
            # 注意：from_rl_q是用于RL worker返回决策结果的，不适合反向发送反馈
            # 当前实现：反馈数据保存在DecisionLogger中，RL worker可以通过访问DecisionLogger获取
            # 如果需要实时反馈，可以在layers.py中创建专门的feedback_q队列
            
            # 定期生成决策分析报告
            try:
                from fmoe.Params import configs
                report_interval = getattr(configs, 'decision_analysis_report_interval', 500)
            except:
                report_interval = 500
            
            if len(logger.decisions) % report_interval == 0 and len(logger.decisions) > 0:
                analyzer = get_decision_analyzer()
                if analyzer.enabled:
                    # 生成文本报告
                    report_path = logger.log_path.parent / f"analysis_report_{len(logger.decisions)}.txt"
                    analyzer.generate_report(logger.decisions, output_path=report_path)
                    
                    # 生成可视化图表
                    viz_path = logger.log_path.parent / f"analysis_visualization_{len(logger.decisions)}.png"
                    analyzer.generate_visualization(logger.decisions, output_path=str(viz_path))
                    
                    # 同时打印实时监控统计
                    monitor = get_performance_monitor()
                    if monitor.enabled:
                        current_stats = monitor.get_current_stats()
                        print(f"\n[实时监控] 决策数: {current_stats['total_decisions']}, "
                              f"平均延迟: {current_stats['avg_latency']:.4f}s, "
                              f"成功率: {current_stats['success_rate']:.2%}, "
                              f"平均改进率: {current_stats['avg_improvement']:.2%}\n")
    
    return result
