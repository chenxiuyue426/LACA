import gym # type:ignore
import numpy as np
from gym.utils import EzPickle # type:ignore
from .Params import configs
from copy import deepcopy
from .agent_utils import calculate_reward,calcu_loadbalance,caclu_r
import torch
import random
import matplotlib.pyplot as plt
import time

def check_balanced(H):
    H = [i[0] for i in H]
    return not((max(H) - min(H)) < 3 * sum(H) / len(H))
    
class Simulate_Env:
    def __init__(self,
                 n_e,
                 n_g,
                 history_window=5,
                 num_moe_layers=None,
                 enable_layer_placement=False):
        EzPickle.__init__(self)

        self.step_count = 0
        self.number_of_experts = n_e
        self.number_of_gpus = n_g
        self.history_window = history_window
        self.candidate = []
        
        self.enable_layer_placement = enable_layer_placement
        if num_moe_layers is None:
            self.num_moe_layers = getattr(configs, 'num_moe_layers', 12)
        else:
            self.num_moe_layers = num_moe_layers
        
        if self.enable_layer_placement:
            self._initialized_layer_structures = False
            self.initial_placements = None
            max_iterations_for_history = getattr(configs, 'max_iterations_for_placement_history', 10)
            self.max_iterations_for_history = max_iterations_for_history
            self.layer_placements = None
            self.layer_placement_keep_time = None
            self.model_keep_time = getattr(configs, 'model_keep_time', 1)
            self.current_layer = 0
        
        self.expert_load_history = None
        self.gpu_load_history = None
        self.gpu_queue_length = None
        self.expert_cache_hit_rate = None

    
    def reset(self, data, token_num, expert_size, token_size, embedding_dim):
        data = np.array(data)
        if data.ndim == 2:
            data = data[np.newaxis, :, :]
            self.batch_size = 1
        elif data.ndim == 3:
            self.batch_size = data.shape[0]
        else:
            raise ValueError(f"Unexpected data shape: {data.shape}, expected [batch_size, n_e, n_g] or [n_e, n_g]")
        self.expert_size = expert_size
        self.token_size = token_size
        self.token_num = token_num
        self.exp_per_gpu = self.number_of_experts // self.number_of_gpus
        self.mask_done = [0 for _ in range(self.batch_size)]
        FLOPS = configs.FLOPS
        self.intra_bandwidth = configs.intra_nodebd
        self.inter_bandwidth = configs.inter_nodebd
        gpus = min(self.number_of_gpus, configs.gpu_per_node)
        bandwidth = (self.intra_bandwidth * gpus +
                     self.inter_bandwidth * (self.number_of_gpus - gpus)) / self.number_of_gpus
        self.FLOPS = FLOPS
        self.bandwidth = bandwidth
        self.history_expert_gpu = np.zeros((self.batch_size, self.number_of_experts, self.number_of_gpus), dtype=int)
        self.ori_history = np.zeros((self.batch_size, self.number_of_experts, self.number_of_gpus), dtype=int)
        self.posRewards = np.zeros((self.batch_size,1),dtype=float)
        self.fast_history = np.zeros((self.batch_size, self.number_of_experts, self.number_of_gpus), dtype=int)  
        self.prophet_history = np.zeros((self.batch_size, self.number_of_experts, self.number_of_gpus), dtype=int)
        for gpu in range(self.number_of_gpus):
            for exp in range(self.number_of_experts):
                if exp // self.exp_per_gpu == gpu:
                    self.history_expert_gpu[: , exp , gpu] = 1
                    self.ori_history[:, exp, gpu] = 1
                    self.fast_history[:, exp, gpu] = 1
                    self.prophet_history[:, exp, gpu] = 1
        self.gpu_links = np.zeros((self.batch_size, self.number_of_gpus, self.number_of_gpus, 4))
        self.ori_gpu_links = np.zeros((self.batch_size, self.number_of_gpus, self.number_of_gpus, 4))
        self.fast_gpu_links = np.zeros((self.batch_size, self.number_of_gpus, self.number_of_gpus, 4))
        self.prophet_gpu_links = np.zeros((self.batch_size, self.number_of_gpus, self.number_of_gpus, 4))
        data_size = 4
        self.data_size = data_size
        self.gpu_per_node = configs.gpu_per_node
        
        self.gpu_queue_length = np.zeros((self.batch_size, self.number_of_gpus), dtype=float)
        self.expert_cache_hit_rate = np.zeros((self.batch_size, self.number_of_experts), dtype=float)
        
        if self.enable_layer_placement:
            self.expert_load_history = [
                [dict() for _ in range(self.batch_size)]
                for _ in range(self.num_moe_layers)
            ]
            self.gpu_load_history = [
                [dict() for _ in range(self.batch_size)]
                for _ in range(self.num_moe_layers)
            ]
        else:
            self.expert_load_history = [dict() for _ in range(self.batch_size)]
            self.gpu_load_history = [dict() for _ in range(self.batch_size)]
        
        for k in range(self.batch_size):
            for i in range(self.number_of_gpus):
                for j in range(i + 1, self.number_of_gpus):
                    i_group = i // self.gpu_per_node
                    j_group = j // self.gpu_per_node
                    bandwidth = self.intra_bandwidth if i_group == j_group else self.inter_bandwidth
                    
                    self.gpu_links[k, i, j, 0] = bandwidth
                    self.gpu_links[k, j, i, 0] = bandwidth
                    self.gpu_links[k, i, j, 1] = sum([data[k, exp, i] if not self.history_expert_gpu[k, exp, i] else 0
                                                       for exp in range(j * self.exp_per_gpu, (j + 1) * self.exp_per_gpu)])
                    self.gpu_links[k, j, i, 1] = sum([data[k, exp, j] if not self.history_expert_gpu[k, exp, j] else 0
                                                       for exp in range(i * self.exp_per_gpu, (i + 1) * self.exp_per_gpu)])
                    self.gpu_links[k, i, j, 1] = 4 * self.gpu_links[k, i, j, 1] * token_size * data_size / bandwidth
                    self.gpu_links[k, j, i, 1] = 4 * self.gpu_links[k, j, i, 1] * token_size * data_size / bandwidth
                    self.gpu_links[k, j, i, 2] = 2 * (sum(self.history_expert_gpu[k, exp, i] for exp in range(j * self.exp_per_gpu, (j + 1) * self.exp_per_gpu))) * expert_size * data_size / bandwidth
                    self.gpu_links[k, i, j, 2] = 2 * (sum(self.history_expert_gpu[k, exp, j] for exp in range(i * self.exp_per_gpu, (i + 1) * self.exp_per_gpu))) * expert_size * data_size / bandwidth
                    self.gpu_links[k, i, j, 3] = self.gpu_links[k, i, j, 1] + self.gpu_links[k, i, j, 2]
                    self.gpu_links[k, j, i, 3] = self.gpu_links[k, j, i, 1] + self.gpu_links[k, j, i, 2]
        
        self.current_token = np.zeros((self.batch_size, self.number_of_experts, 8))
        for exp in range(self.number_of_experts):
            for k in range(self.batch_size):
                current_load = sum(data[k, exp, :self.number_of_gpus])
                self.current_token[k, exp, 0] = current_load
                self.current_token[k, exp, 1] = sum(self.history_expert_gpu[k, exp, :self.number_of_gpus])
                self.current_token[k, exp, 2] = sum([data[k, exp, g] if self.history_expert_gpu[k, exp, g] == 0 else 0 for g in range(self.number_of_gpus)])
                
                if self.expert_load_history is not None and len(self.expert_load_history) > 0:
                    for layer_id in range(len(self.expert_load_history)):
                        if k < len(self.expert_load_history[layer_id]):
                            if exp not in self.expert_load_history[layer_id][k]:
                                self.expert_load_history[layer_id][k][exp] = []
                            self.expert_load_history[layer_id][k][exp] = [current_load]
                
                self.current_token[k, exp, 3] = 0.0
                self.current_token[k, exp, 4] = 0.0
                self.current_token[k, exp, 5] = 0.0
                self.current_token[k, exp, 6] = 0.0
                self.current_token[k, exp, 7] = 0.0
                
        self.expert_nodes = self.current_token
        
        expert_load = np.zeros((self.batch_size, self.number_of_gpus, 8 + embedding_dim))
        for k in range(self.batch_size):
            for gp in range(self.number_of_gpus):
                for ep in range(self.number_of_experts):
                    if self.history_expert_gpu[k, ep, gp] == 1:
                        ratio_comm = (sum([data[k, ep, gpu] if self.history_expert_gpu[k, ep, gpu] == 0 else 0 for gpu in range(self.number_of_gpus)]) if ep // self.exp_per_gpu == gp else 0)
                        expert_load[k, gp, 1] += ratio_comm
                        expert_load[k, gp, 0] += (ratio_comm + data[k, ep, gp])
                expert_load[k, gp, 2] = sum(self.history_expert_gpu[k, :, gp])
                expert_load[k, gp, 3] = 0.0
                expert_load[k, gp, 4] = 0.0
                expert_load[k, gp, 5] = 0.0
                expert_load[k, gp, 6] = 0.0
                expert_load[k, gp, 7] = 0.0
                         
        self.expert_load = expert_load
        self.gpu_nodes = self.expert_load
        self.ori_expert_load = np.zeros((self.batch_size, self.number_of_gpus, 8 + embedding_dim))
        self.fast_expert_load = np.zeros((self.batch_size, self.number_of_gpus, 8 + embedding_dim))
        self.prophet_expert_load = np.zeros((self.batch_size, self.number_of_gpus, 8 + embedding_dim))
        
        if self.enable_layer_placement:
            batch_size = self.history_expert_gpu.shape[0]
            n_e = self.history_expert_gpu.shape[1]
            n_g = self.history_expert_gpu.shape[2]
            self.initial_placements = np.zeros((self.num_moe_layers, batch_size, n_e, n_g), dtype=int)
            self.layer_placements = np.zeros((self.max_iterations_for_history, self.num_moe_layers, batch_size, n_e, n_g), dtype=int)
            self.layer_placement_keep_time = np.zeros((self.num_moe_layers, batch_size, n_e, n_g), dtype=int)
            default_p0 = self.history_expert_gpu.copy()
            for layer_id in range(self.num_moe_layers):
                self.initial_placements[layer_id] = default_p0.copy()
            self._initialized_layer_structures = True
            self.current_layer = 0
        
        return self.expert_nodes, self.gpu_links, self.gpu_nodes, self.history_expert_gpu


    def done(self):
        return self.mask_done
    
    def get_layer_placement(self, iteration, layer_id):
        """
        获取指定iteration和layer的放置方案（参考Magi的设计）
        
        Args:
            iteration: 迭代次数（0-based，0表示第一次迭代）
            layer_id: Layer索引（0-based）
        
        Returns:
            replica_map: [batch_size, n_e, n_g] 放置方案矩阵
            
        逻辑：
            - iteration=0: 返回初始放置方案 p0（initial_placements[layer_id]）
            - iteration>0: 返回上一次迭代更新后的放置方案 pi(iteration-1)（layer_placements[iteration-1, layer_id]）
        """
        if not self.enable_layer_placement or not self._initialized_layer_structures:
            # 如果未启用layer级别管理，返回当前的全局放置方案
            return self.history_expert_gpu
        
        # 第一次迭代（iteration=0）: 返回p0[layer_id]（初始放置方案）
        if iteration == 0:
            return self.initial_placements[layer_id].copy()  # [batch_size, n_e, n_g]
        
        # 后续迭代（iteration>0）: 返回上一次迭代更新后的放置方案 pi(iteration-1)
        # 使用模运算处理超出历史窗口的情况
        prev_iteration = (iteration - 1) % self.max_iterations_for_history
        placement = self.layer_placements[prev_iteration, layer_id].copy()
        
        # 如果该位置是零矩阵（未初始化，说明上一次迭代没有更新），使用初始放置方案作为fallback
        if np.all(placement == 0):
            return self.initial_placements[layer_id].copy()
        
        return placement
    
    def update_layer_placement(self, iteration, layer_id, replica_map, keep_time=None):
        """
        更新指定iteration和layer的放置方案（参考Magi的设计，支持保持时间）
        
        Args:
            iteration: 迭代次数（0-based）
            layer_id: Layer索引（0-based）
            replica_map: [batch_size, n_e, n_g] 新的放置方案矩阵
            keep_time: 保持时间（可选，如果提供，会设置保持时间；如果None，使用默认值）
        """
        if not self.enable_layer_placement or not self._initialized_layer_structures:
            # 如果未启用layer级别管理，更新全局放置方案
            self.history_expert_gpu = replica_map.copy()
            return
        
        # 参考Magi: 使用数组索引，第一维是iteration，第二维是layer
        actual_iteration = iteration % self.max_iterations_for_history
        self.layer_placements[actual_iteration, layer_id] = replica_map.copy()
        
        # 参考Magi的保持时间机制：如果有新副本（replica_map > 0），设置保持时间
        if keep_time is None:
            keep_time = self.model_keep_time
        
        # 更新保持时间：新添加的副本设置keep_time，已存在的副本保持原值，删除的副本保持时间会自然递减
        new_replicas = (replica_map > 0).astype(int)  # 新副本位置
        self.layer_placement_keep_time[layer_id] = np.where(
            new_replicas > 0, 
            keep_time, 
            self.layer_placement_keep_time[layer_id]  # 保留原有的保持时间
        )
    
    def _create_default_placement(self):
        """
        创建默认的初始放置方案p0（每个expert在原始GPU上）
        
        Returns:
            replica_map: [batch_size, n_e, n_g] 默认放置方案
        """
        default_placement = np.zeros((self.batch_size, self.number_of_experts, self.number_of_gpus), dtype=int)
        for gpu in range(self.number_of_gpus):
            for exp in range(self.number_of_experts):
                if exp // self.exp_per_gpu == gpu:
                    default_placement[:, exp, gpu] = 1
        return default_placement
    
    def reset_layer(self):
        """
        重置到layer 0（参考Magi的设计）
        """
        if self.enable_layer_placement:
            self.current_layer = 0
    
    def next_layer(self):
        """
        移动到下一个layer（参考Magi的设计）
        """
        if self.enable_layer_placement:
            self.current_layer += 1
            if self.current_layer >= self.num_moe_layers:
                self.current_layer = 0  # 循环回到layer 0
    
    def set_layer(self, layer_id):
        """
        设置当前处理的layer（参考Magi的设计）
        
        Args:
            layer_id: Layer索引（0-based）
        """
        if self.enable_layer_placement:
            if 0 <= layer_id < self.num_moe_layers:
                self.current_layer = layer_id
            else:
                raise ValueError(f"layer_id {layer_id} out of range [0, {self.num_moe_layers})")
    
    def get_current_layer_placement(self, iteration):
        """
        获取当前layer的放置方案（参考Magi的设计）
        
        Args:
            iteration: 迭代次数（0-based）
        
        Returns:
            replica_map: [batch_size, n_e, n_g] 当前layer的放置方案
        """
        if self.enable_layer_placement:
            return self.get_layer_placement(iteration, self.current_layer)
        else:
            return self.history_expert_gpu
    
    def decay_keep_time(self):
        """
        递减保持时间（参考Magi的_cnt_down_keep_models机制）
        每个iteration调用一次，自动清理过期的副本
        """
        if not self.enable_layer_placement or not self._initialized_layer_structures:
            return
        
        # 参考Magi: 统一更新所有layer的保持时间
        self.layer_placement_keep_time = np.maximum(self.layer_placement_keep_time - 1, 0)
        
        # 可选：如果保持时间减到0，可以自动清理（但这可能需要更新layer_placements）
        # 为了简单，这里只递减时间，不自动清理放置方案（让RL策略决定何时删除）
    
    def prepare_state_for_layer(self, layer_id, replica_map, data):
        """
        为指定layer准备状态（基于该layer的放置方案）
        
        Args:
            layer_id: Layer索引
            replica_map: [batch_size, n_e, n_g] 该layer的放置方案
            data: [batch_size, n_e, n_g] 输入数据
        
        Returns:
            expert_nodes, gpu_links, gpu_nodes: 基于该layer放置方案计算的状态
        """
        # CRITICAL FIX: 临时保存当前全局放置方案和历史记录
        # 确保所有历史记录都被正确保存，以便后续恢复
        saved_history = self.history_expert_gpu.copy()
        saved_expert_history = self.expert_load_history
        saved_gpu_history = self.gpu_load_history
        # 使用指定layer的放置方案
        self.history_expert_gpu = replica_map.copy()
        
        # 基于新的放置方案重新计算状态
        # 重新初始化expert_nodes和gpu_nodes
        self.current_token = np.zeros((self.batch_size, self.number_of_experts, 8))
        
        # 计算expert特征（包括统计特征）
        for exp in range(self.number_of_experts):
            for k in range(self.batch_size):
                current_load = sum(data[k, exp, :self.number_of_gpus])
                self.current_token[k, exp, 0] = current_load
                self.current_token[k, exp, 1] = sum(self.history_expert_gpu[k, exp, :self.number_of_gpus])
                self.current_token[k, exp, 2] = sum([data[k, exp, g] if self.history_expert_gpu[k, exp, g] == 0 else 0 for g in range(self.number_of_gpus)])
                
                # 统计特征（3-6维）：基于该layer的历史记录计算
                # 关键修复：使用per-layer的历史记录，而不是全局历史
                # [3]: 负载方差
                if (self.expert_load_history is not None and 
                    layer_id < len(self.expert_load_history) and
                    k < len(self.expert_load_history[layer_id]) and
                    exp in self.expert_load_history[layer_id][k] and 
                    len(self.expert_load_history[layer_id][k][exp]) >= 3):
                    variance = np.var(self.expert_load_history[layer_id][k][exp])
                    self.current_token[k, exp, 3] = np.clip(variance, 0.0, 1e6)
                else:
                    self.current_token[k, exp, 3] = 0.0
                
                # [4]: 负载趋势（最近几步的平均变化率）
                if (self.expert_load_history is not None and 
                    layer_id < len(self.expert_load_history) and
                    k < len(self.expert_load_history[layer_id]) and
                    exp in self.expert_load_history[layer_id][k] and 
                    len(self.expert_load_history[layer_id][k][exp]) >= 2):
                    history = self.expert_load_history[layer_id][k][exp]
                    recent_changes = [history[i+1] - history[i] for i in range(len(history)-1)]
                    trend = np.mean(recent_changes[-min(5, len(recent_changes)):]) if recent_changes else 0.0
                    self.current_token[k, exp, 4] = np.clip(trend, -1e3, 1e3)
                else:
                    self.current_token[k, exp, 4] = 0.0
                
                # [5]: 副本利用率 = current_load / (replica_count * expert_size)
                replica_count = self.current_token[k, exp, 1]
                if replica_count > 0 and self.expert_size > 0:
                    utilization = current_load / (replica_count * self.expert_size + 1e-6)
                    self.current_token[k, exp, 5] = np.clip(utilization, 0.0, 1.0)
                else:
                    self.current_token[k, exp, 5] = 0.0
                
                # [6]: 负载不均衡度 = current_load - mean(all_loads)
                all_loads = [sum(data[k, e, :self.number_of_gpus]) for e in range(self.number_of_experts)]
                avg_load = np.mean(all_loads) if all_loads else 0.0
                imbalance = current_load - avg_load
                self.current_token[k, exp, 6] = np.clip(imbalance, -1e3, 1e3)
                
                # [7]: 预留特征
                self.current_token[k, exp, 7] = 0.0
        
        self.expert_nodes = self.current_token
        
        # 重新计算gpu_links和gpu_nodes
        self._update_gpu_links_vectorized(0, data)  # k=0 for batch_size=1
        
        # CRITICAL FIX: 确保embedding_dim正确获取
        # 问题：在调用_update_gpu_links_vectorized后，gpu_nodes可能还未初始化，导致维度推断错误
        # 解决方案：直接从configs获取embedding_dim，而不是从gpu_nodes.shape推断
        # 这样可以避免维度不一致的问题，确保embedding_dim始终正确
        embedding_dim = 256  # 默认值
        try:
            import sys
            if 'fmoe.Params' in sys.modules:
                embedding_dim = sys.modules['fmoe.Params'].configs.rnn_hidden_dim
            elif hasattr(self, 'gpu_nodes') and self.gpu_nodes is not None and self.gpu_nodes.shape[2] > 8:
                # 如果configs不可用，尝试从现有的gpu_nodes推断（向后兼容）
                embedding_dim = self.gpu_nodes.shape[2] - 8
        except (AttributeError, IndexError, TypeError):
            # 如果所有方法都失败，使用默认值
            embedding_dim = 256
        
        expert_load = np.zeros((self.batch_size, self.number_of_gpus, 8 + embedding_dim))
        for k in range(self.batch_size):
            for gp in range(self.number_of_gpus):
                for ep in range(self.number_of_experts):
                    if self.history_expert_gpu[k, ep, gp] == 1:
                        ratio_comm = (sum([data[k, ep, gpu] if self.history_expert_gpu[k, ep, gpu] == 0 else 0 for gpu in range(self.number_of_gpus)]) if ep // self.exp_per_gpu == gp else 0)
                        expert_load[k, gp, 1] += ratio_comm
                        expert_load[k, gp, 0] += (ratio_comm + data[k, ep, gp])
                expert_load[k, gp, 2] = sum(self.history_expert_gpu[k, :, gp])
                
                # GPU统计特征（3-5维）：为简化状态，仅使用当前放置计算，历史相关特征统一置0
                expert_load[k, gp, 3] = 0.0   # 队列长度（简化为0）
                expert_load[k, gp, 4] = 0.0   # 缓存命中率（简化为0）
                expert_load[k, gp, 5] = 0.0   # 负载变化率（简化为0）
                # [6-7]: 预留特征
                expert_load[k, gp, 6] = 0.0
                expert_load[k, gp, 7] = 0.0
                
                # Embedding维度：保持原有值（如果有）或初始化为0
                if embedding_dim > 0 and hasattr(self, 'gpu_nodes') and self.gpu_nodes.shape[2] >= 8 + embedding_dim:
                    # 如果gpu_nodes已存在，复制embedding部分
                    expert_load[k, gp, 8:] = self.gpu_nodes[k, gp, 8:8+embedding_dim]
                elif embedding_dim > 0:
                    # 否则初始化为0
                    expert_load[k, gp, 8:] = 0.0
        
        self.expert_load = expert_load
        self.gpu_nodes = self.expert_load
        
        # 恢复全局放置方案（expert_load_history/gpu_load_history不再使用，无需恢复）
        expert_nodes = self.expert_nodes.copy()
        gpu_nodes = self.gpu_nodes.copy()
        gpu_links = self.gpu_links.copy()
        
        # 恢复全局放置方案和历史记录
        self.history_expert_gpu = saved_history
        self.expert_load_history = saved_expert_history
        self.gpu_load_history = saved_gpu_history
        
        return expert_nodes, gpu_links, gpu_nodes
    
    def step_layer(self, layer_id, expert_index, gpu_index, data, current_placement, state=None, faster=True):
        """
        为指定layer执行step操作，返回更新后的放置方案
        
        Args:
            layer_id: Layer索引
            expert_index: 选择的expert索引
            gpu_index: 选择的GPU索引（action）
            data: [batch_size, n_e, n_g] 输入数据
            current_placement: [batch_size, n_e, n_g] 当前放置方案
            state: 时间步索引（可选，如果为None则使用layer_id作为替代）
            faster: 是否使用faster模式
        
        Returns:
            new_placement: [batch_size, n_e, n_g] 更新后的放置方案
        """
        # 保存全局放置方案（用于恢复）
        # Expert负载历史/GPU负载历史已简化为不使用，无需保存
        saved_history = self.history_expert_gpu.copy()
        
        # 使用当前layer的放置方案（临时替换）
        self.history_expert_gpu = current_placement.copy()
        
        # 执行step操作（复用现有逻辑）
        # 关键：传递layer_id参数，确保_update_expert_nodes_vectorized更新该layer的历史记录
        # step函数会调用_update_expert_nodes_vectorized(k, data, layer_id=layer_id)
        # 这会更新expert_load_history[layer_id][k][exp]（该layer的历史）
        # step函数通过update_history=False避免更新GPU历史（因为GPU历史是全局的）
        # CRITICAL FIX: state参数应该从外部传入，如果未提供则使用layer_id作为替代
        # 注意：step方法的state参数主要用于记录，在layer级别管理中可以使用layer_id
        if state is None:
            state = layer_id  # 使用layer_id作为state的替代值
        expert_nodes, gpu_nodes, gpu_links, new_placement = self.step(
            expert_index, gpu_index, data, state, faster=faster, layer_id=layer_id
        )
        
        # 恢复全局放置方案（expert_load_history/gpu_load_history不再使用）
        self.history_expert_gpu = saved_history
        
        return new_placement
    
    def step_layer_multi(self, layer_id, expert_index, gpu_mask, data, current_placement, state=None, faster=True):
        """
        为指定layer执行step操作（支持多GPU选择），返回更新后的放置方案。
        
        与 step_layer 的“单 GPU + toggle”不同，这里将 gpu_mask 解释为：
        - 对于给定 expert，在非 owner GPU 上的“目标副本集合”；
        - 本次动作会直接把该 expert 的副本布局重写为：
            {owner_gpu} ∪ {mask 中取出的若干候选 GPU}，
          其它 GPU 上的副本一律删除。
        
        这样一次动作可以同时执行 add/remove/move，多副本操作对 latency 的影响更显著。
        
        Args:
            layer_id: Layer索引
            expert_index: 选择的expert索引 [batch_size] 或 [1]
            gpu_mask: GPU选择mask [batch_size, n_g]，每个位置0或1表示是否将该GPU纳入“目标副本集合”
            data: [batch_size, n_e, n_g] 输入数据
            current_placement: [batch_size, n_e, n_g] 当前放置方案
            state: 时间步索引（可选，如果为None则使用layer_id作为替代）
            faster: 是否使用faster模式（目前仅影响是否使用全局/增量更新逻辑）
        
        Returns:
            new_placement: [batch_size, n_e, n_g] 更新后的放置方案
        """
        # 保存全局放置方案（用于恢复）
        saved_history = self.history_expert_gpu.copy()

        # 使用当前layer的放置方案（临时替换）
        self.history_expert_gpu = current_placement.copy()

        # 处理输入维度
        if len(expert_index.shape) == 0:
            expert_index = expert_index.reshape(1)
        expert_selected = int(expert_index[0].item())

        # 确保gpu_mask是numpy数组
        if not isinstance(gpu_mask, np.ndarray):
            gpu_mask = gpu_mask.numpy() if hasattr(gpu_mask, "numpy") else np.array(gpu_mask)

        # 处理batch维度
        if len(gpu_mask.shape) == 1:
            gpu_mask = gpu_mask.reshape(1, -1)

        batch_size = gpu_mask.shape[0]
        n_g = gpu_mask.shape[1]

        # 副本上限配置
        global_ratio_cap = getattr(configs, "global_replica_ratio_cap", 0.6)
        per_exp_ratio_cap = getattr(configs, "per_expert_replica_cap_ratio", 0.5)
        max_global_replicas = int(self.number_of_experts * self.number_of_gpus * global_ratio_cap)
        # 每个 expert 在非 owner 上最多的副本数
        max_per_expert_replicas = max(1, int(self.number_of_gpus * per_exp_ratio_cap))

        for k in range(min(batch_size, self.batch_size)):
            expert_owner_gpu = expert_selected // self.exp_per_gpu

            # 当前行与候选 GPU
            old_row = self.history_expert_gpu[k, expert_selected, :].copy()

            # 候选 GPU：mask>0.5 且不是 owner
            candidate_gpus = [g for g in range(n_g) if gpu_mask[k, g] > 0.5 and g != expert_owner_gpu]

            if len(candidate_gpus) == 0:
                # 没有候选，退化为“仅保留 owner”，清理所有非 owner 副本
                new_row = np.zeros_like(old_row)
                new_row[expert_owner_gpu] = 1
            else:
                # 基于该 expert 在各 GPU 上的 token 负载选出 Top-K 候选（高负载优先）
                exp_load_on_gpus = data[k, expert_selected, :].copy()
                sorted_gpus = sorted(
                    candidate_gpus, key=lambda g: float(exp_load_on_gpus[g]), reverse=True
                )
                top_k = sorted_gpus[: max_per_expert_replicas]

                new_row = np.zeros_like(old_row)
                new_row[expert_owner_gpu] = 1
                for g in top_k:
                    new_row[g] = 1

            # 全局副本总量约束：如果新布局超出全局上限，则按负载再次裁剪
            current_total = int(np.sum(self.history_expert_gpu))
            old_row_replicas = int(np.sum(old_row))
            new_row_replicas = int(np.sum(new_row))
            projected_total = current_total - old_row_replicas + new_row_replicas

            if projected_total > max_global_replicas:
                overload = projected_total - max_global_replicas
                non_owner_indices = [g for g in range(n_g) if g != expert_owner_gpu and new_row[g] == 1]
                # 按该 expert 在 GPU 上的负载从低到高删除（保留高负载位置）
                exp_load_on_gpus = data[k, expert_selected, :].copy()
                non_owner_sorted = sorted(
                    non_owner_indices, key=lambda g: float(exp_load_on_gpus[g])
                )
                for g in non_owner_sorted:
                    if overload <= 0:
                        break
                    new_row[g] = 0
                    overload -= 1

            # 写回新的副本布局
            self.history_expert_gpu[k, expert_selected, :] = new_row

            # 向量化更新专家节点（带 per-layer 历史）
            self._update_expert_nodes_vectorized(k, data, layer_id=layer_id)

            # 链路 + GPU 节点全量更新（batch_size=1，开销可以接受）
            self._update_gpu_links_vectorized(k, data)
            self._update_gpu_nodes_vectorized(k, data, update_history=False)

            self.gpu_nodes = self.expert_load
            self.expert_nodes = self.current_token

        new_placement = self.history_expert_gpu.copy()

        # 恢复全局放置方案
        self.history_expert_gpu = saved_history

        return new_placement

    def _update_gpu_links_vectorized(self, k, data):
        """
        向量化更新GPU链接（优化版本）
        
        Args:
            k: batch索引
            data: 当前数据，shape [num_experts, num_gpus]
        """
        # 预处理：计算常量
        comm_coeff = 4 * self.token_size * self.data_size
        replica_coeff = 2 * self.expert_size * self.data_size / self.bandwidth
        
        # 使用向量化操作计算所有GPU链接
        # gpu_links[k, i, j, 1]: 从GPU i到GPU j的令牌传输时间
        # gpu_links[k, i, j, 2]: 从GPU i到GPU j的模型副本传输时间
        # gpu_links[k, i, j, 3]: 总时间 (1) + (2)
        
        # 为每个GPU对计算令牌传输时间
        for i in range(self.number_of_gpus):
            for j in range(i + 1, self.number_of_gpus):
                bandwidth = self.gpu_links[k, i, j, 0]
                
                # 向量化计算：从GPU j的experts传输到GPU i的令牌数
                # 只计算需要传输的（即GPU i上没有副本的）
                j_expert_range = slice(j * self.exp_per_gpu, (j + 1) * self.exp_per_gpu)
                i_no_replica_mask = ~self.history_expert_gpu[k, j_expert_range, i].astype(bool)
                token_count_i = np.sum(data[k, j_expert_range, i] * i_no_replica_mask)
                
                # 向量化计算：从GPU i的experts传输到GPU j的令牌数
                i_expert_range = slice(i * self.exp_per_gpu, (i + 1) * self.exp_per_gpu)
                j_no_replica_mask = ~self.history_expert_gpu[k, i_expert_range, j].astype(bool)
                token_count_j = np.sum(data[k, i_expert_range, j] * j_no_replica_mask)
                
                # 计算传输时间
                self.gpu_links[k, i, j, 1] = comm_coeff * token_count_i / bandwidth
                self.gpu_links[k, j, i, 1] = comm_coeff * token_count_j / bandwidth
                
                # 向量化计算：副本传输时间
                replica_count_ij = np.sum(self.history_expert_gpu[k, j_expert_range, i])
                replica_count_ji = np.sum(self.history_expert_gpu[k, i_expert_range, j])
                
                self.gpu_links[k, j, i, 2] = replica_coeff * replica_count_ij
                self.gpu_links[k, i, j, 2] = replica_coeff * replica_count_ji
                
                # 总时间
                self.gpu_links[k, i, j, 3] = self.gpu_links[k, i, j, 1] + self.gpu_links[k, i, j, 2]
                self.gpu_links[k, j, i, 3] = self.gpu_links[k, j, i, 1] + self.gpu_links[k, j, i, 2]
                
                # 更新fast和ori链接（bandwidth不变）
                self.fast_gpu_links[k, i, j, 0] = bandwidth
                self.ori_gpu_links[k, i, j, 0] = bandwidth
    
    def _update_gpu_links_incremental(self, k, expert_selected, gpu_selected, data):
        """
        增量更新GPU链接（只更新受影响的链接）
        
        Args:
            k: batch索引
            expert_selected: 选择的专家
            gpu_selected: 选择的目标GPU
            data: 当前数据
        """
        # expert_selected对应的原始GPU
        expert_rank = expert_selected // self.exp_per_gpu
        
        # 计算常量
        comm_coeff = 4 * self.token_size * self.data_size
        replica_coeff = 2 * self.expert_size * self.data_size / self.bandwidth
        
        # 只更新与expert_rank和gpu_selected相关的链接（最多2*num_gpus个链接，而不是num_gpus^2）
        affected_gpus = {expert_rank, gpu_selected}
        
        for i in range(self.number_of_gpus):
            for j in range(i + 1, self.number_of_gpus):
                # 只更新受影响的链接
                if i not in affected_gpus and j not in affected_gpus:
                    continue  # 不受影响，跳过
                
                # 受影响的链接，重新计算
                bandwidth = self.gpu_links[k, i, j, 0]
                self.fast_gpu_links[k, i, j, 0] = bandwidth
                self.ori_gpu_links[k, i, j, 0] = bandwidth
                
                # 向量化计算：令牌传输时间
                j_expert_range = slice(j * self.exp_per_gpu, (j + 1) * self.exp_per_gpu)
                i_no_replica_mask = ~self.history_expert_gpu[k, j_expert_range, i].astype(bool)
                token_count_i = np.sum(data[k, j_expert_range, i] * i_no_replica_mask)
                
                i_expert_range = slice(i * self.exp_per_gpu, (i + 1) * self.exp_per_gpu)
                j_no_replica_mask = ~self.history_expert_gpu[k, i_expert_range, j].astype(bool)
                token_count_j = np.sum(data[k, i_expert_range, j] * j_no_replica_mask)
                
                self.gpu_links[k, i, j, 1] = comm_coeff * token_count_i / bandwidth
                self.gpu_links[k, j, i, 1] = comm_coeff * token_count_j / bandwidth
                
                # 向量化计算：副本传输时间
                replica_count_ij = np.sum(self.history_expert_gpu[k, j_expert_range, i])
                replica_count_ji = np.sum(self.history_expert_gpu[k, i_expert_range, j])
                
                self.gpu_links[k, j, i, 2] = replica_coeff * replica_count_ij
                self.gpu_links[k, i, j, 2] = replica_coeff * replica_count_ji
                
                # 总时间
                self.gpu_links[k, i, j, 3] = self.gpu_links[k, i, j, 1] + self.gpu_links[k, i, j, 2]
                self.gpu_links[k, j, i, 3] = self.gpu_links[k, j, i, 1] + self.gpu_links[k, j, i, 2]
    
    def _update_gpu_nodes_vectorized(self, k, data, update_history=True):
        """
        向量化更新GPU节点（简化版本：仅使用当前负载与副本数）
        
        Args:
            k: batch索引
            data: 当前数据
            update_history: 是否更新GPU历史记录（默认True）
                           False时只读取历史记录计算统计特征，不更新历史
                           用于layer级别操作，避免影响全局GPU历史
        """
        # 重置expert_load：只关注计算比率和通信比率
        self.expert_load[k, :, 0] = 0.0  # 计算比率
        self.expert_load[k, :, 1] = 0.0  # 通信比率
        
        # 向量化计算：为每个GPU计算当前负载与通信量
        for gp in range(self.number_of_gpus):
            replica_mask = self.history_expert_gpu[k, :, gp].astype(bool)
            if np.any(replica_mask):
                for ep in range(self.number_of_experts):
                    if replica_mask[ep]:
                        ep_rank = ep // self.exp_per_gpu
                        if ep_rank == gp:
                            other_gpu_mask = ~self.history_expert_gpu[k, ep, :].astype(bool)
                            ratio_comm = np.sum(data[k, ep, :] * other_gpu_mask)
                        else:
                            ratio_comm = 0.0
                        ratio_comm = np.clip(ratio_comm, 0.0, 1e6)
                        compute_ratio = np.clip(ratio_comm + data[k, ep, gp], 0.0, 1e6)
                        self.expert_load[k, gp, 1] += ratio_comm
                        self.expert_load[k, gp, 0] += compute_ratio
            # 副本数
            replica_count = np.sum(replica_mask)
            replica_count = np.clip(replica_count, 0, self.number_of_experts)
            self.expert_load[k, gp, 2] = replica_count
            # 历史相关统计统一置0
            self.expert_load[k, gp, 3] = 0.0  # 队列长度
            self.expert_load[k, gp, 4] = 0.0  # 缓存命中率
            self.expert_load[k, gp, 5] = 0.0  # 负载变化率
            self.expert_load[k, gp, 6] = 0.0  # 预留1
            self.expert_load[k, gp, 7] = 0.0  # 预留2
            # 同步占位数组
            self.gpu_queue_length[k, gp] = 0.0
            self.expert_cache_hit_rate[k, gp] = 0.0
    
    def _update_gpu_nodes_incremental(self, k, expert_selected, gpu_selected, data, is_add_replica, update_history=True):
        """
        增量更新GPU节点（简化版本：只使用当前负载与副本数）
        
        Args:
            k: batch索引
            expert_selected: 选择的专家
            gpu_selected: 选择的目标GPU
            data: 当前数据
            is_add_replica: 是否是添加副本（True）还是删除副本（False）
            update_history: 是否更新GPU历史记录（默认True）
                           False时只读取历史记录计算统计特征，不更新历史
                           用于layer级别操作，避免影响全局GPU历史
        """
        expert_rank = expert_selected // self.exp_per_gpu
        
        # 只更新受影响的GPU：expert_rank 和 gpu_selected
        affected_gpus = {expert_rank, gpu_selected}
        
        for gp in affected_gpus:
            # 重新计算该GPU的负载（0-2维）
            self.expert_load[k, gp, 0] = 0.0
            self.expert_load[k, gp, 1] = 0.0
            replica_mask = self.history_expert_gpu[k, :, gp].astype(bool)
            if np.any(replica_mask):
                for ep in range(self.number_of_experts):
                    if replica_mask[ep]:
                        ep_rank = ep // self.exp_per_gpu
                        if ep_rank == gp:
                            other_gpu_mask = ~self.history_expert_gpu[k, ep, :].astype(bool)
                            ratio_comm = np.sum(data[k, ep, :] * other_gpu_mask)
                        else:
                            ratio_comm = 0.0
                        ratio_comm = np.clip(ratio_comm, 0.0, 1e6)
                        compute_ratio = np.clip(ratio_comm + data[k, ep, gp], 0.0, 1e6)
                        self.expert_load[k, gp, 1] += ratio_comm
                        self.expert_load[k, gp, 0] += compute_ratio
            self.expert_load[k, gp, 2] = np.sum(replica_mask)
            # 历史相关统计统一置0
            self.expert_load[k, gp, 3] = 0.0
            self.expert_load[k, gp, 4] = 0.0
            self.expert_load[k, gp, 5] = 0.0
            self.expert_load[k, gp, 6] = 0.0
            self.expert_load[k, gp, 7] = 0.0
            self.gpu_queue_length[k, gp] = 0.0
            self.expert_cache_hit_rate[k, gp] = 0.0
    
    def _update_expert_nodes_vectorized(self, k, data, layer_id=None):
        """
        向量化更新专家节点（增强版本：包含历史统计特征）
        
        Args:
            k: batch索引
            data: 当前数据
            layer_id: Layer索引（可选，如果为None则使用全局历史，向后兼容）
                    如果提供layer_id，则使用per-layer的历史记录
        """
        # 向量化计算所有专家的特征
        # [0]: 当前负载（所有GPU上的令牌总数）
        current_loads = np.sum(data[k, :, :], axis=1)
        # 稳定性检查：限制负载在合理范围内（0~1e6）
        current_loads = np.clip(current_loads, 0.0, 1e6)
        self.current_token[k, :, 0] = current_loads
        
        # [1]: 副本数
        replica_counts = np.sum(self.history_expert_gpu[k, :, :], axis=1)
        # 稳定性检查：副本数应该为非负整数，限制在合理范围（0~n_g）
        replica_counts = np.clip(replica_counts, 0, self.number_of_gpus)
        self.current_token[k, :, 1] = replica_counts
        
        # [2]: 需要传输的令牌数（向量化）
        replica_mask = self.history_expert_gpu[k, :, :].astype(bool)
        no_replica_mask = ~replica_mask
        tokens_to_transfer = np.sum(data[k, :, :] * no_replica_mask, axis=1)
        # 稳定性检查：限制传输令牌数在合理范围内（0~1e5）
        tokens_to_transfer = np.clip(tokens_to_transfer, 0.0, 1e5)
        self.current_token[k, :, 2] = tokens_to_transfer
        
        # 统计特征（3-6维）：历史统计特征
        # 关键修复：根据layer_id选择使用per-layer历史或全局历史
        for exp in range(self.number_of_experts):
            # 确定使用哪个历史记录
            # 关键设计：Expert负载历史应该是per-layer的，但在未启用layer级别管理时使用layer_id=0
            if self.expert_load_history is not None and len(self.expert_load_history) > 0:
                # 确定实际的layer_id（如果为None，使用layer_id=0，即唯一的layer）
                actual_layer_id = layer_id if layer_id is not None else 0
                
                # 检查结构：如果第一层是list（新格式per-layer），使用per-layer历史
                if isinstance(self.expert_load_history[0], list):
                    # 新格式：[layer_id][batch_idx][expert_id]（per-layer历史）
                    if (actual_layer_id < len(self.expert_load_history) and 
                        k < len(self.expert_load_history[actual_layer_id])):
                        if exp not in self.expert_load_history[actual_layer_id][k]:
                            self.expert_load_history[actual_layer_id][k][exp] = []
                        self.expert_load_history[actual_layer_id][k][exp].append(current_loads[exp])
                        # 保持历史窗口大小
                        if len(self.expert_load_history[actual_layer_id][k][exp]) > self.history_window:
                            self.expert_load_history[actual_layer_id][k][exp] = (
                                self.expert_load_history[actual_layer_id][k][exp][-self.history_window:]
                            )
                        history = self.expert_load_history[actual_layer_id][k][exp]
                    else:
                        # 如果layer_id超出范围，使用空历史
                        history = []
                elif isinstance(self.expert_load_history[0], dict):
                    # 旧格式（向后兼容）：[batch_idx][expert_id]（全局历史）
                    # 这种情况不应该发生（因为reset中已经初始化为新格式），但为了安全，保留兼容性
                    if exp not in self.expert_load_history[k]:
                        self.expert_load_history[k][exp] = []
                    self.expert_load_history[k][exp].append(current_loads[exp])
                    if len(self.expert_load_history[k][exp]) > self.history_window:
                        self.expert_load_history[k][exp] = (
                            self.expert_load_history[k][exp][-self.history_window:]
                        )
                    history = self.expert_load_history[k][exp]
                else:
                    # 如果历史记录结构不正确，使用空历史
                    history = []
            else:
                # 如果历史记录未初始化，使用空历史
                history = []
            
            # [3]: 负载方差（反映负载稳定性）
            if len(history) >= 3:  # 至少3个点才能计算有意义的方差
                variance = np.var(history)
                # 稳定性检查：限制方差在合理范围内（0~1e6）
                self.current_token[k, exp, 3] = np.clip(variance, 0.0, 1e6)
            else:
                self.current_token[k, exp, 3] = 0.0
            
            # [4]: 负载趋势（最近几步的平均变化率）
            if len(history) >= 3:  # 至少3个点才能计算有意义的趋势
                # 使用线性回归斜率更稳定
                x = np.arange(len(history))
                trend = np.polyfit(x, history, 1)[0]  # 线性回归斜率
                # 稳定性检查：限制趋势在合理范围内（-1e3~1e3）
                self.current_token[k, exp, 4] = np.clip(trend, -1e3, 1e3)
            elif len(history) >= 2:
                # 如果只有2个点，使用简单的差值
                trend = history[-1] - history[-2]
                self.current_token[k, exp, 4] = np.clip(trend, -1e3, 1e3)
            else:
                self.current_token[k, exp, 4] = 0.0
            
            # [5]: 副本利用率（副本存在时实际使用的比例）
            replica_count = replica_counts[exp]
            if replica_count > 0:
                # 利用率 = 当前负载 / (副本数 * expert_size + epsilon)
                utilization = current_loads[exp] / (replica_count * self.expert_size + 1e-6)
                # 使用sigmoid平滑到0~1范围，避免异常大的值
                utilization = 1 / (1 + np.exp(-np.clip(utilization, -10, 10)))
                self.current_token[k, exp, 5] = utilization
            else:
                self.current_token[k, exp, 5] = 0.0
            
            # [6]: 负载不均衡度（与其他专家的负载差异）- 归一化版本
            mean_load = np.mean(current_loads)
            std_load = np.std(current_loads) + 1e-6  # 添加epsilon防止除零
            # 使用标准化（z-score）使不均衡度在合理范围
            imbalance = (current_loads[exp] - mean_load) / std_load
            # 限制在合理范围内（-1e3~1e3）
            self.current_token[k, exp, 6] = np.clip(imbalance, -1e3, 1e3)
            
            # [7]: 预留特征
            self.current_token[k, exp, 7] = 0.0

    def step(self, expert_index, gpu_index, data, state, val = False,gantt_plt=None,faster = False, layer_id=None):
        """
        env step
        
        Args:
            expert_index: 选择的expert索引
            gpu_index: 选择的GPU索引
            data: 当前数据
            state: 当前状态（时间步索引）
            val: 是否验证模式
            gantt_plt: Gantt图（可选）
            faster: 是否使用faster模式
            layer_id: Layer索引（可选，用于per-layer历史记录）
        """
        # env step 
        act_index = gpu_index // self.number_of_gpus
        gpu_index = gpu_index % self.number_of_gpus
        act_selected = act_index[0].item()
        gpu_selected = gpu_index[0].item()
        expert_selected = expert_index[0].item()
        data_size = 4
        
        # simulation for trajectories
        for k in range(self.batch_size):
            # 判断是否有副本变化
            has_replica_change = False
            if faster == False:
                if act_selected == 1 and (expert_selected // self.exp_per_gpu) != gpu_selected:
                    self.history_expert_gpu[k, expert_selected ,gpu_selected] ^= 1
                    has_replica_change = True
            else:
                if act_selected == 1 and (expert_selected // self.exp_per_gpu) != gpu_selected:
                        self.history_expert_gpu[k, expert_selected ,gpu_selected] ^= 1   
                        if np.sum(self.history_expert_gpu[k,:,:]) > self.number_of_experts * self.number_of_gpus * 0.15:
                            self.history_expert_gpu[k,expert_selected,gpu_selected] ^= 1
                        else:
                            has_replica_change = True
            
            # 向量化更新专家节点（所有专家，使用向量化）
            # 关键修复：传递layer_id参数，以便更新正确的per-layer历史记录
            self._update_expert_nodes_vectorized(k, data, layer_id=layer_id)
            
            # 根据是否有副本变化选择更新策略
            # 关键设计：如果layer_id不为None（layer级别操作），则不更新GPU历史记录
            # GPU历史记录应该只在全局step中更新（反映实际的全局GPU负载）
            update_gpu_history = (layer_id is None)
            if has_replica_change:
                # 增量更新：只更新受影响的GPU链接（O(num_gpus) 而不是 O(num_gpus^2)）
                is_add_replica = (self.history_expert_gpu[k, expert_selected, gpu_selected] == 1)
                self._update_gpu_links_incremental(k, expert_selected, gpu_selected, data)
                # GPU节点增量更新：只更新受影响的GPU（O(1) 而不是 O(num_gpus)）
                # 传递update_history参数，控制是否更新GPU历史记录
                self._update_gpu_nodes_incremental(k, expert_selected, gpu_selected, data, is_add_replica, update_history=update_gpu_history)
            else:
                # 没有副本变化，但数据可能变化，仍然需要更新链接
                # 使用向量化方法（全量更新，但已经优化过）
                self._update_gpu_links_vectorized(k, data)
                # 传递update_history参数，控制是否更新GPU历史记录
                self._update_gpu_nodes_vectorized(k, data, update_history=update_gpu_history)
            
            self.gpu_nodes = self.expert_load
            self.expert_nodes = self.current_token   
        return self.expert_nodes, self.gpu_nodes, self.gpu_links, self.history_expert_gpu


