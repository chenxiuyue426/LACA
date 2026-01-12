import numpy as np
import torch
import torch.distributed
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import time
import os
import sys
import hashlib

# 处理相对导入：支持直接运行和作为模块导入
try:
    from .Params import configs
    from .agent_utils import greedy_select_action, select_gpus
except ImportError:
    # 如果相对导入失败，直接导入模块文件（避免触发 __init__.py）
    # 添加当前目录到路径，直接导入模块文件
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    # 直接导入模块文件，避免通过包导入触发 __init__.py
    import importlib.util
    
    # 1. 先加载 Params 模块
    spec_params = importlib.util.spec_from_file_location("fmoe.Params", os.path.join(current_dir, "Params.py"))
    Params_module = importlib.util.module_from_spec(spec_params)
    # 将模块注册到 sys.modules，这样相对导入可以找到它
    sys.modules['fmoe.Params'] = Params_module
    sys.modules['fmoe'] = type(sys)('fmoe')  # 创建一个假的 fmoe 包
    sys.modules['fmoe'].Params = Params_module
    spec_params.loader.exec_module(Params_module)
    configs = Params_module.configs
    
    # 2. 加载 agent_utils 模块（它内部有 from .Params import configs）
    spec_agent_utils = importlib.util.spec_from_file_location("fmoe.agent_utils", os.path.join(current_dir, "agent_utils.py"))
    agent_utils_module = importlib.util.module_from_spec(spec_agent_utils)
    # 设置 __package__ 和 __name__ 以便相对导入工作
    agent_utils_module.__package__ = 'fmoe'
    agent_utils_module.__name__ = 'fmoe.agent_utils'
    # 将 Params 模块注入到 agent_utils 的命名空间
    agent_utils_module.Params = Params_module
    sys.modules['fmoe.agent_utils'] = agent_utils_module
    spec_agent_utils.loader.exec_module(agent_utils_module)
    greedy_select_action = agent_utils_module.greedy_select_action
    select_gpus = agent_utils_module.select_gpus
INIT = configs.Init

# Memory class for storing trajectories
class Memory:
    """
    Memory类：存储RL训练的轨迹数据
    支持按iteration和layer组织数据（参考Magi的设计）
    """
    def __init__(self, support_cross_iteration=False):
        # 基础数据结构（按layer顺序存储）
        self.data = []  # token trace log
        self.expert_node_fea = []  # expert node features
        self.expert_link_fea = []  # expert link features (未使用)
        self.expert_selection = []  # expert actions
        self.mask_expert = []
        self.expert_logprobs = []  # expert log probabilities (按iteration组织)
        
        self.gpu_node_fea = []  # gpu node features
        self.gpu_link_fea = []  # gpu link features
        self.gpu_selection = []  # gpu actions
        self.mask_gpu = []
        self.gpu_logprobs = []  # gpu log probabilities (按iteration组织)
        
        self.exp_gpu_history = []  # replica map (放置方案历史)
        self.env_rewards = []  # rewards (按iteration组织，每个iteration是tensor)
        self.env_done = []  # done flags (按iteration组织，每个iteration是tensor)
        self.values_expert = []  # expert critic value predictions (按iteration组织)
        self.values_gpu = []  # gpu critic value predictions (按iteration组织)
        self.update_nodes = []  # precomputed update_nodes
        self.update_links = []  # precomputed update_links
        
        # 跨iteration支持（参考Magi的time tracking机制）
        self.support_cross_iteration = support_cross_iteration
        if self.support_cross_iteration:
            # 按iteration组织的数据（用于跨iteration学习）
            # 格式：{iteration: {layer: data}}
            self.iteration_data = {}  # 存储每个iteration的数据
            # 时间记录（参考Magi的pl_record_fowd_time）
            # 格式：{'iteration': [layer_time1, layer_time2, ...], ...}
            self.iteration_times = {}  # 记录每个iteration-layer的执行时间
            self.iteration_rewards = {}  # 记录每个iteration的总体reward
            self.iteration_latencies = {}  # 记录每个iteration的latency信息
        
        # Latency计算缓存（性能优化）
        self._latency_cache = {}  # 缓存RL latency计算结果
        self._baseline_latency_cache = {}  # 缓存baseline latency计算结果
        self._cache_hits = 0  # 缓存命中次数
        self._cache_misses = 0  # 缓存未命中次数
    
    def add_iteration_data(self, iteration, layer_id, data_dict):
        """
        添加特定iteration和layer的数据（用于跨iteration学习）
        
        Args:
            iteration: 迭代次数
            layer_id: Layer索引
            data_dict: 包含该layer的数据的字典
        """
        if not self.support_cross_iteration:
            return
        
        if iteration not in self.iteration_data:
            self.iteration_data[iteration] = {}
        
        self.iteration_data[iteration][layer_id] = data_dict
    
    def get_iteration_data(self, iteration, layer_id=None):
        """
        获取特定iteration的数据
        
        Args:
            iteration: 迭代次数
            layer_id: Layer索引（可选，如果为None则返回整个iteration的数据）
        
        Returns:
            数据字典或数据列表
        """
        if not self.support_cross_iteration or iteration not in self.iteration_data:
            return None
        
        if layer_id is None:
            return self.iteration_data[iteration]
        else:
            return self.iteration_data[iteration].get(layer_id, None)
    
    def record_iteration_time(self, iteration, layer_id, latency_rl, latency_baseline, speedup):
        """
        记录iteration和layer的执行时间信息（参考Magi的time tracking）
        
        Args:
            iteration: 迭代次数
            layer_id: Layer索引
            latency_rl: RL策略的latency
            latency_baseline: Baseline的latency
            speedup: Speedup比率
        """
        if not self.support_cross_iteration:
            return
        
        if iteration not in self.iteration_times:
            self.iteration_times[iteration] = {}
        
        self.iteration_times[iteration][layer_id] = {
            'latency_rl': latency_rl,
            'latency_baseline': latency_baseline,
            'speedup': speedup
        }
    
    def get_cached_latency(self, cache_key):
        """获取缓存的latency值"""
        if cache_key in self._latency_cache:
            self._cache_hits += 1
            return self._latency_cache[cache_key]
        self._cache_misses += 1
        return None
    
    def set_cached_latency(self, cache_key, latency_value):
        """设置latency缓存值"""
        self._latency_cache[cache_key] = latency_value
        # 限制缓存大小，避免内存爆炸（保留最近1000个）
        if len(self._latency_cache) > 1000:
            # 删除最旧的条目
            oldest_key = next(iter(self._latency_cache))
            del self._latency_cache[oldest_key]
    
    def get_cached_baseline_latency(self, cache_key):
        """获取缓存的baseline latency值"""
        if cache_key in self._baseline_latency_cache:
            return self._baseline_latency_cache[cache_key]
        return None
    
    def set_cached_baseline_latency(self, cache_key, latency_value):
        """设置baseline latency缓存值"""
        self._baseline_latency_cache[cache_key] = latency_value
        if len(self._baseline_latency_cache) > 1000:
            oldest_key = next(iter(self._baseline_latency_cache))
            del self._baseline_latency_cache[oldest_key]
    
    def analyze_cross_iteration_performance(self, print_summary=True):
        """
        分析跨iteration的性能变化（分析工具）
        
        Args:
            print_summary: 是否打印摘要信息
        
        Returns:
            analysis_dict: 包含分析结果的字典
        """
        if not self.support_cross_iteration or not self.iteration_times:
            return None
        
        analysis = {
            'iterations': sorted(self.iteration_times.keys()),
            'latency_rl_by_iteration': [],
            'latency_baseline_by_iteration': [],
            'speedup_by_iteration': [],
            'latency_rl_by_layer': {},
            'speedup_by_layer': {},
            'cache_stats': {
                'hits': self._cache_hits,
                'misses': self._cache_misses,
                'hit_rate': self._cache_hits / (self._cache_hits + self._cache_misses) if (self._cache_hits + self._cache_misses) > 0 else 0.0
            }
        }
        
        # 按iteration聚合
        for iteration in analysis['iterations']:
            layer_times = self.iteration_times[iteration]
            if layer_times:
                avg_latency_rl = np.mean([v['latency_rl'] for v in layer_times.values()])
                avg_latency_baseline = np.mean([v['latency_baseline'] for v in layer_times.values()])
                avg_speedup = np.mean([v['speedup'] for v in layer_times.values()])
                analysis['latency_rl_by_iteration'].append(avg_latency_rl)
                analysis['latency_baseline_by_iteration'].append(avg_latency_baseline)
                analysis['speedup_by_iteration'].append(avg_speedup)
        
        # 按layer聚合
        all_layers = set()
        for iteration_data in self.iteration_times.values():
            all_layers.update(iteration_data.keys())
        
        for layer_id in sorted(all_layers):
            layer_latencies = []
            layer_speedups = []
            for iteration in analysis['iterations']:
                if layer_id in self.iteration_times[iteration]:
                    layer_latencies.append(self.iteration_times[iteration][layer_id]['latency_rl'])
                    layer_speedups.append(self.iteration_times[iteration][layer_id]['speedup'])
            if layer_latencies:
                analysis['latency_rl_by_layer'][layer_id] = {
                    'mean': np.mean(layer_latencies),
                    'std': np.std(layer_latencies),
                    'min': np.min(layer_latencies),
                    'max': np.max(layer_latencies),
                    'trend': layer_latencies[-1] - layer_latencies[0] if len(layer_latencies) > 1 else 0.0
                }
                analysis['speedup_by_layer'][layer_id] = {
                    'mean': np.mean(layer_speedups),
                    'std': np.std(layer_speedups),
                    'min': np.min(layer_speedups),
                    'max': np.max(layer_speedups),
                    'trend': layer_speedups[-1] - layer_speedups[0] if len(layer_speedups) > 1 else 0.0
                }
        
        if print_summary:
            print("\n=== 跨Iteration性能分析 ===")
            print(f"迭代次数: {len(analysis['iterations'])}")
            if analysis['latency_rl_by_iteration']:
                print(f"\n平均Latency (RL): {np.mean(analysis['latency_rl_by_iteration']):.4f} "
                      f"(min: {np.min(analysis['latency_rl_by_iteration']):.4f}, "
                      f"max: {np.max(analysis['latency_rl_by_iteration']):.4f})")
                print(f"平均Speedup: {np.mean(analysis['speedup_by_iteration']):.4f} "
                      f"(min: {np.min(analysis['speedup_by_iteration']):.4f}, "
                      f"max: {np.max(analysis['speedup_by_iteration']):.4f})")
                if len(analysis['speedup_by_iteration']) > 1:
                    speedup_trend = analysis['speedup_by_iteration'][-1] - analysis['speedup_by_iteration'][0]
                    print(f"Speedup趋势: {speedup_trend:+.4f} "
                          f"({'↑' if speedup_trend > 0 else '↓' if speedup_trend < 0 else '→'})")
            
            print(f"\n缓存统计: 命中率 {analysis['cache_stats']['hit_rate']*100:.1f}% "
                  f"({analysis['cache_stats']['hits']} hits, {analysis['cache_stats']['misses']} misses)")
            
            if analysis['latency_rl_by_layer']:
                print(f"\n按Layer统计 (前5个):")
                for layer_id in sorted(analysis['latency_rl_by_layer'].keys())[:5]:
                    layer_info = analysis['latency_rl_by_layer'][layer_id]
                    speedup_info = analysis['speedup_by_layer'][layer_id]
                    print(f"  Layer {layer_id}: Latency={layer_info['mean']:.4f}±{layer_info['std']:.4f}, "
                          f"Speedup={speedup_info['mean']:.4f}±{speedup_info['std']:.4f}, "
                          f"趋势={speedup_info['trend']:+.4f}")
        
        return analysis
    
    def clear_memory(self):
        """清理所有memory数据"""
        del self.data[:]
        del self.expert_link_fea[:]
        del self.expert_node_fea[:]
        del self.expert_selection[:]
        del self.mask_expert[:]
        del self.expert_logprobs[:]
        del self.gpu_node_fea[:]
        del self.gpu_link_fea[:]
        del self.gpu_selection[:]
        del self.mask_gpu[:]
        del self.gpu_logprobs[:]
        del self.env_rewards[:]
        del self.env_done[:]
        del self.values_expert[:]
        del self.values_gpu[:]
        del self.update_nodes[:]
        del self.update_links[:]
        del self.exp_gpu_history[:]
        
        # 清理跨iteration数据
        if self.support_cross_iteration:
            self.iteration_data.clear()
            self.iteration_times.clear()
            self.iteration_rewards.clear()
            self.iteration_latencies.clear()
        
        torch.cuda.empty_cache()

def initialize_weights(model):
    for name, p in model.named_parameters():
        if 'weight' in name:
            if len(p.size()) >= 2:
                nn.init.orthogonal_(p, gain=1)
        elif 'bias' in name:
            nn.init.constant_(p, 0)

class MLP(nn.Module):
    """ Multi-Layer Perceptron with a variable number of hidden layers """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)])
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        if INIT:
            self._initialize_weights()

    def _initialize_weights(self):
        for layer in self.layers:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        nn.init.kaiming_uniform_(self.output_layer.weight, nonlinearity='relu')
        if self.output_layer.bias is not None:
            nn.init.zeros_(self.output_layer.bias)

    def forward(self, x):
        for layer in self.layers:
            x = self.relu(layer(x))
        return self.output_layer(x)

class MLPbm(nn.Module):
    """ Multi-Layer Perceptron with a variable number of hidden layers """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super(MLPbm, self).__init__()
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            # self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        if INIT:
            self._initialize_weights()
    
    def _initialize_weights(self):
        for layer in self.layers:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        nn.init.kaiming_uniform_(self.output_layer.weight, nonlinearity='relu')
        if self.output_layer.bias is not None:
            nn.init.zeros_(self.output_layer.bias)

    def forward(self, x):
        '''
        expert actor forward
        '''
        for layer in self.layers:
            x = layer(x)
            
            x = self.relu(x)

        return self.output_layer(x)

class MLPtanh(nn.Module):
    """ Multi-Layer Perceptron with a variable number of hidden layers and Tanh activation """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super(MLPtanh, self).__init__()
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            # self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.tanh = nn.Tanh()
        if INIT:
            self._initialize_weights()
    
    def _initialize_weights(self):
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.output_layer.weight)
        if self.output_layer.bias is not None:
            nn.init.zeros_(self.output_layer.bias)

    def forward(self, x):

        for layer in self.layers:
            x = layer(x)
            x = self.tanh(x)

        return self.output_layer(x)

import torch
import torch.nn as nn
import torch.nn.functional as F
class GNNLayer(nn.Module):
    def __init__(self, 
                 feature_dim,
                 eps,
                 hidden_dim,
                 output_dim,
                 num_mlp_layers,
                 k,
                 mask_value=-1e6,
                 use_normalization=True,
                 topk_strategy='fixed',
                 topk_threshold_ratio=0.1,
                 topk_min_neighbors=1,
                 topk_use_attention=False):
        """
        GNN层
        
        Args:
            feature_dim: 输入特征维度
            eps: 残差连接权重
            hidden_dim: 隐藏层维度
            output_dim: 输出维度
            num_mlp_layers: MLP层数
            k: Top-K邻居数（固定策略下的K值）
            mask_value: 掩码值（用于masked_fill，默认-1e6）
            use_normalization: 是否使用归一化（默认True）
            topk_strategy: Top-K策略（'fixed': 固定K, 'adaptive': 自适应K, 'threshold': 阈值过滤）
            topk_threshold_ratio: 阈值比例（自适应策略下，相对于最大权重的比例，默认0.1）
            topk_min_neighbors: 最小邻居数（默认1）
            topk_use_attention: 是否使用注意力机制替代简单的Top-K（默认False）
        """
        super(GNNLayer, self).__init__()
        
        self.feature_dim = feature_dim
        self.eps = eps
        self.k = k
        self.output_dim = output_dim
        self.mask_value = mask_value
        self.use_normalization = use_normalization
        self.topk_strategy = topk_strategy
        self.topk_threshold_ratio = topk_threshold_ratio
        self.topk_min_neighbors = topk_min_neighbors
        self.topk_use_attention = topk_use_attention
        self.mlp = MLPtanh(feature_dim, hidden_dim, output_dim, num_mlp_layers)
        
    def forward(self, h, adj):
        """
        :param h: 节点特征 (batch_size, num_nodes, feature_dim)
        :param adj: 邻接矩阵 (batch_size, num_nodes, num_nodes)
        :return: 更新后的节点特征 (batch_size, num_nodes, output_dim)
        """
        batch_size, num_nodes, _ = h.size()
        k = adj.size(-1) // 2
        adj = adj[... , :k]
        
        # 1. 灵活的Top-K邻居选择策略
        if self.topk_strategy == 'adaptive':
            # 自适应Top-K：根据边的权重分布动态调整K
            # 计算每个节点的最大权重
            max_weights = adj.max(dim=-1, keepdim=True)[0]  # (batch_size, num_nodes, 1)
            # 动态阈值：最大权重的topk_threshold_ratio倍
            threshold = max_weights * self.topk_threshold_ratio
            # 计算每个节点的有效邻居数（权重 > 阈值）
            valid_mask = (adj > threshold).float()  # (batch_size, num_nodes, num_nodes)
            valid_neighbors = valid_mask.sum(dim=-1)  # (batch_size, num_nodes)
            # 使用min(自适应K, 固定K)确保稳定性，并确保至少topk_min_neighbors个邻居
            adaptive_k = torch.clamp(
                valid_neighbors.min().long(), 
                min=self.topk_min_neighbors, 
                max=int(self.k)
            ).item()
            # 统一使用最小值以保持批处理效率
            k_selected = adaptive_k
            
        elif self.topk_strategy == 'threshold':
            # 阈值过滤：过滤掉权重过小的边，然后选择Top-K
            max_weights = adj.max(dim=-1, keepdim=True)[0]
            threshold = max_weights * self.topk_threshold_ratio
            # 将小于阈值的边置为0
            adj_filtered = adj * (adj > threshold).float()
            k_selected = int(self.k)
            
        else:
            # 固定Top-K策略（原策略）
            k_selected = int(self.k)
            adj_filtered = adj
        
        # 2. 执行Top-K选择（或注意力机制）
        if self.topk_use_attention:
            # 使用注意力机制替代Top-K
            # 计算注意力权重（对adj_filtered进行softmax）
            attention_weights = F.softmax(adj_filtered, dim=-1)  # (batch_size, num_nodes, num_nodes)
            # 加权聚合邻居特征
            # h: (batch_size, num_nodes, feature_dim)
            # 扩展h以便与adj对齐: (batch_size, num_nodes, num_nodes, feature_dim)
            h_expanded = h.unsqueeze(1).expand(-1, num_nodes, -1, -1)  # (batch_size, num_nodes, num_nodes, feature_dim)
            # 使用注意力权重聚合: (batch_size, num_nodes, feature_dim)
            mean_neighbors = (attention_weights.unsqueeze(-1) * h_expanded).sum(dim=2)
            
        else:
            # 传统Top-K选择
            if self.topk_strategy == 'threshold':
                topk_values, topk_indices = torch.topk(adj_filtered, k=k_selected, dim=-1)
            else:
                topk_values, topk_indices = torch.topk(adj, k=k_selected, dim=-1)
            
            # 3. 收集邻居特征
            # 扩展 h 以便索引: (batch_size, num_nodes, num_nodes, feature_dim)
            h_expanded = h.unsqueeze(2).expand(-1, -1, num_nodes, -1)
            
            # 使用 gather 收集特征: (batch_size, num_nodes, k_selected, feature_dim)
            neighbor_features = torch.gather(
                h_expanded, 
                dim=2,
                index=topk_indices.unsqueeze(-1).expand(-1, -1, -1, self.feature_dim))
            
            # 4. 计算权重（使用可配置的mask值）
            masked_weights = topk_values.float().masked_fill(topk_values == 0, self.mask_value)
            weights = F.softmax(masked_weights.float(), dim=-1)  # (batch_size, num_nodes, k_selected)
            weighted_features = neighbor_features * weights.unsqueeze(-1)
            mean_neighbors = weighted_features.sum(dim=2)  # (batch_size, num_nodes, feature_dim)
        
        # 5. 组合自身特征和邻居特征
        combined = (1 + self.eps) * h + mean_neighbors
        # 可选的归一化
        if self.use_normalization:
            combined = F.normalize(combined, p=2, dim=1)
        # 6. 通过 MLP 变换
        output = self.mlp(combined.view(batch_size * num_nodes , 1, _))

        output = output.view(batch_size, num_nodes, self.output_dim)
        
        return output

class GNN(nn.Module):
    """ Graph Neural Network consisting of multiple GNN layers """
    def __init__(self, 
                 feature_dim, 
                 num_layers, 
                 hidden_dim, 
                 output_dim, 
                 num_mlp_layers, 
                 k,
                 adj_scale=1000.0,
            eps_min=0.01,
            eps_max=0.1,
            use_residual=True,
            residual_connection='first',
            mask_value=-1e6,
            use_normalization=True,
            topk_strategy='fixed',
            topk_threshold_ratio=0.1,
            topk_min_neighbors=1,
            topk_use_attention=False):
        """
        GNN网络
        
        Args:
            feature_dim: 输入特征维度
            num_layers: GNN层数
            hidden_dim: 隐藏层维度
            output_dim: 输出维度
            num_mlp_layers: MLP层数
            k: Top-K邻居数
            adj_scale: 邻接矩阵缩放因子（默认1000.0，替代硬编码）
            eps_min: eps最小值（默认0.01）
            eps_max: eps最大值（默认0.1）
            use_residual: 是否使用残差连接（默认True）
            residual_connection: 残差连接方式（'first': 与第一层, 'previous': 与上一层, 'none': 无）
            mask_value: 掩码值（默认-1e6）
            use_normalization: 是否使用归一化（默认True）
            topk_strategy: Top-K策略（'fixed': 固定K, 'adaptive': 自适应K, 'threshold': 阈值过滤）
            topk_threshold_ratio: 阈值比例（默认0.1）
            topk_min_neighbors: 最小邻居数（默认1）
            topk_use_attention: 是否使用注意力机制（默认False）
        """
        super(GNN, self).__init__()
        self.layers = nn.ModuleList()
        self.adj_scale = adj_scale
        self.use_residual = use_residual
        self.residual_connection = residual_connection
        self.num_layers = num_layers
        
        # 使用可配置的eps范围替代硬编码
        eps_values = np.random.uniform(eps_min, eps_max, num_layers) if num_layers > 1 else [eps_min]
        
        self.layers.append(GNNLayer(feature_dim, eps_values[0], hidden_dim, hidden_dim, 
                                   num_mlp_layers, k, mask_value, use_normalization,
                                   topk_strategy, topk_threshold_ratio, topk_min_neighbors, topk_use_attention))
        for i in range(1, num_layers - 1):
            self.layers.append(GNNLayer(hidden_dim, eps_values[i], hidden_dim, hidden_dim, 
                                      num_mlp_layers, k, mask_value, use_normalization,
                                      topk_strategy, topk_threshold_ratio, topk_min_neighbors, topk_use_attention))
        if num_layers > 1:
            self.layers.append(GNNLayer(hidden_dim, eps_values[-1], hidden_dim, output_dim, 
                                      num_mlp_layers, k, mask_value, use_normalization,
                                      topk_strategy, topk_threshold_ratio, topk_min_neighbors, topk_use_attention))
        if INIT: 
            initialize_weights(self)

    def forward(self, h, adj):
        """
        Forward pass through GNN
        
        Args:
            h: 节点特征 (batch_size, num_nodes, feature_dim)
            adj: 邻接矩阵 (batch_size, num_nodes, num_nodes)
        """
        # 使用可配置的缩放因子替代硬编码的1000
        adj = adj * self.adj_scale
        
        h_initial = None
        for i, layer in enumerate(self.layers):
            h_new = layer(h, adj)
            
            # 灵活的残差连接策略
            if self.use_residual:
                if self.residual_connection == 'first':
                    # 与第一层的输出相加（原逻辑）
                    if i == 0:
                        h_initial = h_new
                    elif i != len(self.layers) - 1:
                        h_new = h_new + h_initial
                elif self.residual_connection == 'previous':
                    # 与前一层相加
                    if i > 0:
                        h_new = h_new + h
                elif self.residual_connection == 'adaptive':
                    # 自适应：第一层后都用第一层，最后一层不用
                    if i == 0:
                        h_initial = h_new
                    elif i < len(self.layers) - 1:
                        h_new = h_new + h_initial
            
            h = h_new
        
        return h


class GPU_Encoder(nn.Module):
    """ Encoder for GPUs using GNN with improved feature-embedding fusion """
    def __init__(self, 
                 gpu_feature_dim, 
                 hidden_dim, 
                 output_dim, 
                 num_layers, 
                 num_mlp_layers, 
                 k,
                 adj_scale=None,
                 eps_min=None,
                 eps_max=None,
            use_residual=None,
            residual_connection=None,
            mask_value=None,
            use_normalization=None,
            topk_strategy=None,
            topk_threshold_ratio=None,
            topk_min_neighbors=None,
            topk_use_attention=None,
            **kwargs):
        """
        GPU编码器 - 改进版：分离处理基础特征和embedding
        
        Args:
            gpu_feature_dim: 完整GPU特征维度（base_features + embedding_dim = 8 + 256 = 264，与预训练脚本的hidden_size=256保持一致）
                            注意：虽然接收总维度，但会内部分离处理
            hidden_dim: 隐藏层维度
            output_dim: 输出维度
            num_layers: GNN层数
            num_mlp_layers: MLP层数
            k: Top-K邻居数
            ... (其他参数同前)
        """
        super(GPU_Encoder, self).__init__()
        
        # 从configs获取默认值（如果未提供）
        adj_scale = adj_scale if adj_scale is not None else getattr(configs, 'gnn_adj_scale', 1000.0)
        eps_min = eps_min if eps_min is not None else getattr(configs, 'gnn_eps_min', 0.01)
        eps_max = eps_max if eps_max is not None else getattr(configs, 'gnn_eps_max', 0.1)
        use_residual = use_residual if use_residual is not None else getattr(configs, 'gnn_use_residual', True)
        residual_connection = residual_connection if residual_connection is not None else getattr(configs, 'gnn_residual_connection', 'first')
        mask_value = mask_value if mask_value is not None else getattr(configs, 'gnn_mask_value', -1e6)
        use_normalization = use_normalization if use_normalization is not None else getattr(configs, 'gnn_use_normalization', True)
        topk_strategy = topk_strategy if topk_strategy is not None else getattr(configs, 'gnn_topk_strategy', 'fixed')
        topk_threshold_ratio = topk_threshold_ratio if topk_threshold_ratio is not None else getattr(configs, 'gnn_topk_threshold_ratio', 0.1)
        topk_min_neighbors = topk_min_neighbors if topk_min_neighbors is not None else getattr(configs, 'gnn_topk_min_neighbors', 1)
        topk_use_attention = topk_use_attention if topk_use_attention is not None else getattr(configs, 'gnn_topk_use_attention', False)
        
        # Extract dimensions from configs
        # gpu_feature_dim传入的是total (264或265，如果有node_type marker)，但我们需要分离处理
        # Note: update_nodes may have an extra dimension for node_type marker (0=current, 1=potential)
        self.base_feature_dim = getattr(configs, 'gpu_feature_dim', 8)
        self.embedding_dim = getattr(configs, 'rnn_hidden_dim', 256)  # 与预训练脚本的hidden_size=256保持一致
        self.has_node_type_marker = True  # Flag to indicate if node_type marker is present
        
        # Expected base dimensions (without node_type marker)
        expected_base_dim = self.base_feature_dim + self.embedding_dim  # 8 + 256 = 264（与预训练脚本的hidden_size=256保持一致）
        
        # If gpu_feature_dim includes node_type marker, it will be 265
        # We'll handle this in forward by checking the actual dimension
        
        # Separate GNN for base features only
        self.gnn = GNN(
            self.base_feature_dim,  # Only base features, embedding handled separately
            num_layers, 
            hidden_dim, 
            hidden_dim,  # Output to hidden_dim for fusion
            num_mlp_layers, 
            k,
            adj_scale=adj_scale,
            eps_min=eps_min,
            eps_max=eps_max,
            use_residual=use_residual,
            residual_connection=residual_connection,
            mask_value=mask_value,
            use_normalization=use_normalization,
            topk_strategy=topk_strategy,
            topk_threshold_ratio=topk_threshold_ratio,
            topk_min_neighbors=topk_min_neighbors,
            topk_use_attention=topk_use_attention
        )
        
        # Embedding processor: 渐进式压缩以充分利用256维embedding信息
        # 方案A：256→128→64（逐步压缩，保留更多信息）
        # 这比直接256→64压缩能更好地利用预训练的LSTM embedding
        self.embedding_processor = nn.Sequential(
            nn.Linear(self.embedding_dim, hidden_dim * 2),  # 256 → 128（如果hidden_dim=64）
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim)  # 128 → 64
        )
        
        # Fusion layer: learnable combination of base features and embedding
        # This replaces hard concatenation with learned fusion
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # base_embedding + embedding_processed
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        if INIT:
            initialize_weights(self)

    def forward(self, gpu_nodes, gpu_links):
        """
        Forward pass with improved feature-embedding fusion
        
        Args:
            gpu_nodes: [batch_size, n_nodes, total_dim] 
                      where total_dim = base_feature_dim + embedding_dim [+ node_type_marker]
                      n_nodes can be n_g (current state) or n_g * 2 (current + potential states)
            gpu_links: [batch_size, n_nodes, n_nodes, ...]
        """
        batch_size, n_nodes, total_dim = gpu_nodes.shape
        
        # Check if node_type marker is present (last dimension)
        expected_base_dim = self.base_feature_dim + self.embedding_dim  # 8 + 256 = 264（与预训练脚本的hidden_size=256保持一致）
        has_type_marker = (total_dim == expected_base_dim + 1)  # 265 if node_type marker present
        
        if total_dim < expected_base_dim:
            raise RuntimeError(
                f"gpu_nodes dimension mismatch: got {total_dim}, expected at least {expected_base_dim}. "
                f"Expected base_feature_dim={self.base_feature_dim}, embedding_dim={self.embedding_dim}"
            )
        
        # Extract node_type marker if present (for potential use in GNN)
        if has_type_marker:
            node_type = gpu_nodes[:, :, -1:]  # [batch, n_nodes, 1] - 0=current, 1=potential
            feature_dim = total_dim - 1
        else:
            feature_dim = total_dim
        
        # Separate base features and embedding
        base_features = gpu_nodes[:, :, :self.base_feature_dim]  # [batch, n_nodes, 8]
        aggregated_embedding = gpu_nodes[:, :, self.base_feature_dim:self.base_feature_dim + self.embedding_dim]  # [batch, n_nodes, 256]（与预训练脚本一致）
        
        # Use node_type marker to condition processing (if available)
        # This allows GNN to distinguish between current state (type=0) and potential state (type=1) nodes
        # This is more elegant than having duplicate nodes without clear distinction
        embedding_processed = self.embedding_processor(aggregated_embedding)  # [batch, n_nodes, hidden_dim]
        
        if has_type_marker:
            # Add type information to processed embedding
            # Type marker helps GNN learn to distinguish current vs potential states
            # Potential nodes (type=1) get a small additive signal
            type_signal = node_type.expand(-1, -1, embedding_processed.shape[-1])  # [batch, n_nodes, hidden_dim]
            embedding_processed = embedding_processed + 0.1 * type_signal  # Small additive signal
        
        # Process base features through GNN
        # GNN can implicitly learn to distinguish nodes via graph structure and features
        base_embeddings = self.gnn(base_features, gpu_links[:, :, :, 0])  # [batch, n_nodes, hidden_dim]
        
        # Fuse base features and embedding using learned fusion
        fused_features = torch.cat([base_embeddings, embedding_processed], dim=-1)  # [batch, n_nodes, hidden_dim * 2]
        node_embeddings = self.fusion_layer(fused_features)  # [batch, n_nodes, output_dim]
        
        global_embedding = node_embeddings.mean(dim=1)  # [batch, output_dim]
        return node_embeddings, global_embedding
    
class Expert_Decoder(nn.Module):
    """ Multi-Layer MLP Actor for decoding actions based on combined embeddings """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super(Expert_Decoder, self).__init__()
        self.mlp = MLPbm(input_dim, hidden_dim, output_dim, num_layers)
        if INIT:
            initialize_weights(self)

    def forward(self, h_node, h_global):

        h_global_expanded = h_global.unsqueeze(1).expand(-1, h_node.size(1), -1)
        h_combined = torch.cat([h_node, h_global_expanded], dim=-1)

        batch_size, expert_num, feature_dim = h_combined.size()
        h_combined = h_combined.view(batch_size * expert_num, feature_dim)
        action_scores = self.mlp(h_combined).view(batch_size, expert_num, -1).squeeze(-1)

        # action_scores = self.mlp(h_combined).squeeze(-1)
        # Masking and softmax
        action_probs = F.softmax(action_scores, dim=1)
        
        # Sampling or greedy action selection
        if self.training:  # Sampling strategy during training
            distribution = torch.distributions.Categorical(action_probs)
            action = distribution.sample()
        else:  # Greedy strategy during evaluation
            action = torch.argmax(action_probs, dim=1)

        return action_probs, action

class GPU_Decoder(nn.Module):
    """
      Actor to compute GPU action scores 
      based on combined embeddings
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super(GPU_Decoder, self).__init__()
        # hidden_dim = 2048
        # Fix: input_dim already includes expert_confidence_embedding if applicable
        # h_combined = [h_node, h_global_expanded], both have dimension input_dim
        # So h_combined dimension = input_dim * 2
        combined_input_dim = input_dim * 2
        self.mlp = MLPtanh(combined_input_dim, hidden_dim, output_dim, num_layers)
        if INIT:
            initialize_weights(self)

    def forward(self, h_node, h_global,old_policy):
        """
        Forward pass of GPU_Decoder.
        
        Args:
            h_node: [batch_size, n_nodes, input_dim] - node embeddings from encoder
            h_global: [batch_size, input_dim] - global embedding from encoder
            old_policy: whether using old policy (for compatibility)
            
        Returns:
            action_probs: [batch_size, n_nodes] - action probabilities
        """
        # Expand global embedding to match node dimension
        h_global_expanded = h_global.unsqueeze(1).expand(-1, h_node.size(1), -1)
        
        # Concatenate node and global embeddings
        # h_node shape: [batch_size, n_nodes, input_dim]
        # h_global_expanded shape: [batch_size, n_nodes, input_dim]
        # h_combined shape: [batch_size, n_nodes, input_dim * 2]
        h_combined = torch.cat([h_node, h_global_expanded], dim=-1)
        
        # CRITICAL FIX: After fixing GPU_ACTOR.forward to always provide consistent dimensions,
        # we should not need dynamic dimension adjustment. However, we keep a safety check
        # for backward compatibility and to catch any unexpected dimension mismatches.
        expected_input_dim = self.mlp.layers[0].in_features  # Should be input_dim * 2
        actual_input_dim = h_combined.shape[-1]
        
        if actual_input_dim != expected_input_dim:
            # This should not happen after the fix, but we keep it as a safety check
            import warnings
            warnings.warn(
                f"GPU_Decoder: Dimension mismatch detected! "
                f"Expected {expected_input_dim}, got {actual_input_dim}. "
                f"This may indicate a bug in GPU_ACTOR.forward. "
                f"Attempting to adjust dimensions, but this may affect performance.",
                RuntimeWarning
            )
            if actual_input_dim < expected_input_dim:
                # Pad with zeros
                padding = torch.zeros(
                    *h_combined.shape[:-1], 
                    expected_input_dim - actual_input_dim,
                    device=h_combined.device,
                    dtype=h_combined.dtype
                )
                h_combined = torch.cat([h_combined, padding], dim=-1)
            elif actual_input_dim > expected_input_dim:
                # Truncate (shouldn't happen, but handle it)
                h_combined = h_combined[..., :expected_input_dim]
        
        # Normalize and compute action scores
        h_combined = F.normalize(h_combined, p=1, dim=2)
        action_scores = self.mlp(h_combined).squeeze(-1)
        # mask = torch.ones_like(action_scores, dtype=torch.bool)
        # mask[:, action_scores.shape[1] // 2:] = False  # 前一半设置为 False
        action_probs = F.softmax(action_scores, dim = 1)
        action_probs = action_probs.masked_fill(action_probs < 1 / action_probs.size(1), 0)
        # print(action_probs)
        # action_probs = F.softmax(action_scores, dim = 1)
        return action_probs

class EXPERT_ACTOR(nn.Module):
    def __init__(self,expert_feature_dim,
                 rnn_hidden_dim, 
                 hidden_dim, 
                 num_layers, 
                 old_policy,
                 rnn_num_layers = None,  # 从configs获取，默认None表示使用配置值
                 gpu_load_dim = 4,  # Dimension for GPU load summary (compute, comm, replica, queue)
                 *args,
                 **kwargs):
        '''
        One of the RL agent to select actions to choose experts.
        Improved: Now considers GPU load information when selecting experts.
        '''
        super(EXPERT_ACTOR,self).__init__()

        self.old_policy = old_policy
        input_dim = expert_feature_dim
        self.output_dim = 1
        self.rnn_hidden_dim = rnn_hidden_dim
        self.hidden_dim = hidden_dim  # 保存hidden_dim以便在forward中使用
        # 从configs获取rnn_num_layers，如果没有传入且configs中也没有，则使用默认值4
        if rnn_num_layers is None:
            self.rnn_num_layers = getattr(configs, 'rnn_num_layers', 4)
        else:
            self.rnn_num_layers = rnn_num_layers
        self.gpu_load_dim = gpu_load_dim
        
        # Layer Normalization for feature stabilization (解决特征值尺度差异问题)
        # 在输入RNN前对特征进行LayerNorm，进一步稳定不同尺度的特征
        use_layer_norm = getattr(configs, 'use_feature_layer_norm', True)
        layer_norm_eps = getattr(configs, 'feature_layer_norm_eps', 1e-5)
        if use_layer_norm:
            self.feature_layer_norm = nn.LayerNorm(expert_feature_dim, eps=layer_norm_eps)
        else:
            self.feature_layer_norm = None
        
        # RNN for processing expert features
        # 使用self.rnn_num_layers（已从configs获取或使用默认值4）
        self.rnn = nn.LSTM(input_size=expert_feature_dim, 
                          hidden_size=rnn_hidden_dim, 
                          num_layers=self.rnn_num_layers,  # 从configs获取，默认4（与预训练脚本的num_layers=4保持一致）
                          batch_first=True)
        self.proj = nn.Linear(rnn_hidden_dim, expert_feature_dim)
        nn.init.xavier_uniform_(self.proj.weight)
        
        # GPU load processor: aggregates GPU load information
        # Input: gpu_load summary (mean pooling of GPU features)
        # Output: gpu_load_embedding for conditioning expert selection
        self.gpu_load_processor = nn.Sequential(
            nn.Linear(gpu_load_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)
        )
        
        # Enhanced MLP: combines expert features with GPU load context
        # Input: expert_feature_dim (from RNN) + gpu_load_embedding
        combined_dim = expert_feature_dim + hidden_dim // 2
        self.mlp = MLPbm(combined_dim, hidden_dim, 1, num_layers)
        
        # 缓存expert_feature_scales（避免每次forward都创建tensor）
        default_expert_scales = [1e3, 1, 1e2, 1e6, 1e3, 1, 1e3, 1]
        config_scales = getattr(configs, 'expert_feature_scales', None)
        if config_scales is not None and len(config_scales) >= 8:
            self.register_buffer('expert_scales_base', torch.tensor(config_scales[:8]))
        else:
            self.register_buffer('expert_scales_base', torch.tensor(default_expert_scales))
        
        for param in self.rnn.parameters():
            param.data = param.data.contiguous()
        self.rnn.flatten_parameters()
        
    def forward(self, ep_nodes, gpu_load_summary=None, hidden_state=None,old_policy=True,LSTM=True):
        
        # ep_nodes =  F.normalize(ep_nodes, p=2, dim=1)
        # print(ep_nodes)
        batch_size, num_expert, feature_dim = ep_nodes.shape
        # Use the device of the input tensor instead of configs.device to avoid device mismatch
        # 优化后：Expert特征8维，提供完整的归一化scales
        # [0]: 当前负载 (0~1e6), [1]: 副本数 (0~8), [2]: 需要传输的令牌数 (0~1e5)
        # [3]: 负载方差 (0~1e6), [4]: 负载趋势 (-1e3~1e3), [5]: 副本利用率 (0~1)
        # [6]: 负载不均衡度 (-1e3~1e3), [7]: 预留特征
        # 使用缓存的scales（在__init__中已注册为buffer）
        expert_scales = self.expert_scales_base.to(device=ep_nodes.device, dtype=ep_nodes.dtype)
        # 确保scales长度匹配特征维度（处理维度不匹配的情况）
        if expert_scales.shape[0] < feature_dim:
            scales = torch.cat([expert_scales, expert_scales[-1].repeat(feature_dim - expert_scales.shape[0])])
        elif expert_scales.shape[0] > feature_dim:
            scales = expert_scales[:feature_dim]
        else:
            scales = expert_scales
        
        # 归一化：除以scales（添加小的epsilon防止除零）
        scales_safe = scales + 1e-8
        ep_nodes = ep_nodes / scales_safe
        
        
        # Layer Normalization：进一步稳定特征值尺度差异
        # 在输入RNN前应用LayerNorm，确保所有特征维度在相同的分布范围内
        if self.feature_layer_norm is not None:
            # Reshape for LayerNorm: (batch_size * num_expert, feature_dim)
            ep_nodes_flat = ep_nodes.view(batch_size * num_expert, feature_dim)
            ep_nodes_normalized = self.feature_layer_norm(ep_nodes_flat)
            # Reshape back: (batch_size * num_expert, 1, feature_dim)
            ep_nodes = ep_nodes_normalized.view(batch_size * num_expert, 1, feature_dim)
        else:
            # Reshape input to (batch_size * num_expert, 1, feature_dim)
            ep_nodes = ep_nodes.view(batch_size * num_expert, 1, feature_dim)
        
        # Initialize hidden state if not provided
        if hidden_state is None:
            hidden_state = (
                torch.zeros(self.rnn_num_layers, batch_size * num_expert, self.rnn_hidden_dim).to(ep_nodes.device),
                torch.zeros(self.rnn_num_layers, batch_size * num_expert, self.rnn_hidden_dim).to(ep_nodes.device)
            )
        self.rnn.flatten_parameters()
        # Pass through RNN
        ep_nodes = ep_nodes.float()
        rnn_output, hidden_state = self.rnn(ep_nodes, hidden_state)

        # rnn_output =  F.normalize(rnn_output, p=2, dim=0)
        # Reshape output to (batch_size, num_expert, rnn_hidden_dim)
        # RNN output shape is (batch_size * num_expert, seq_len=1, rnn_hidden_dim)
        # We need to reshape to (batch_size, num_expert, rnn_hidden_dim)
        # First squeeze the seq_len dimension, then reshape
        if rnn_output.shape[1] == 1:
            rnn_output = rnn_output.squeeze(1)  # (batch_size * num_expert, rnn_hidden_dim)
        rnn_output = rnn_output.view(batch_size, num_expert, self.rnn_hidden_dim)
        output = self.proj(rnn_output)
        if LSTM:
            output = output + ep_nodes.view(batch_size, num_expert, feature_dim)
        else:
            output = ep_nodes.view(batch_size, num_expert, feature_dim)
        output = F.normalize(output, p=2, dim=2)
        
        # Incorporate GPU load information if available
        # 改进：即使gpu_load_summary为None，也通过gpu_load_processor处理零值
        # 这样模型可以学习如何处理"缺失信息"，而不是直接使用零embedding
        if gpu_load_summary is None:
            # 创建零值的gpu_load_summary，让gpu_load_processor学习处理缺失信息
            batch_size = output.shape[0]
            gpu_load_summary = torch.zeros(batch_size, self.gpu_load_dim, 
                                          device=output.device, dtype=output.dtype)
        
        # Process GPU load summary (无论是否为None，都通过processor处理)
        # gpu_load_summary: [batch_size, gpu_load_dim] - summary of current GPU load
        gpu_load_embedding = self.gpu_load_processor(gpu_load_summary)  # [batch_size, hidden_dim // 2]
        # Expand to match expert dimension: [batch_size, num_expert, hidden_dim // 2]
        # Use repeat instead of expand to avoid view operations
        num_expert = output.shape[1]
        gpu_load_embedding = gpu_load_embedding.unsqueeze(1).repeat(1, num_expert, 1)
        # Concatenate expert features with GPU load context
        output_with_load = torch.cat([output, gpu_load_embedding], dim=-1)  # [batch_size, num_expert, expert_feature_dim + hidden_dim // 2]
        
        action_scores = self.mlp(output_with_load).squeeze(-1)
        action_probs = F.softmax(action_scores, dim=1)
        dist = torch.distributions.Categorical(action_probs)
        # 使用torch.rand替代random.random，避免import开销，且自动在正确device上
        if configs.epsilon > 0 and torch.rand(1, device=action_probs.device).item() <= configs.epsilon:
            expert_chosen = dist.sample()
        else:
            expert_chosen = torch.argmax(action_probs, dim=1)
        return dist.log_prob(expert_chosen), expert_chosen, action_probs, hidden_state, rnn_output


class GPU_ACTOR(nn.Module):
    def __init__(self,
                 gpu_feature_dim,
                 hidden_dim, 
                 gpu_output_dim, 
                 num_layers, 
                 num_encoder_layers,
                 num_decoder_layers,
                 old_policy,
                 k,
                 expert_confidence_dim = 1,  # Dimension for expert selection confidence
                 *args,
                 **kwargs):
        super(GPU_ACTOR,self).__init__()

        self.old_policy = old_policy
        self.expert_confidence_dim = expert_confidence_dim
        self.hidden_dim = hidden_dim  # 保存hidden_dim以便在forward中使用
        self.gpu_output_dim = gpu_output_dim  # 保存gpu_output_dim以便在forward中使用
        
        # 缓存gpu_base_feature_scales（避免每次forward都创建tensor）
        default_gpu_base_scales = [2e4, 1e4, 1, 1e3, 1, 1, 1, 1]
        config_gpu_scales = getattr(configs, 'gpu_base_feature_scales', None)
        if config_gpu_scales is not None and len(config_gpu_scales) >= 8:
            self.register_buffer('gpu_base_scales_base', torch.tensor(config_gpu_scales[:8]))
        else:
            self.register_buffer('gpu_base_scales_base', torch.tensor(default_gpu_base_scales))

        # Layer Normalization for feature stabilization (解决特征值尺度差异问题)
        # 在输入GNN前对完整特征（基础特征+embedding）进行LayerNorm，进一步稳定不同尺度的特征
        # 注意：gpu_feature_dim是完整维度（8维基础 + 256维embedding = 264维，与预训练脚本的hidden_size=256保持一致）
        use_layer_norm = getattr(configs, 'use_feature_layer_norm', True)
        layer_norm_eps = getattr(configs, 'feature_layer_norm_eps', 1e-5)
        if use_layer_norm:
            # 对完整特征维度进行LayerNorm（包括基础特征和embedding）
            self.base_feature_layer_norm = nn.LayerNorm(gpu_feature_dim, eps=layer_norm_eps)
        else:
            self.base_feature_layer_norm = None

        # gpu encoder
        
        # GPU_Encoder can handle gpu_feature_dim with or without node_type marker
        # If update_nodes includes node_type marker (265 dim), GPU_Encoder will automatically detect and use it
        # gpu_feature_dim here is full dimension (264 = 8 base + 256 embedding), forward() can handle 265-dim input with node_type marker
        self.gp_encoder = GPU_Encoder( gpu_feature_dim = gpu_feature_dim, hidden_dim = hidden_dim,
                                       output_dim = gpu_output_dim, num_layers = num_layers,
                                         num_mlp_layers = num_encoder_layers,k = k)
        
        # Expert confidence processor: processes expert selection confidence
        # This allows GPU selection to consider how confident we are about expert selection
        self.expert_confidence_processor = nn.Sequential(
            nn.Linear(expert_confidence_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)
        )
        
        # Enhanced GPU decoder: combines GPU embeddings with expert confidence
        # Input: gpu_output_dim (from encoder) + expert_confidence_embedding
        enhanced_decoder_input_dim = gpu_output_dim + hidden_dim // 2
        self.gp_decoder = GPU_Decoder(input_dim=enhanced_decoder_input_dim,hidden_dim=hidden_dim,
                                    output_dim=1,num_layers = num_decoder_layers)
        
        
    def forward(self, gp_nodes,  gp_links, old_policy, expert_confidence=None):
        # Use the device of the input tensor instead of configs.device to avoid device mismatch
        # 优化后：GPU基础特征8维 + embedding 256维 = 264维（与预训练脚本的hidden_size=256保持一致）
        # 基础特征[0-7]: 计算比率, 通信比率, 副本数, 队列长度, 缓存命中率, 负载变化率, 预留1, 预留2
        # Embedding[8:264]: 256维expert embedding（通过LSTM学习，与预训练脚本保持一致）
        # 使用缓存的gpu_base_scales（在__init__中已注册为buffer）
        gpu_base_scales = self.gpu_base_scales_base.to(device=gp_nodes.device, dtype=gp_nodes.dtype)
        num_cols = gp_nodes.shape[-1]
        
        # Embedding维度（8维之后）使用较小的scale（通常embedding已经经过RNN归一化）
        # Embedding通常已经在[-1, 1]或[0, 1]范围，使用scale=1.0保持原值
        embedding_scale = getattr(configs, 'gpu_embedding_scale', 1.0)
        
        if num_cols > gpu_base_scales.shape[0]:
            # 有embedding维度，拼接embedding scales
            embedding_scales = torch.full(
                (num_cols - gpu_base_scales.shape[0],), 
                embedding_scale, 
                device=gp_nodes.device, 
                dtype=gp_nodes.dtype
            )
            scales = torch.cat([gpu_base_scales, embedding_scales])
        else:
            # 只有基础特征，截取前num_cols个
            scales = gpu_base_scales[:num_cols]
        
        # 归一化：除以scales（添加小的epsilon防止除零）
        scales_safe = scales + 1e-8
        gp_nodes = gp_nodes / scales_safe
        
        
        # Layer Normalization：进一步稳定特征值尺度差异
        # 在输入GNN前应用LayerNorm，确保所有特征维度在相同的分布范围内
        if self.base_feature_layer_norm is not None:
            batch_size, n_nodes, feature_dim = gp_nodes.shape
            # Check if gp_nodes contains node_type marker (265 dim = 264 features + 1 marker)
            # base_feature_layer_norm expects 264 dim (8 base + 256 embedding), not 265
            expected_feature_dim = self.base_feature_layer_norm.normalized_shape[0]  # Should be 264 (8 + 256)
            has_type_marker = (feature_dim == expected_feature_dim + 1)  # 265 if node_type marker present
            
            if has_type_marker:
                # Separate node_type marker from features
                node_type = gp_nodes[:, :, -1:]  # [batch, n_nodes, 1]
                gp_features = gp_nodes[:, :, :-1]  # [batch, n_nodes, 264] (8 base + 256 embedding)
            else:
                gp_features = gp_nodes  # [batch, n_nodes, 264] (8 base + 256 embedding)
            
            # Reshape for LayerNorm: (batch_size * n_nodes, feature_dim)
            gp_features_flat = gp_features.view(batch_size * n_nodes, expected_feature_dim)
            # Ensure dtype matches LayerNorm parameters (weight and bias)
            # Convert to the same dtype as LayerNorm parameters to avoid type mismatch
            if self.base_feature_layer_norm.weight is not None:
                gp_features_flat = gp_features_flat.to(dtype=self.base_feature_layer_norm.weight.dtype)
            gp_features_normalized = self.base_feature_layer_norm(gp_features_flat)
            # Reshape back: (batch_size, n_nodes, feature_dim)
            gp_features = gp_features_normalized.view(batch_size, n_nodes, expected_feature_dim)
            
            # Concatenate node_type marker back if it was present
            if has_type_marker:
                # Ensure node_type has the same dtype as gp_features
                node_type = node_type.to(dtype=gp_features.dtype)
                gp_nodes = torch.cat([gp_features, node_type], dim=-1)  # [batch, n_nodes, 265] (264 features + 1 node_type marker)
            else:
                gp_nodes = gp_features  # [batch, n_nodes, 264] (8 base + 256 embedding)
        
        # print(gp_nodes[0])
        h_gp_node, h_gp_global = self.gp_encoder(gp_nodes, gp_links)
        
        # CRITICAL FIX: Ensure consistent dimensions regardless of expert_confidence
        # GPU_Decoder expects input_dim = gpu_output_dim + hidden_dim // 2
        # So we always need to concatenate expert_confidence_embedding (even if expert_confidence is None, use zero embedding)
        # This ensures h_gp_node_with_conf and h_gp_global_with_conf always have dimension (gpu_output_dim + hidden_dim // 2)
        # CRITICAL: h_gp_node的shape可能是[batch_size, n_g * 2, ...]（包含潜在状态）
        # 但是n_g应该从configs获取，而不是从h_gp_node.shape[1]获取
        n_nodes = h_gp_node.shape[1]  # 实际节点数（可能是n_g * 2）
        n_g = configs.n_g  # GPU数量（从configs获取）
        batch_size = h_gp_node.shape[0]
        device = h_gp_node.device
        dtype = h_gp_node.dtype
        confidence_dim = self.hidden_dim // 2  # hidden_dim // 2
        
        if expert_confidence is not None:
            # expert_confidence: [batch_size, 1] - confidence score for selected expert
            # 直接detach + clone，避免不必要的numpy转换
            expert_confidence = expert_confidence.detach().clone().requires_grad_(False)
            # Process expert confidence
            expert_conf_embedding = self.expert_confidence_processor(expert_confidence)  # [batch_size, hidden_dim // 2]
        else:
            # Create zero embedding to maintain consistent dimensions
            # This ensures h_gp_node_with_conf and h_gp_global_with_conf always have the expected dimension
            expert_conf_embedding = torch.zeros(batch_size, confidence_dim, device=device, dtype=dtype)
        
        # Expand to match GPU node dimension: [batch_size, n_nodes, hidden_dim // 2]
        expert_conf_embedding_expanded = expert_conf_embedding.unsqueeze(1).repeat(1, n_nodes, 1)  # [batch_size, n_nodes, hidden_dim // 2]
        # Concatenate GPU embeddings with expert confidence (always, to maintain consistent dimensions)
        h_gp_node_with_conf = torch.cat([h_gp_node, expert_conf_embedding_expanded], dim=-1)  # [batch_size, n_nodes, gpu_output_dim + hidden_dim // 2]
        # Add to global embedding: use original embedding (before expansion) to compute global mean
        # expert_conf_embedding is [batch_size, hidden_dim // 2], mean(dim=0) gives [hidden_dim // 2]
        expert_conf_global = expert_conf_embedding.mean(dim=0).unsqueeze(0).repeat(batch_size, 1)  # [batch_size, hidden_dim // 2]
        h_gp_global_with_conf = torch.cat([h_gp_global, expert_conf_global], dim=-1)  # [batch_size, gpu_output_dim + hidden_dim // 2]
        
        # Get probabilities from decoder
        gp_probs = self.gp_decoder(h_gp_node_with_conf, h_gp_global_with_conf, old_policy)
        
        # GPU选择策略：epsilon-greedy
        # - 以epsilon概率进行探索（从Categorical分布采样）
        # - 以(1-epsilon)概率进行利用（选择概率最大的GPU，即argmax）
        # 这种策略平衡了探索和利用，有助于RL训练找到更好的策略
        distribution = torch.distributions.Categorical(gp_probs)
        
        # epsilon-greedy策略：epsilon控制探索率
        if configs.epsilon > 0 and torch.rand(1, device=gp_probs.device).item() <= configs.epsilon:
            # 探索模式：从概率分布中采样（允许选择概率较低的GPU，增加探索）
            gp_index = distribution.sample()
        else:
            # 利用模式：选择概率最大的GPU（greedy策略）
            gp_index = torch.argmax(gp_probs, dim=1)
        
        gp_log_prob = distribution.log_prob(gp_index)
        
        # 创建单GPU mask（兼容性，只针对前n_g个GPU）
        gpu_mask_gpu = torch.zeros(batch_size, n_g, device=gp_probs.device, dtype=torch.float32)
        for i in range(batch_size):
            # 解码：gp_index可能包含action type信息（n_nodes可能是n_g*2）
            decoded_gpu_idx = gp_index[i].item() % n_g
            if decoded_gpu_idx < n_g:
                gpu_mask_gpu[i, decoded_gpu_idx] = 1.0
        return gp_log_prob, gp_index, gp_probs, gpu_mask_gpu

        

class MLPCritic(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim):
        super(MLPCritic, self).__init__()
        layers = []
        for i in range(num_layers):
            if i == 0:
                layers.append(nn.Linear(input_dim, hidden_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.model = nn.Sequential(*layers)
        if INIT: 
            initialize_weights(self)

    def forward(self, x):
    #     x = F.normalize(x, p = 1, dim = 0)
        x = self.model(x)
        return x


class PPO:
    """
    Proximal Policy Optimization (PPO) algorithm implementation
    for expert and GPU selection in MoE training.
    """
    def __init__(self, lr, gamma, k_epochs, eps_clip,
                 n_e, n_g,
                 num_layers,
                 neighbor_pooling_type,
                 input_dim,
                 hidden_dim,
                 num_mlp_layers_feature_extract,
                 num_mlp_layers_actor,
                 hidden_dim_actor,
                 num_mlp_layers_critic,
                 hidden_dim_critic):
        """
        Initialize PPO agent with expert and GPU policies.
        
        Args:
            lr: Learning rate
            gamma: Discount factor
            k_epochs: Number of update epochs
            eps_clip: PPO clipping parameter
            n_e: Number of experts per GPU
            n_g: Number of GPUs
            num_layers: Number of GNN layers
            neighbor_pooling_type: Type of neighbor pooling
            input_dim: Input dimension
            hidden_dim: Hidden dimension
            num_mlp_layers_feature_extract: Number of MLP layers for feature extraction
            num_mlp_layers_actor: Number of MLP layers for actor
            hidden_dim_actor: Hidden dimension for actor
            num_mlp_layers_critic: Number of MLP layers for critic
            hidden_dim_critic: Hidden dimension for critic
        """
        self.lr = lr
        self.gamma = gamma
        self.k_epochs = k_epochs
        self.eps_clip = eps_clip
        
        # Expert policy (actor)
        self.expert_policy = EXPERT_ACTOR(
            expert_feature_dim=configs.expert_feature_dim,
            rnn_hidden_dim=configs.rnn_hidden_dim,
            hidden_dim=hidden_dim_actor,
            num_layers=num_mlp_layers_actor,
            old_policy=False
        )
        
        # GPU policy (actor)
        # Fix: gpu_feature_dim should include embedding dimension
        # gpu_nodes shape is (batch_size, n_g, gpu_feature_dim + rnn_hidden_dim)
        # where gpu_feature_dim=8 (base features) and rnn_hidden_dim=256 (LSTM embedding，与预训练脚本的hidden_size=256和num_layers=4保持一致)
        actual_gpu_feature_dim = configs.gpu_feature_dim + configs.rnn_hidden_dim  # 8 + 256 = 264
        self.gpu_policy = GPU_ACTOR(
            gpu_feature_dim=actual_gpu_feature_dim,
            hidden_dim=hidden_dim,
            gpu_output_dim=configs.gpu_output_dim,
            num_layers=num_layers,
            num_encoder_layers=num_mlp_layers_feature_extract,
            num_decoder_layers=num_mlp_layers_actor,
            old_policy=False,
            k=n_g  # k should be number of GPUs
        )
        
        # Old policies for PPO (used to compute importance sampling ratio)
        self.old_expert_policy = EXPERT_ACTOR(
            expert_feature_dim=configs.expert_feature_dim,
            rnn_hidden_dim=configs.rnn_hidden_dim,
            hidden_dim=hidden_dim_actor,
            num_layers=num_mlp_layers_actor,
            old_policy=True
        )
        
        self.old_gpu_policy = GPU_ACTOR(
            gpu_feature_dim=actual_gpu_feature_dim,
            hidden_dim=hidden_dim,
            gpu_output_dim=configs.gpu_output_dim,
            num_layers=num_layers,
            num_encoder_layers=num_mlp_layers_feature_extract,
            num_decoder_layers=num_mlp_layers_actor,
            old_policy=True,
            k=n_g
        )
        
        # Critic networks (value functions)
        # Expert critic: takes expert features and outputs value
        # Note: expert_nodes may have variable dimensions (8 or 12), so we need to handle this dynamically
        # We'll use the actual dimension from the first forward pass, or use configs.expert_feature_dim as default
        # For now, use configs.expert_feature_dim, but the forward method should handle dimension mismatches
        self.expert_critic = MLPCritic(
            num_layers=num_mlp_layers_critic,
            input_dim=configs.expert_feature_dim,  # Default: 8 or 12 depending on config
            hidden_dim=hidden_dim_critic,
            output_dim=1
        )
        
        # GPU critic: takes GPU features and outputs value
        # Note: GPU critic uses base feature dim (without embedding) for consistency
        # gpu_nodes has shape [batch, n_g, 8 + embedding_dim], but we only use base features [:, :, :8]
        self.gpu_critic = MLPCritic(
            num_layers=num_mlp_layers_critic,
            input_dim=configs.gpu_feature_dim,  # Should be 8 (base features)
            hidden_dim=hidden_dim_critic,
            output_dim=1
        )
        
        # Optimizers
        self.expert_optimizer = torch.optim.Adam(
            list(self.expert_policy.parameters()) + list(self.expert_critic.parameters()),
            lr=lr
        )
        
        # OPTIMIZED: Use lower learning rate for GPU policy to improve stability
        # GPU policy has higher variance, so lower LR helps stabilize training
        self.gpu_optimizer = torch.optim.Adam(
            list(self.gpu_policy.parameters()) + list(self.gpu_critic.parameters()),
            lr=lr * 0.8  # 20% lower learning rate for GPU policy
        )
        
        # Learning rate schedulers
        from torch.optim.lr_scheduler import StepLR
        self.expert_scheduler = StepLR(
            self.expert_optimizer, 
            step_size=configs.decay_step_size, 
            gamma=configs.decay_ratio
        )
        self.gpu_scheduler = StepLR(
            self.gpu_optimizer, 
            step_size=configs.decay_step_size, 
            gamma=configs.decay_ratio
        )
        
        # Gradient clipping
        # STABILITY FIX: Use stricter clipping norms to prevent gradient explosion
        # Critic gradients are more prone to explosion, so use stricter clipping
        self.max_grad_norm_policy = 0.3  # STABILITY FIX: 降低policy梯度裁剪阈值（从0.5到0.3），防止梯度爆炸
        self.max_grad_norm_critic = 0.05  # STABILITY FIX: 进一步降低critic梯度裁剪阈值（从0.1到0.05），防止critic loss波动
        
        # GAE parameters
        self.gae_lambda = 0.95  # GAE lambda parameter
        
        # Running statistics for advantage monitoring (optional, for logging/debugging only)
        self.advantage_mean = 0.0
        self.advantage_std = 1.0
        self.advantage_count = 0
        
        # EMA for advantage normalization (stable normalization across batches)
        self.expert_advantage_ema_mean = 0.0
        self.expert_advantage_ema_std = 1.0
        self.gpu_advantage_ema_mean = 0.0
        self.gpu_advantage_ema_std = 1.0
        self.advantage_ema_alpha = 0.95  # EMA decay factor (0.95 = 95% old, 5% new)
        
        # Monitoring metrics storage (for comprehensive training diagnostics)
        self.update_metrics = {
            'advantage_mean': [],
            'advantage_std': [],
            'expert_ratio_mean': [],
            'expert_ratio_std': [],
            'gpu_ratio_mean': [],
            'gpu_ratio_std': [],
            'value_pred_mean': [],
            'value_pred_std': [],
            'returns_mean': [],
            'returns_std': [],
            'expert_critic_loss': [],
            'gpu_critic_loss': [],
            'expert_policy_grad_norm': [],
            'expert_critic_grad_norm': [],
            'gpu_policy_grad_norm': [],
            'gpu_critic_grad_norm': []
        }
        
        # Copy initial weights to old policies
        self.old_expert_policy.load_state_dict(self.expert_policy.state_dict())
        self.old_gpu_policy.load_state_dict(self.gpu_policy.state_dict())
    
    def update(self, memories, epoch):
        """Update policies using PPO algorithm with collected memories."""
        # Enable anomaly detection to get detailed error information
        # This will provide detailed stack traces showing exactly where inplace operations occur
        torch.autograd.set_detect_anomaly(True)
        import traceback
        import sys
        try:
            from .agent_utils import update_gpu_nodes, update_gpu_links
        except ImportError:
            # 直接导入模块文件，避免触发 __init__.py
            current_dir = os.path.dirname(os.path.abspath(__file__))
            import importlib.util
            # 确保 Params 模块已加载
            if 'fmoe.Params' not in sys.modules:
                spec_params = importlib.util.spec_from_file_location("fmoe.Params", os.path.join(current_dir, "Params.py"))
                Params_module = importlib.util.module_from_spec(spec_params)
                sys.modules['fmoe.Params'] = Params_module
                if 'fmoe' not in sys.modules:
                    sys.modules['fmoe'] = type(sys)('fmoe')
                sys.modules['fmoe'].Params = Params_module
                spec_params.loader.exec_module(Params_module)
            # 加载 agent_utils
            spec = importlib.util.spec_from_file_location("fmoe.agent_utils", os.path.join(current_dir, "agent_utils.py"))
            agent_utils = importlib.util.module_from_spec(spec)
            agent_utils.__package__ = 'fmoe'
            agent_utils.__name__ = 'fmoe.agent_utils'
            agent_utils.Params = sys.modules['fmoe.Params']
            sys.modules['fmoe.agent_utils'] = agent_utils
            spec.loader.exec_module(agent_utils)
            update_gpu_nodes = agent_utils.update_gpu_nodes
            update_gpu_links = agent_utils.update_gpu_links
        from copy import deepcopy
        from torch.distributions.categorical import Categorical
        
        device = torch.device(configs.device)
        # CRITICAL: Ensure we're using the correct device in update function
        if device.type == "cuda":
            torch.cuda.set_device(device.index)
        
        self.expert_policy.train()
        self.gpu_policy.train()
        self.expert_critic.train()
        self.gpu_critic.train()
        
        vloss_coef = configs.vloss_coef
        ploss_coef = configs.ploss_coef
        entloss_coef = configs.entloss_coef
        
        # Get dimensions from memory structure
        # memories.env_rewards[0] should be [data_batch_size, seq_len]
        if isinstance(memories.env_rewards[0], torch.Tensor):
            b_size = memories.env_rewards[0].shape[0]
            seq_len = memories.env_rewards[0].shape[1]
        else:
            b_size = len(memories.env_rewards[0])
            # For tensor, use shape; for list/array, use len
            first_item = memories.env_rewards[0][0]
            if isinstance(first_item, torch.Tensor):
                seq_len = first_item.shape[0] if first_item.dim() > 0 else 1
            else:
                seq_len = len(first_item)
        
        # CRITICAL FIX: Move GAE computation INSIDE k_epochs loop to avoid version conflicts
        # Problem: Values and advantages computed outside the loop are used inside the loop
        # After first backward with retain_graph=True, these tensors' computation graph nodes may be modified
        # Solution: Recompute values and advantages at the start of each k_epochs iteration
        # This ensures we always use the latest network parameters and avoid version conflicts
        
        # Store rewards and dones for all batches (these don't change across k_epochs)
        rewards_all = []
        dones_all = []
        expert_nodes_all = []  # Store expert node features for all batches
        gpu_nodes_all = []  # Store gpu node features for all batches
        
        for i in range(b_size):
            # Extract rewards and dones from memory
            # memories.env_rewards[0] should be [data_batch_size, seq_len]
            # After permute(1, 0): [seq_len, data_batch_size] -> [data_batch_size, seq_len]
            if isinstance(memories.env_rewards[0], torch.Tensor):
                # Direct indexing from tensor: [data_batch_size, seq_len][i] -> [seq_len]
                rewards_raw = memories.env_rewards[0][i]
                rewards = rewards_raw.clone().detach().float().to(device)
            else:
                # List of arrays/tensors
                rewards_data = memories.env_rewards[0][i]
                if isinstance(rewards_data, torch.Tensor):
                    rewards = rewards_data.clone().detach().float().to(device)
                else:
                    rewards = torch.tensor(rewards_data, dtype=torch.float).to(device)
            
            if isinstance(memories.env_done[0], torch.Tensor):
                # Direct indexing from tensor: [data_batch_size, seq_len][i] -> [seq_len]
                dones_raw = memories.env_done[0][i]
                dones = dones_raw.clone().detach().float().to(device)
            else:
                # List of arrays/tensors
                dones_data = memories.env_done[0][i]
                if isinstance(dones_data, torch.Tensor):
                    dones = dones_data.clone().detach().float().to(device)
                else:
                    dones = torch.tensor(dones_data, dtype=torch.float).to(device)
            
            # Ensure rewards and dones are 1D tensors with correct shape
            # Handle different possible shapes
            if rewards.dim() == 0:
                # Scalar case - shouldn't happen but handle it
                raise ValueError(f"rewards is scalar, expected 1D tensor of length {seq_len}. "
                               f"memories.env_rewards[0] shape: {memories.env_rewards[0].shape if isinstance(memories.env_rewards[0], torch.Tensor) else 'list'}, "
                               f"i={i}, b_size={b_size}, seq_len={seq_len}")
            elif rewards.dim() == 1:
                # Already 1D, check if length matches
                if rewards.shape[0] != seq_len:
                    # If shape is [1] but seq_len is larger, there might be a dimension swap issue
                    if rewards.shape[0] == 1 and seq_len > 1:
                        # This might happen if the tensor structure is wrong
                        # Try different access patterns based on actual tensor shape
                        if isinstance(memories.env_rewards[0], torch.Tensor):
                            tensor_shape = memories.env_rewards[0].shape
                            # Check actual tensor shape and use appropriate indexing
                            if tensor_shape[0] == seq_len and tensor_shape[1] == b_size:
                                # Shape is [seq_len, b_size], need to access column i
                                rewards = memories.env_rewards[0][:, i].clone().detach().float().to(device)
                            elif tensor_shape[0] == b_size and tensor_shape[1] == seq_len:
                                # Shape is [b_size, seq_len], need to access row i
                                rewards = memories.env_rewards[0][i, :].clone().detach().float().to(device)
                            else:
                                # Unexpected shape, try transposing
                                rewards = memories.env_rewards[0].T[i].clone().detach().float().to(device)
                            
                            # Final check
                            if rewards.shape[0] != seq_len:
                                raise ValueError(f"rewards shape mismatch after correction: expected {seq_len}, got {rewards.shape}. "
                                               f"memories.env_rewards[0] shape: {memories.env_rewards[0].shape}, "
                                               f"i={i}, b_size={b_size}, seq_len={seq_len}")
                    else:
                        raise ValueError(f"rewards shape mismatch: expected {seq_len}, got {rewards.shape}. "
                                       f"memories.env_rewards[0] shape: {memories.env_rewards[0].shape if isinstance(memories.env_rewards[0], torch.Tensor) else 'list'}, "
                                       f"i={i}, b_size={b_size}, seq_len={seq_len}")
            else:
                # Multi-dimensional, squeeze and check
                rewards = rewards.squeeze()
                if rewards.dim() == 0:
                    rewards = rewards.unsqueeze(0)
                if rewards.shape[0] != seq_len:
                    raise ValueError(f"rewards shape mismatch after squeeze: expected {seq_len}, got {rewards.shape}. "
                                   f"memories.env_rewards[0] shape: {memories.env_rewards[0].shape if isinstance(memories.env_rewards[0], torch.Tensor) else 'list'}, "
                                   f"i={i}, b_size={b_size}, seq_len={seq_len}")
            
            # Same for dones
            if dones.dim() == 0:
                raise ValueError(f"dones is scalar, expected 1D tensor of length {seq_len}")
            elif dones.dim() == 1:
                if dones.shape[0] != seq_len:
                    if dones.shape[0] == 1 and seq_len > 1:
                        # Try different access patterns based on actual tensor shape
                        if isinstance(memories.env_done[0], torch.Tensor):
                            tensor_shape = memories.env_done[0].shape
                            # Check actual tensor shape and use appropriate indexing
                            if tensor_shape[0] == seq_len and tensor_shape[1] == b_size:
                                # Shape is [seq_len, b_size], need to access column i
                                dones = memories.env_done[0][:, i].clone().detach().float().to(device)
                            elif tensor_shape[0] == b_size and tensor_shape[1] == seq_len:
                                # Shape is [b_size, seq_len], need to access row i
                                dones = memories.env_done[0][i, :].clone().detach().float().to(device)
                            else:
                                # Unexpected shape, try transposing
                                dones = memories.env_done[0].T[i].clone().detach().float().to(device)
                            
                            # Final check
                            if dones.shape[0] != seq_len:
                                raise ValueError(f"dones shape mismatch after correction: expected {seq_len}, got {dones.shape}. "
                                               f"memories.env_done[0] shape: {memories.env_done[0].shape}, "
                                               f"i={i}, b_size={b_size}, seq_len={seq_len}")
                    else:
                        raise ValueError(f"dones shape mismatch: expected {seq_len}, got {dones.shape}")
            else:
                dones = dones.squeeze()
                if dones.dim() == 0:
                    dones = dones.unsqueeze(0)
                if dones.shape[0] != seq_len:
                    raise ValueError(f"dones shape mismatch after squeeze: expected {seq_len}, got {dones.shape}")
            
            # Compute current Critic predictions (using updated network)
            # Get expert and GPU features from memory
            # memories.expert_node_fea is a list of length seq_len, each element is [actual_data_batch_size, n_e, expert_feature_dim]
            # For batch i, we need to extract the i-th element from each timestep and stack them
            # So we need: [expert_node_fea[t][i] for t in range(seq_len)] -> stack -> [seq_len, n_e, expert_feature_dim]
            
            # memories.expert_node_fea is a list of length seq_len
            # Each element is [actual_data_batch_size, n_e, expert_feature_dim]
            # We need to extract the i-th batch element from each timestep
            expert_node_fea_list = memories.expert_node_fea  # List of length seq_len
            
            # Extract the i-th batch element from each timestep
            expert_nodes_per_timestep = []
            for t in range(seq_len):
                if t < len(expert_node_fea_list):
                    timestep_data = expert_node_fea_list[t]  # [actual_data_batch_size, n_e, expert_feature_dim]
                    if isinstance(timestep_data, np.ndarray):
                        if i < timestep_data.shape[0]:
                            expert_nodes_per_timestep.append(timestep_data[i])  # [n_e, expert_feature_dim]
                        else:
                            # If batch index out of range, use the first element
                            expert_nodes_per_timestep.append(timestep_data[0])
                    else:
                        expert_nodes_per_timestep.append(timestep_data[i] if hasattr(timestep_data, '__getitem__') else timestep_data)
            
            # Stack all timesteps
            # CRITICAL: Ensure expert_nodes_t is completely independent and contiguous
            # torch.stack may create views, so we clone and make contiguous to ensure independence
            if len(expert_nodes_per_timestep) > 0:
                # CRITICAL: Ensure device is set before creating tensors
                if device.type == "cuda":
                    torch.cuda.set_device(device.index)
                expert_nodes_t = torch.stack([torch.from_numpy(np.array(x)) for x in expert_nodes_per_timestep], dim=0).to(device=device, dtype=torch.float32)  # [seq_len, n_e, expert_feature_dim]
                # CRITICAL: Clone and make contiguous to break any view relationships
                expert_nodes_t = expert_nodes_t.clone().contiguous()
            else:
                raise ValueError(f"No expert node features found for batch {i}")
            
            # Same for GPU features
            gpu_node_fea_list = memories.gpu_node_fea  # List of length seq_len
            
            # Extract the i-th batch element from each timestep
            gpu_nodes_per_timestep = []
            for t in range(seq_len):
                if t < len(gpu_node_fea_list):
                    timestep_data = gpu_node_fea_list[t]  # [actual_data_batch_size, n_g, ...]
                    if isinstance(timestep_data, np.ndarray):
                        if i < timestep_data.shape[0]:
                            gpu_nodes_per_timestep.append(timestep_data[i])  # [n_g, ...]
                        else:
                            # If batch index out of range, use the first element
                            gpu_nodes_per_timestep.append(timestep_data[0])
                    else:
                        gpu_nodes_per_timestep.append(timestep_data[i] if hasattr(timestep_data, '__getitem__') else timestep_data)
            
            # Stack all timesteps
            # CRITICAL: Ensure gpu_nodes_t is completely independent and contiguous
            # torch.stack may create views, so we clone and make contiguous to ensure independence
            if len(gpu_nodes_per_timestep) > 0:
                # CRITICAL: Ensure device is set before creating tensors
                if device.type == "cuda":
                    torch.cuda.set_device(device.index)
                gpu_nodes_t = torch.stack([torch.from_numpy(np.array(x)) for x in gpu_nodes_per_timestep], dim=0).to(device=device, dtype=torch.float32)  # [seq_len, n_g, ...]
                # CRITICAL: Clone and make contiguous to break any view relationships
                gpu_nodes_t = gpu_nodes_t.clone().contiguous()
            else:
                raise ValueError(f"No GPU node features found for batch {i}")
            
            # Expert value: use mean pooling over experts
            # CRITICAL: mean(dim=1) may create view, so we clone to ensure new tensor
            # CRITICAL FIX: Use contiguous() before mean() to ensure no view issues
            expert_nodes_t_contiguous = expert_nodes_t.contiguous()
            expert_features = expert_nodes_t_contiguous.mean(dim=1).clone().contiguous()  # [seq_len, expert_feature_dim]
            # Handle dimension mismatch if expert_feature_dim doesn't match
            if expert_features.shape[1] != configs.expert_feature_dim:
                # Pad or truncate to match critic input dimension
                # CRITICAL: Use clone() after slicing to break view relationship
                if expert_features.shape[1] > configs.expert_feature_dim:
                    expert_features = expert_features[:, :configs.expert_feature_dim].clone().contiguous()
                else:
                    padding = torch.zeros(expert_features.shape[0], 
                                        configs.expert_feature_dim - expert_features.shape[1],
                                        device=expert_features.device)
                    expert_features = torch.cat([expert_features, padding], dim=1).clone().contiguous()
            
            # CRITICAL FIX: Ensure expert_features is completely independent before passing to critic
            # This prevents any view operations from causing inplace modification errors
            expert_features = expert_features.clone().contiguous().requires_grad_(True)
            
            # CRITICAL FIX: Completely break view operations while maintaining computation graph
            # view(-1), reshape(-1), and flatten() can all create views
            # The ONLY safe way: clone() first to create new tensor, then reshape on the cloned tensor
            # IMPORTANT: Immediately delete raw outputs to prevent any reference to original [seq_len, 1] tensors
            expert_val_pred_raw = self.expert_critic(expert_features)  # [seq_len, 1]
            # CRITICAL: Clone FIRST to create completely new tensor, then use contiguous().view() to ensure no view
            # reshape(-1) can still create a view in some cases, so we use contiguous().view(-1) for maximum safety
            expert_val_pred_cloned = expert_val_pred_raw.clone().contiguous()  # [seq_len, 1] - completely new tensor, contiguous
            expert_val_pred = expert_val_pred_cloned.view(-1).clone()  # [seq_len] - view then clone to ensure independence
            del expert_val_pred_raw, expert_val_pred_cloned  # CRITICAL: Delete immediately
            
            # GPU value: use mean pooling over GPUs, only base features
            # CRITICAL: mean(dim=1) may create view, so we clone the result
            # CRITICAL FIX: Use contiguous() before slicing and mean() to ensure no view issues
            gpu_nodes_t_contiguous = gpu_nodes_t.contiguous()
            gpu_features_base = gpu_nodes_t_contiguous[:, :, :configs.gpu_feature_dim].mean(dim=1).clone().contiguous()  # [seq_len, gpu_feature_dim]
            
            # CRITICAL FIX: Ensure gpu_features_base is completely independent before passing to critic
            # This prevents any view operations from causing inplace modification errors
            gpu_features_base = gpu_features_base.clone().contiguous().requires_grad_(True)
            
            gpu_val_pred_raw = self.gpu_critic(gpu_features_base)  # [seq_len, 1]
            # CRITICAL: Clone FIRST to create completely new tensor, then use contiguous().view() to ensure no view
            # reshape(-1) can still create a view in some cases, so we use contiguous().view(-1) for maximum safety
            gpu_val_pred_cloned = gpu_val_pred_raw.clone().contiguous()  # [seq_len, 1] - completely new tensor, contiguous
            gpu_val_pred = gpu_val_pred_cloned.view(-1).clone()  # [seq_len] - view then clone to ensure independence
            del gpu_val_pred_raw, gpu_val_pred_cloned  # CRITICAL: Delete immediately
            
            # CRITICAL FIX: Store only input data (rewards, dones, node features) outside k_epochs loop
            # Values and advantages will be recomputed inside k_epochs loop using current network parameters
            # This avoids version conflicts caused by using pre-computed values across multiple backward passes
            
            # Store rewards and dones (these don't change across k_epochs iterations)
            rewards_all.append(rewards.clone().detach())  # [seq_len]
            dones_all.append(dones.clone().detach())  # [seq_len]
            
            # Store node features (these don't change across k_epochs iterations)
            expert_nodes_all.append(expert_nodes_t.clone().detach())  # [seq_len, n_e, expert_feature_dim]
            gpu_nodes_all.append(gpu_nodes_t.clone().detach())  # [seq_len, n_g, gpu_feature_dim+embedding_dim]
            
            # Delete intermediate values to free memory
            del expert_val_pred, gpu_val_pred, expert_features, gpu_features_base
            # Clear GPU cache periodically to prevent OOM
            if device.type == "cuda" and i % max(1, b_size // 4) == 0:
                torch.cuda.empty_cache()
        # CRITICAL FIX: Values and advantages will be recomputed inside k_epochs loop
        # This ensures we always use the latest network parameters and avoid version conflicts
        # No need to compute them here - they will be computed at the start of each k_epochs iteration
        
        # Clear GPU cache before k_epochs loop to free memory
        if device.type == "cuda":
            torch.cuda.empty_cache()
        
        for _ in range(configs.k_epochs):
            # Learning rate logging removed (can be added back if needed with rank 0 check)
            # CRITICAL FIX: Recompute values and advantages at the start of each k_epochs iteration
            # This ensures we always use the latest network parameters and avoid version conflicts
            # Values depend on current critic network, so they must be recomputed after network updates
            expert_values_pred_all = []
            gpu_values_pred_all = []
            expert_advantages_all = []
            gpu_advantages_all = []
            expert_returns_all = []
            gpu_returns_all = []
            
            for i in range(b_size):
                # Get stored rewards and dones (these don't change across k_epochs)
                rewards = rewards_all[i].clone()  # [seq_len]
                dones = dones_all[i].clone()  # [seq_len]
                expert_nodes_t = expert_nodes_all[i].clone().to(device).requires_grad_(True)  # [seq_len, n_e, expert_feature_dim]
                gpu_nodes_t = gpu_nodes_all[i].clone().to(device).requires_grad_(True)  # [seq_len, n_g, gpu_feature_dim+embedding_dim]
                seq_len = rewards.shape[0]
                
                # Recompute value predictions using CURRENT critic networks
                # Expert value: use mean pooling over experts
                expert_nodes_t_contiguous = expert_nodes_t.contiguous()
                expert_features = expert_nodes_t_contiguous.mean(dim=1).clone().contiguous()  # [seq_len, expert_feature_dim]
                
                # Handle dimension mismatch
                if expert_features.shape[1] != configs.expert_feature_dim:
                    if expert_features.shape[1] > configs.expert_feature_dim:
                        expert_features = expert_features[:, :configs.expert_feature_dim].clone().contiguous()
                    else:
                        padding = torch.zeros(expert_features.shape[0], 
                                            configs.expert_feature_dim - expert_features.shape[1],
                                            device=expert_features.device)
                        expert_features = torch.cat([expert_features, padding], dim=1).clone().contiguous()
                
                expert_features = expert_features.clone().contiguous().requires_grad_(True)
                
                # Get value predictions from current critic
                expert_val_pred_raw = self.expert_critic(expert_features)  # [seq_len, 1]
                expert_val_pred_cloned = expert_val_pred_raw.clone().contiguous()
                expert_val_pred = expert_val_pred_cloned.view(-1).clone()  # [seq_len]
                del expert_val_pred_raw, expert_val_pred_cloned
                
                # GPU value: use mean pooling over GPUs, only base features
                gpu_nodes_t_contiguous = gpu_nodes_t.contiguous()
                gpu_features_base = gpu_nodes_t_contiguous[:, :, :configs.gpu_feature_dim].mean(dim=1).clone().contiguous()  # [seq_len, gpu_feature_dim]
                gpu_features_base = gpu_features_base.clone().contiguous().requires_grad_(True)
                
                gpu_val_pred_raw = self.gpu_critic(gpu_features_base)  # [seq_len, 1]
                gpu_val_pred_cloned = gpu_val_pred_raw.clone().contiguous()
                gpu_val_pred = gpu_val_pred_cloned.view(-1).clone()  # [seq_len]
                del gpu_val_pred_raw, gpu_val_pred_cloned
                
                # Store value predictions for loss computation
                expert_values_pred_all.append(expert_val_pred.clone().contiguous())
                gpu_values_pred_all.append(gpu_val_pred.clone().contiguous())
                
                # Compute GAE advantages using current value predictions
                if expert_val_pred.shape[0] > 1:
                    expert_next_values = torch.cat([
                        expert_val_pred[1:].clone(),
                        torch.zeros(1, device=expert_val_pred.device, dtype=expert_val_pred.dtype)
                    ])
                else:
                    expert_next_values = torch.zeros_like(expert_val_pred)
                expert_next_values = expert_next_values * (1 - dones)
                
                if gpu_val_pred.shape[0] > 1:
                    gpu_next_values = torch.cat([
                        gpu_val_pred[1:].clone(),
                        torch.zeros(1, device=gpu_val_pred.device, dtype=gpu_val_pred.dtype)
                    ])
                else:
                    gpu_next_values = torch.zeros_like(gpu_val_pred)
                gpu_next_values = gpu_next_values * (1 - dones)
                
                # Compute GAE advantages separately for expert and gpu
                expert_advantages = []
                gpu_advantages = []
                expert_returns = []
                gpu_returns = []
                expert_gae = 0
                gpu_gae = 0
                
                for t in reversed(range(seq_len)):
                    if dones[t]:
                        expert_gae = 0
                        gpu_gae = 0
                        expert_next_value = 0
                        gpu_next_value = 0
                    else:
                        expert_next_value = expert_next_values[t]
                        gpu_next_value = gpu_next_values[t]
                    
                    # Expert GAE
                    expert_val_t = expert_val_pred[t]
                    expert_delta = rewards[t] + self.gamma * expert_next_value - expert_val_t
                    expert_gae = expert_delta + self.gamma * self.gae_lambda * expert_gae
                    expert_advantages.insert(0, expert_gae)
                    expert_returns.insert(0, expert_gae + expert_val_t)
                    
                    # GPU GAE
                    gpu_val_t = gpu_val_pred[t]
                    gpu_delta = rewards[t] + self.gamma * gpu_next_value - gpu_val_t
                    gpu_gae = gpu_delta + self.gamma * self.gae_lambda * gpu_gae
                    gpu_advantages.insert(0, gpu_gae)
                    gpu_returns.insert(0, gpu_gae + gpu_val_t)
                
                # Stack advantages and returns
                expert_advantages = torch.stack(expert_advantages)  # [seq_len]
                gpu_advantages = torch.stack(gpu_advantages)  # [seq_len]
                expert_returns = torch.stack(expert_returns)  # [seq_len]
                gpu_returns = torch.stack(gpu_returns)  # [seq_len]
                
                # Store for loss computation
                expert_advantages_all.append(expert_advantages.clone())
                gpu_advantages_all.append(gpu_advantages.clone())
                expert_returns_all.append(expert_returns.clone())
                gpu_returns_all.append(gpu_returns.clone())
            
            # Stack all batches
            expert_values_pred_all = torch.stack(expert_values_pred_all, 0)  # [b_size, seq_len]
            gpu_values_pred_all = torch.stack(gpu_values_pred_all, 0)  # [b_size, seq_len]
            expert_advantages_all = torch.stack(expert_advantages_all, 0)  # [b_size, seq_len]
            gpu_advantages_all = torch.stack(gpu_advantages_all, 0)  # [b_size, seq_len]
            expert_returns_all = torch.stack(expert_returns_all, 0)  # [b_size, seq_len]
            gpu_returns_all = torch.stack(gpu_returns_all, 0)  # [b_size, seq_len]
            
            # OPTIMIZED: Use EMA-based normalization for more stable advantage scaling
            # Instead of batch-only normalization, use EMA to smooth across batches
            expert_batch_mean = expert_advantages_all.mean().item()
            expert_batch_std = expert_advantages_all.std().item() + 1e-8
            
            # Update EMA statistics
            if self.advantage_count == 0:
                # First batch: initialize EMA with batch statistics
                self.expert_advantage_ema_mean = expert_batch_mean
                self.expert_advantage_ema_std = expert_batch_std
            else:
                # Update EMA: alpha controls how much to trust new batch vs old estimate
                alpha = self.advantage_ema_alpha
                self.expert_advantage_ema_mean = alpha * self.expert_advantage_ema_mean + (1 - alpha) * expert_batch_mean
                self.expert_advantage_ema_std = alpha * self.expert_advantage_ema_std + (1 - alpha) * expert_batch_std
            
            # Normalize using EMA statistics (more stable across batches)
            expert_advantages_all = ((expert_advantages_all - self.expert_advantage_ema_mean) / (self.expert_advantage_ema_std + 1e-8)).clone()
            
            # Same for GPU advantages
            gpu_batch_mean = gpu_advantages_all.mean().item()
            gpu_batch_std = gpu_advantages_all.std().item() + 1e-8
            
            if self.advantage_count == 0:
                self.gpu_advantage_ema_mean = gpu_batch_mean
                self.gpu_advantage_ema_std = gpu_batch_std
            else:
                alpha = self.advantage_ema_alpha
                self.gpu_advantage_ema_mean = alpha * self.gpu_advantage_ema_mean + (1 - alpha) * gpu_batch_mean
                self.gpu_advantage_ema_std = alpha * self.gpu_advantage_ema_std + (1 - alpha) * gpu_batch_std
            
            gpu_advantages_all = ((gpu_advantages_all - self.gpu_advantage_ema_mean) / (self.gpu_advantage_ema_std + 1e-8)).clone()
            
            # Update counter
            self.advantage_count += 1
            
            # Now proceed with policy loss computation using recomputed values and advantages
            expert_log_prob = []
            gpu_log_prob = []
            val = []
            
            expert_entropy = []
            gpu_entropy = []
            
            # memories.expert_logprobs is a list of length 1 (one batch), each element is a list of length seq_len
            # memories.expert_logprobs[0] is a list of length seq_len, each element is [actual_data_batch_size]
            # We need to extract the i-th batch element from each timestep for all batches
            expert_log_old_prob_list = []  # Will store [b_size] lists, each list has [seq_len] elements
            gpu_log_old_prob_list = []
            
            # Get the old log probs for all batches
            if len(memories.expert_logprobs) > 0:
                expert_log_old_prob_all = memories.expert_logprobs[0]  # List of length seq_len
                gpu_log_old_prob_all = memories.gpu_logprobs[0]  # List of length seq_len
                
                # For each batch i, extract the i-th element from each timestep
                # First, determine b_size from the first timestep
                if len(expert_log_old_prob_all) > 0:
                    first_timestep = expert_log_old_prob_all[0]
                    if isinstance(first_timestep, torch.Tensor):
                        b_size_old = first_timestep.shape[0] if first_timestep.dim() > 0 else 1
                    elif isinstance(first_timestep, np.ndarray):
                        b_size_old = first_timestep.shape[0] if first_timestep.ndim > 0 else 1
                    else:
                        b_size_old = len(first_timestep) if hasattr(first_timestep, '__len__') else 1
                else:
                    b_size_old = b_size  # Use computed b_size
                
                # Extract old log probs for each batch
                for batch_idx in range(b_size_old):
                    expert_old_list = []
                    gpu_old_list = []
                    for t in range(len(expert_log_old_prob_all)):
                        timestep_expert = expert_log_old_prob_all[t]
                        timestep_gpu = gpu_log_old_prob_all[t] if t < len(gpu_log_old_prob_all) else None
                        
                        if isinstance(timestep_expert, torch.Tensor):
                            if timestep_expert.dim() > 0 and batch_idx < timestep_expert.shape[0]:
                                expert_old_list.append(timestep_expert[batch_idx].item() if timestep_expert.dim() == 1 else timestep_expert[batch_idx])
                            else:
                                expert_old_list.append(timestep_expert.item() if timestep_expert.numel() == 1 else timestep_expert[0])
                        elif isinstance(timestep_expert, np.ndarray):
                            if timestep_expert.ndim > 0 and batch_idx < timestep_expert.shape[0]:
                                expert_old_list.append(timestep_expert[batch_idx])
                            else:
                                expert_old_list.append(timestep_expert.item() if timestep_expert.size == 1 else timestep_expert[0])
                        else:
                            expert_old_list.append(timestep_expert[batch_idx] if hasattr(timestep_expert, '__getitem__') and batch_idx < len(timestep_expert) else timestep_expert)
                        
                        if timestep_gpu is not None:
                            if isinstance(timestep_gpu, torch.Tensor):
                                if timestep_gpu.dim() > 0 and batch_idx < timestep_gpu.shape[0]:
                                    gpu_old_list.append(timestep_gpu[batch_idx].item() if timestep_gpu.dim() == 1 else timestep_gpu[batch_idx])
                                else:
                                    gpu_old_list.append(timestep_gpu.item() if timestep_gpu.numel() == 1 else timestep_gpu[0])
                            elif isinstance(timestep_gpu, np.ndarray):
                                if timestep_gpu.ndim > 0 and batch_idx < timestep_gpu.shape[0]:
                                    gpu_old_list.append(timestep_gpu[batch_idx])
                                else:
                                    gpu_old_list.append(timestep_gpu.item() if timestep_gpu.size == 1 else timestep_gpu[0])
                            else:
                                gpu_old_list.append(timestep_gpu[batch_idx] if hasattr(timestep_gpu, '__getitem__') and batch_idx < len(timestep_gpu) else timestep_gpu)
                    
                    expert_log_old_prob_list.append(expert_old_list)
                    gpu_log_old_prob_list.append(gpu_old_list)
            else:
                # Fallback: determine b_size from memories structure
                if len(memories.env_rewards) > 0 and isinstance(memories.env_rewards[0], torch.Tensor):
                    b_size_fallback = memories.env_rewards[0].shape[0]
                elif len(memories.expert_node_fea) > 0:
                    first_expert = memories.expert_node_fea[0]
                    if isinstance(first_expert, np.ndarray):
                        b_size_fallback = first_expert.shape[0] if first_expert.ndim > 0 else 1
                    else:
                        b_size_fallback = len(first_expert) if hasattr(first_expert, '__len__') else 1
                else:
                    b_size_fallback = 1
                expert_log_old_prob_list = [[] for _ in range(b_size_fallback)]
                gpu_log_old_prob_list = [[] for _ in range(b_size_fallback)]
            
            # The loop should iterate over batches, not timesteps
            # memories.expert_node_fea is a list of length seq_len, each element is [actual_data_batch_size, ...]
            # We need to iterate over batches (b_size), and for each batch, extract data from all timesteps
            # But the current structure processes one timestep at a time
            # Let's fix: iterate over batches first, then process all timesteps for each batch
            
            # First, get b_size from memories structure
            if isinstance(memories.env_rewards[0], torch.Tensor):
                b_size_update = memories.env_rewards[0].shape[0]
            else:
                b_size_update = len(memories.env_rewards[0]) if len(memories.env_rewards) > 0 else 1
            
            # CRITICAL: Reset hidden_state for each k_epochs iteration to avoid computation graph issues
            # hidden_state from previous iteration may contain computation graph information
            # By resetting to None, we ensure each iteration starts fresh
            hidden_state = None
            # Process each batch
            for i in range(b_size_update):
                # For batch i, we need to extract the i-th element from each timestep
                # But the current code structure processes timesteps, so we need to adapt
                # Actually, the loop should be over timesteps, but we need to collect data for all batches
                # Let me check the actual structure...
                
                # Actually, looking at the code, it seems like the loop is over timesteps (len(memories.expert_node_fea) = seq_len)
                # But we need to process batches. Let me restructure this properly.
                
                # Get data for batch i from all timesteps
                if i < len(memories.expert_node_fea) and len(memories.expert_node_fea) > 0:
                    # This is wrong - memories.expert_node_fea is indexed by timestep, not batch
                    # We need to restructure the loop
                    pass
                
                # For now, let's keep the original loop structure but fix the indexing
                # The loop iterates over timesteps, but we need to collect data for each batch
                # This is complex - let me use a different approach
                
                # Actually, I think the issue is that we're appending in the wrong loop
                # Let me check what the correct structure should be
                
                # For batch i, extract data from all timesteps
                expert_nodes_list = []
                env_gpu_nodes_list = []
                env_gpu_links_list = []
                replica_map_list = []
                data_s_list = []
                
                for t in range(len(memories.expert_node_fea)):
                    expert_nodes_t = memories.expert_node_fea[t]
                    env_gpu_nodes_t = memories.gpu_node_fea[t]
                    env_gpu_links_t = memories.gpu_link_fea[t]
                    replica_map_t = memories.exp_gpu_history[t]
                    data_s_t = memories.data[t]
                    
                    # Extract batch i from timestep t
                    if isinstance(expert_nodes_t, np.ndarray):
                        if i < expert_nodes_t.shape[0]:
                            expert_nodes_list.append(expert_nodes_t[i])
                            env_gpu_nodes_list.append(env_gpu_nodes_t[i])
                            env_gpu_links_list.append(env_gpu_links_t[i])
                            replica_map_list.append(replica_map_t[i])
                            data_s_list.append(data_s_t[i])
                        else:
                            # Use first element as fallback
                            expert_nodes_list.append(expert_nodes_t[0])
                            env_gpu_nodes_list.append(env_gpu_nodes_t[0])
                            env_gpu_links_list.append(env_gpu_links_t[0])
                            replica_map_list.append(replica_map_t[0])
                            data_s_list.append(data_s_t[0])
                    else:
                        expert_nodes_list.append(expert_nodes_t[i] if hasattr(expert_nodes_t, '__getitem__') and i < len(expert_nodes_t) else expert_nodes_t)
                        env_gpu_nodes_list.append(env_gpu_nodes_t[i] if hasattr(env_gpu_nodes_t, '__getitem__') and i < len(env_gpu_nodes_t) else env_gpu_nodes_t)
                        env_gpu_links_list.append(env_gpu_links_t[i] if hasattr(env_gpu_links_t, '__getitem__') and i < len(env_gpu_links_t) else env_gpu_links_t)
                        replica_map_list.append(replica_map_t[i] if hasattr(replica_map_t, '__getitem__') and i < len(replica_map_t) else replica_map_t)
                        data_s_list.append(data_s_t[i] if hasattr(data_s_t, '__getitem__') and i < len(data_s_t) else data_s_t)
                
                # Stack to get [seq_len, ...] tensors
                expert_nodes = np.stack(expert_nodes_list, axis=0) if len(expert_nodes_list) > 0 else None
                env_gpu_nodes = np.stack(env_gpu_nodes_list, axis=0) if len(env_gpu_nodes_list) > 0 else None
                env_gpu_links = np.stack(env_gpu_links_list, axis=0) if len(env_gpu_links_list) > 0 else None
                replica_map = np.stack(replica_map_list, axis=0) if len(replica_map_list) > 0 else None
                data_s = np.stack(data_s_list, axis=0) if len(data_s_list) > 0 else None
                
                if expert_nodes is None:
                    continue
                # CRITICAL: Ensure device is set before creating tensors
                if device.type == "cuda":
                    torch.cuda.set_device(device.index)
                # Use clone instead of deepcopy for efficiency (tensor is already on correct device)
                # CRITICAL: Use torch.from_numpy to avoid default device issues, then explicitly move to device
                env_expert_nodes = torch.from_numpy(expert_nodes).to(device=device, dtype=torch.float32).requires_grad_(False)
                t_s = time.time()
                # Get GPU load summary for expert selection (from current state)
                # Reconstruct from gpu_nodes stored in memory
                # gpu_nodes shape: [batch_size, n_g, feature_dim + embedding_dim]
                # Use the stacked gpu_nodes from above
                gpu_nodes_from_memory = torch.from_numpy(env_gpu_nodes).to(device=device, dtype=torch.float32)  # [seq_len, n_g, ...]
                # For gpu_load_summary, compute for all timesteps to match ep_nodes batch_size (seq_len)
                # gpu_nodes_from_memory shape: [seq_len, n_g, feature_dim]
                if gpu_nodes_from_memory.shape[2] >= 9:  # Check if queue_length (index 8) exists
                    gpu_load_summary = gpu_nodes_from_memory[:, :, [0, 1, 2, 8]].mean(dim=1)  # [seq_len, 4]
                else:
                    # Fallback: use only first 3 features
                    gpu_load_summary = gpu_nodes_from_memory[:, :, [0, 1, 2]].mean(dim=1)  # [seq_len, 3]
                    # Pad to 4 dimensions if needed
                    if gpu_load_summary.shape[1] < 4:
                        padding = torch.zeros(gpu_load_summary.shape[0], 4 - gpu_load_summary.shape[1], 
                                             device=gpu_load_summary.device)
                        gpu_load_summary = torch.cat([gpu_load_summary, padding], dim=1)
                
                # env_expert_nodes shape: [seq_len, n_e, expert_feature_dim]
                # Process all timesteps at once
                # CRITICAL: Detach hidden_state before passing to policy to avoid computation graph issues
                # hidden_state from previous iteration may contain computation graph information
                # Detaching ensures we don't create shared computation graph nodes across k_epochs iterations
                if hidden_state is not None:
                    # Detach both h and c if hidden_state is a tuple (LSTM)
                    # CRITICAL: Ensure hidden_state is on the correct device
                    if isinstance(hidden_state, tuple):
                        hidden_state = (
                            hidden_state[0].detach().to(device=device),
                            hidden_state[1].detach().to(device=device)
                        )
                    else:
                        hidden_state = hidden_state.detach().to(device=device)
                else:
                    # CRITICAL: If hidden_state is None, it will be created in forward, but ensure device is set
                    if device.type == "cuda":
                        torch.cuda.set_device(device.index)
                
                expert_prob, expert_index, ep_prob, hidden_state, rnn_output = self.expert_policy(
                    ep_nodes=env_expert_nodes,  # [seq_len, n_e, expert_feature_dim]
                    gpu_load_summary=gpu_load_summary,  # [seq_len, 4]
                    hidden_state=hidden_state, 
                    old_policy=False
                )
                
                # CRITICAL: Clone ALL outputs IMMEDIATELY to break any view connections
                # expert_index might be a view from argmax or sample operation
                expert_index = expert_index.clone().detach()  # [seq_len] - break view connection
                ep_prob_for_loss = ep_prob.clone()  # [seq_len, n_e] - independent copy for loss
                expert_prob = expert_prob.clone()  # [seq_len] - independent copy
                
                # Extract expert confidence from ep_prob - COMPLETELY ISOLATED
                # Strategy: Use numpy conversion to break ALL connections to computation graph
                with torch.no_grad():
                    seq_len = ep_prob.shape[0]
                    # Convert everything to numpy first to break all connections
                    ep_prob_np = ep_prob.detach().cpu().numpy()  # [seq_len, n_e]
                    expert_index_np = expert_index.detach().cpu().numpy()  # [seq_len]
                    # Use numpy advanced indexing (completely independent)
                    expert_confidence_np = ep_prob_np[np.arange(seq_len), expert_index_np].reshape(-1, 1)  # [seq_len, 1]
                    # Create new tensor from numpy (completely new, no connections)
                    expert_confidence = torch.from_numpy(expert_confidence_np.copy()).to(
                        device=ep_prob.device, dtype=ep_prob.dtype
                    )
                    expert_confidence.requires_grad_(False)
                    # Clean up numpy arrays
                    del ep_prob_np, expert_index_np, expert_confidence_np
                
                # Use cloned ep_prob for loss calculation
                ep_prob = ep_prob_for_loss
                hidden_one = rnn_output.clone().detach().to(device).requires_grad_(False)
                del rnn_output
                bb_size = hidden_one.shape[0]  # Should be seq_len
                
                # Get old expert selection for batch i from all timesteps
                expert_index_old_list = []
                for t in range(len(memories.expert_selection)):
                    timestep_expert = memories.expert_selection[t]
                    if isinstance(timestep_expert, np.ndarray):
                        if i < timestep_expert.shape[0]:
                            expert_index_old_list.append(timestep_expert[i])
                        else:
                            expert_index_old_list.append(timestep_expert[0])
                    else:
                        expert_index_old_list.append(timestep_expert[i] if hasattr(timestep_expert, '__getitem__') and i < len(timestep_expert) else timestep_expert)
                expert_index = torch.tensor(expert_index_old_list, dtype=torch.long).to(device)  # [seq_len]
                # Fix: Use global expert count (n_e * n_g) instead of local expert count (n_e)
                global_n_e = configs.n_e * configs.n_g
                # Ensure hidden_one has the correct shape (batch_size, global_num_expert, rnn_hidden_dim)
                if len(hidden_one.shape) != 3 or hidden_one.shape[1] != global_n_e:
                    # Try to reshape if needed
                    total_elements = hidden_one.numel()
                    expected_elements = bb_size * global_n_e * configs.rnn_hidden_dim
                    if total_elements == expected_elements:
                        hidden_one = hidden_one.view(bb_size, global_n_e, configs.rnn_hidden_dim)
                    else:
                        # Calculate actual hidden dimension and reshape
                        actual_hidden_dim = total_elements // (bb_size * global_n_e)
                        if total_elements == bb_size * global_n_e * actual_hidden_dim:
                            hidden_one = hidden_one.view(bb_size, global_n_e, actual_hidden_dim)
                            if actual_hidden_dim < configs.rnn_hidden_dim:
                                padding = torch.zeros(bb_size, global_n_e, configs.rnn_hidden_dim - actual_hidden_dim, 
                                                     device=hidden_one.device, dtype=hidden_one.dtype)
                                hidden_one = torch.cat([hidden_one, padding], dim=2)
                            elif actual_hidden_dim > configs.rnn_hidden_dim:
                                hidden_one = hidden_one[:, :, :configs.rnn_hidden_dim]
                        else:
                            raise RuntimeError(
                                f"Cannot reshape hidden_one from shape {hidden_one.shape} to "
                                f"({bb_size}, {global_n_e}, {configs.rnn_hidden_dim}). "
                                f"Total elements: {total_elements}, Expected: {expected_elements}."
                            )
                # Recompute update_nodes and update_links for this batch
                # expert_index is [seq_len], need to process each timestep
                # For simplicity, process first timestep only (or process all if needed)
                update_nodes_list = []
                update_links_list = []
                for t in range(len(expert_index_old_list)):
                    expert_idx_t = expert_index_old_list[t]
                    if t < len(env_gpu_nodes) and t < len(replica_map_list) and t < len(data_s_list):
                        # Ensure all inputs are numpy arrays with correct shape
                        # env_gpu_nodes is already stacked, shape [seq_len, n_g, ...]
                        env_gpu_nodes_t = np.array(env_gpu_nodes[t:t+1]) if not isinstance(env_gpu_nodes, np.ndarray) else env_gpu_nodes[t:t+1]
                        
                        # replica_map_list[t] is a single batch's replica_map from timestep t, shape [n_e, n_g] or [1, n_e, n_g]
                        # Need to ensure shape is [1, n_e, n_g] for update_gpu_nodes
                        replica_map_item = replica_map_list[t]
                        if isinstance(replica_map_item, np.ndarray):
                            if replica_map_item.ndim == 2:
                                # [n_e, n_g] -> [1, n_e, n_g]
                                replica_map_t = replica_map_item[np.newaxis, :, :]
                            elif replica_map_item.ndim == 3:
                                # Already [batch_size, n_e, n_g], use as is
                                replica_map_t = replica_map_item
                            else:
                                # Reshape if needed
                                replica_map_t = replica_map_item.reshape(1, -1, configs.n_g) if replica_map_item.size == configs.n_e * configs.n_g else replica_map_item
                        else:
                            # Convert to numpy array
                            replica_map_t = np.array(replica_map_item, ndmin=3)
                            if replica_map_t.ndim == 2:
                                replica_map_t = replica_map_t[np.newaxis, :, :]
                        
                        # data_s_list[t] is a single batch's data from timestep t, shape [n_e, n_g] or [1, n_e, n_g]
                        data_s_item = data_s_list[t]
                        if isinstance(data_s_item, np.ndarray):
                            if data_s_item.ndim == 2:
                                # [n_e, n_g] -> [1, n_e, n_g]
                                data_s_t = data_s_item[np.newaxis, :, :]
                            elif data_s_item.ndim == 3:
                                # Already [batch_size, n_e, n_g], use as is
                                data_s_t = data_s_item
                            else:
                                # Reshape if needed
                                data_s_t = data_s_item.reshape(1, -1, configs.n_g) if data_s_item.size == configs.n_e * configs.n_g else data_s_item
                        else:
                            # Convert to numpy array
                            data_s_t = np.array(data_s_item, ndmin=3)
                            if data_s_t.ndim == 2:
                                data_s_t = data_s_t[np.newaxis, :, :]
                        
                        # embedding from hidden_one, shape [seq_len, n_e, rnn_hidden_dim]
                        embedding_t = hidden_one[t:t+1].cpu().numpy()  # [1, n_e, rnn_hidden_dim]
                        
                        # env_gpu_links
                        env_gpu_links_t = np.array(env_gpu_links[t:t+1]) if not isinstance(env_gpu_links, np.ndarray) else env_gpu_links[t:t+1]
                        
                        update_nodes_t = update_gpu_nodes(
                            env_gpu_nodes_t, np.array([expert_idx_t]), global_n_e, configs.n_g, 
                            replica_map_t, data_s_t, embedding_t
                        )
                        update_links_t = update_gpu_links(
                            env_gpu_links_t, np.array([expert_idx_t]), global_n_e, configs.n_g, 
                            replica_map_t, data_s_t, configs.token_size, configs.data_size, configs.expert_size
                        )
                        update_nodes_list.append(update_nodes_t[0])  # Remove batch dimension
                        update_links_list.append(update_links_t[0])
                
                # Stack to get [seq_len, ...]
                update_nodes = np.stack(update_nodes_list, axis=0) if len(update_nodes_list) > 0 else None
                update_links = np.stack(update_links_list, axis=0) if len(update_links_list) > 0 else None
                
                if update_nodes is None:
                    continue
                
                # Convert to tensor (use from_numpy instead of deepcopy for efficiency)
                gpu_update_nodes = torch.from_numpy(update_nodes).to(device).requires_grad_(False)
                gpu_update_links = torch.from_numpy(update_links).to(device).requires_grad_(False)
                # Use expert confidence computed above
                # CRITICAL: Clone gpu_policy outputs to break any view connections
                gpu_result = self.gpu_policy(
                    gp_nodes=gpu_update_nodes, 
                    gp_links=gpu_update_links, 
                    old_policy=False,
                    expert_confidence=expert_confidence  # [batch_size, 1]
                )
                # 支持多GPU选择模式（返回4个值）或单GPU模式（返回3个值）
                if len(gpu_result) == 4:
                    gpu_prob, gpu_index, gp_prob, gpu_mask_update = gpu_result
                else:
                    gpu_prob, gpu_index, gp_prob = gpu_result
                    gpu_mask_update = None
                # Clone outputs immediately to break view connections
                gpu_index = gpu_index.clone().detach()  # [seq_len] - break view connection
                gp_prob = gp_prob.clone()  # [seq_len, n_g] - independent copy
                gpu_prob = gpu_prob.clone()  # [seq_len] - independent copy
                if gpu_mask_update is not None:
                    gpu_mask_update = gpu_mask_update.clone().detach()  # [seq_len, n_g]
                del gpu_update_links
                del gpu_update_nodes
                t_e = time.time()
                # Combine (action_e, action_g)
                # memories.expert_selection is a list of length seq_len, each element is [actual_data_batch_size]
                # For batch i, we need to extract the i-th element from each timestep
                expert_selection_list = memories.expert_selection  # List of length seq_len
                gpu_selection_list = memories.gpu_selection  # List of length seq_len
                
                # Extract the i-th batch element from each timestep
                old_ep_action_list = []
                old_gp_action_list = []
                for t in range(seq_len):
                    if t < len(expert_selection_list):
                        timestep_expert = expert_selection_list[t]  # [actual_data_batch_size] or scalar
                        if isinstance(timestep_expert, np.ndarray):
                            if timestep_expert.ndim > 0 and i < timestep_expert.shape[0]:
                                old_ep_action_list.append(timestep_expert[i])
                            else:
                                old_ep_action_list.append(timestep_expert if timestep_expert.ndim == 0 else timestep_expert[0])
                        else:
                            old_ep_action_list.append(timestep_expert[i] if hasattr(timestep_expert, '__getitem__') and i < len(timestep_expert) else timestep_expert)
                    
                    if t < len(gpu_selection_list):
                        timestep_gpu = gpu_selection_list[t]  # [actual_data_batch_size] or scalar
                        if isinstance(timestep_gpu, np.ndarray):
                            if timestep_gpu.ndim > 0 and i < timestep_gpu.shape[0]:
                                old_gp_action_list.append(timestep_gpu[i])
                            else:
                                old_gp_action_list.append(timestep_gpu if timestep_gpu.ndim == 0 else timestep_gpu[0])
                        else:
                            old_gp_action_list.append(timestep_gpu[i] if hasattr(timestep_gpu, '__getitem__') and i < len(timestep_gpu) else timestep_gpu)
                
                # Convert to tensors
                old_ep_action = torch.tensor(old_ep_action_list, dtype=torch.long).to(device)  # [seq_len]
                old_gp_action = torch.tensor(old_gp_action_list, dtype=torch.long).to(device)  # [seq_len]
                
                # Clone ep_prob and gp_prob to avoid inplace operations
                ep_prob_clone = ep_prob.clone()
                gp_prob_clone = gp_prob.clone()
                
                dist = Categorical(ep_prob_clone)
                expert_prob = dist.log_prob(old_ep_action)
                expert_log_prob.append(expert_prob)
                expert_entropy.append(dist.entropy())
                dist = Categorical(gp_prob_clone)
                gpu_prob = dist.log_prob(old_gp_action)
                gpu_log_prob.append(gpu_prob)
                gpu_entropy.append(dist.entropy())
            
            # Convert lists to tensors
            # expert_log_prob is a list of length b_size, each element is [seq_len]
            # expert_log_old_prob_list is a list of length b_size, each element is a list of length seq_len
            expert_log_prob = torch.stack(expert_log_prob, 0)  # [b_size, seq_len] (no permute needed)
            
            # Convert expert_log_old_prob_list to tensor
            # Ensure dimensions match expert_log_prob
            actual_b_size = expert_log_prob.shape[0]
            actual_seq_len = expert_log_prob.shape[1]
            
            if len(expert_log_old_prob_list) > 0 and len(expert_log_old_prob_list[0]) > 0:
                # Pad or truncate to match actual_b_size
                if len(expert_log_old_prob_list) < actual_b_size:
                    # Pad with zeros
                    seq_len_old = len(expert_log_old_prob_list[0])
                    for _ in range(actual_b_size - len(expert_log_old_prob_list)):
                        expert_log_old_prob_list.append([0.0] * seq_len_old)
                elif len(expert_log_old_prob_list) > actual_b_size:
                    # Truncate
                    expert_log_old_prob_list = expert_log_old_prob_list[:actual_b_size]
                
                expert_log_old_prob = torch.tensor(expert_log_old_prob_list, dtype=torch.float).to(device)  # [b_size, seq_len_old]
                # Ensure seq_len matches
                if expert_log_old_prob.shape[1] != actual_seq_len:
                    if expert_log_old_prob.shape[1] < actual_seq_len:
                        # Pad
                        padding = torch.zeros(expert_log_old_prob.shape[0], 
                                             actual_seq_len - expert_log_old_prob.shape[1],
                                             device=expert_log_old_prob.device)
                        expert_log_old_prob = torch.cat([expert_log_old_prob, padding], dim=1)
                    else:
                        # Truncate
                        expert_log_old_prob = expert_log_old_prob[:, :actual_seq_len]
            else:
                # Fallback: use zeros
                expert_log_old_prob = torch.zeros_like(expert_log_prob)
            
            gpu_log_prob = torch.stack(gpu_log_prob, 0)  # [b_size, seq_len] (no permute needed)
            
            # Convert gpu_log_old_prob_list to tensor
            # Ensure dimensions match gpu_log_prob
            if len(gpu_log_old_prob_list) > 0 and len(gpu_log_old_prob_list[0]) > 0:
                # Pad or truncate to match actual_b_size
                if len(gpu_log_old_prob_list) < actual_b_size:
                    # Pad with zeros
                    seq_len_old = len(gpu_log_old_prob_list[0])
                    for _ in range(actual_b_size - len(gpu_log_old_prob_list)):
                        gpu_log_old_prob_list.append([0.0] * seq_len_old)
                elif len(gpu_log_old_prob_list) > actual_b_size:
                    # Truncate
                    gpu_log_old_prob_list = gpu_log_old_prob_list[:actual_b_size]
                
                gpu_log_old_prob = torch.tensor(gpu_log_old_prob_list, dtype=torch.float).to(device)  # [b_size, seq_len_old]
                # Ensure seq_len matches
                if gpu_log_old_prob.shape[1] != actual_seq_len:
                    if gpu_log_old_prob.shape[1] < actual_seq_len:
                        # Pad
                        padding = torch.zeros(gpu_log_old_prob.shape[0], 
                                             actual_seq_len - gpu_log_old_prob.shape[1],
                                             device=gpu_log_old_prob.device)
                        gpu_log_old_prob = torch.cat([gpu_log_old_prob, padding], dim=1)
                    else:
                        # Truncate
                        gpu_log_old_prob = gpu_log_old_prob[:, :actual_seq_len]
            else:
                # Fallback: use zeros
                gpu_log_old_prob = torch.zeros_like(gpu_log_prob)
            expert_entropy = torch.stack(expert_entropy, 0)  # [b_size, seq_len] (no permute needed)
            gpu_entropy = torch.stack(gpu_entropy, 0)  # [b_size, seq_len] (no permute needed)
            
            # Policy loss
            expert_loss_list = []
            gpu_loss_list = []
            bsize = expert_log_prob.shape[0]
            # Compute value predictions for critic loss (during update, with gradients)
            expert_values_pred = []
            gpu_values_pred = []
            
            for j in range(bsize):
                # CRITICAL: Clone indexed tensors to avoid view operations
                # Indexing like [j] creates a view, which can cause inplace operation errors
                expert_log_prob_j = expert_log_prob[j].clone()  # [seq_len] - break view
                gpu_log_prob_j = gpu_log_prob[j].clone()  # [seq_len] - break view
                expert_log_old_prob_j = expert_log_old_prob[j].detach().clone()  # [seq_len] - break view
                gpu_log_old_prob_j = gpu_log_old_prob[j].detach().clone()  # [seq_len] - break view
                # CRITICAL: Use separate advantages for expert and gpu to ensure independent computation graphs
                # CRITICAL: Indexing [j] creates a view, so we must clone to break view relationship
                # This prevents inplace operation errors during backward
                expert_advantages_j = expert_advantages_all[j].clone()  # [seq_len] - expert-specific (break view)
                gpu_advantages_j = gpu_advantages_all[j].clone()  # [seq_len] - gpu-specific (break view)
                expert_entropy_j = expert_entropy[j].clone()  # [seq_len] - break view
                gpu_entropy_j = gpu_entropy[j].clone()  # [seq_len] - break view
                
                expert_ratios = torch.exp(expert_log_prob_j - expert_log_old_prob_j)
                gpu_ratios = torch.exp(gpu_log_prob_j - gpu_log_old_prob_j)
                
                # Policy loss (PPO-Clip)
                # CRITICAL: Use separate advantages for expert and gpu to ensure independent computation graphs
                # All tensors are already cloned or independent, no need to clone again
                expert_ratios_clone = expert_ratios
                gpu_ratios_clone = gpu_ratios
                expert_entropy_clone = expert_entropy_j
                gpu_entropy_clone = gpu_entropy_j
                
                # Expert policy loss uses expert-specific advantages (independent computation graph)
                expert_surr1 = expert_ratios_clone * expert_advantages_j
                expert_surr2 = torch.clamp(expert_ratios_clone, 1 - self.eps_clip, 1 + self.eps_clip) * expert_advantages_j
                expert_loss = -1 * torch.min(expert_surr1, expert_surr2) - entloss_coef * expert_entropy_clone
                expert_loss_list.append(expert_loss / bsize)
                
                # GPU policy loss uses gpu-specific advantages (independent computation graph)
                gpu_surr1 = gpu_ratios_clone * gpu_advantages_j
                gpu_surr2 = torch.clamp(gpu_ratios_clone, 1 - self.eps_clip, 1 + self.eps_clip) * gpu_advantages_j
                gpu_loss = -1 * torch.min(gpu_surr1, gpu_surr2) - entloss_coef * gpu_entropy_clone
                gpu_loss_list.append(gpu_loss / bsize)
                
                # CRITICAL FIX: 清理循环中的临时tensor，释放内存
                # 在循环迭代结束时删除不再使用的tensor，防止内存累积
                del expert_log_prob_j, gpu_log_prob_j, expert_log_old_prob_j, gpu_log_old_prob_j
                del expert_advantages_j, gpu_advantages_j, expert_entropy_j, gpu_entropy_j
                del expert_ratios, gpu_ratios, expert_ratios_clone, gpu_ratios_clone
                del expert_entropy_clone, gpu_entropy_clone
                del expert_surr1, expert_surr2, gpu_surr1, gpu_surr2
                del expert_loss, gpu_loss
                
                # 定期清理GPU缓存，防止内存累积（每处理一定数量的样本后清理一次）
                if device.type == "cuda" and (j + 1) % max(1, bsize // 4) == 0:
                    torch.cuda.empty_cache()
            
            # Sum losses (non-inplace)
            expert_loss_sum = sum(expert_loss_list)
            gpu_loss_sum = sum(gpu_loss_list)
                
            # Value loss (MSE between predicted values and returns)
            # CRITICAL FIX: expert_values_pred_all and gpu_values_pred_all are computed at the start of this iteration
            # They are already stacked and ready to use for loss computation
            # CRITICAL FIX: Compute separate returns for expert and gpu to ensure independent computation graphs
            # Problem: returns_all depends on (expert_val_pred + gpu_val_pred)/2, creating shared nodes
            # Solution: Compute returns separately for each critic using their own values
            # This ensures expert_critic_loss and gpu_critic_loss have completely independent graphs
            expert_critic_loss_list = []
            gpu_critic_loss_list = []
            
            for j in range(bsize):
                # Get pre-computed predictions and returns (keep computation graph for gradients)
                # CRITICAL: Use pre-computed expert and gpu returns from GAE calculation
                # These are computed separately and have independent computation graphs
                # CRITICAL: Indexing [j] creates a view, so we must clone to break view relationship
                # This prevents inplace operation errors during backward
                expert_val_pred = expert_values_pred_all[j].clone()  # [seq_len] - from expert_critic (break view)
                gpu_val_pred = gpu_values_pred_all[j].clone()  # [seq_len] - from gpu_critic (break view)
                expert_returns = expert_returns_all[j].clone()  # [seq_len] - expert-specific returns (break view)
                gpu_returns = gpu_returns_all[j].clone()  # [seq_len] - gpu-specific returns (break view)
                
                # Value loss: MSE between predicted values and their respective returns
                # Both expert and gpu have completely independent computation graphs
                expert_critic_loss_list.append(F.mse_loss(expert_val_pred, expert_returns) / bsize)
                gpu_critic_loss_list.append(F.mse_loss(gpu_val_pred, gpu_returns) / bsize)
                
                # CRITICAL FIX: 清理循环中的临时tensor，释放内存
                # 在循环迭代结束时删除不再使用的tensor，防止内存累积
                del expert_val_pred, gpu_val_pred, expert_returns, gpu_returns
                
                # 定期清理GPU缓存，防止内存累积（每处理一定数量的样本后清理一次）
                if device.type == "cuda" and (j + 1) % max(1, bsize // 4) == 0:
                    torch.cuda.empty_cache()
            
            # Sum critic losses (non-inplace)
            expert_critic_loss = sum(expert_critic_loss_list)
            gpu_critic_loss = sum(gpu_critic_loss_list)
            
            # OPTIMIZATION: Clip value loss to prevent extreme values that cause gradient explosion
            # Limit value loss to maximum 10.0 to stabilize training
            expert_critic_loss = torch.clamp(expert_critic_loss, max=10.0)
            gpu_critic_loss = torch.clamp(gpu_critic_loss, max=10.0)
            
            # CRITICAL FIX: Separate value losses to avoid shared computation graph nodes
            # When using retain_graph=True with multiple backward calls, shared nodes cause version mismatch
            # By creating separate value_loss for each network, we ensure independent computation graphs
            expert_value_loss = vloss_coef * expert_critic_loss
            gpu_value_loss = vloss_coef * gpu_critic_loss
            
            # Combined loss: policy loss + value loss (now with independent value losses)
            # CRITICAL: Build losses separately to ensure complete independence
            # Even though components are independent, we need to ensure no shared intermediate nodes
            total_expert_loss = expert_loss_sum.mean() + expert_value_loss
            total_gpu_loss = gpu_loss_sum.mean() + gpu_value_loss
            
            # Collect monitoring metrics (before backward pass to avoid affecting gradients)
            # CRITICAL: Use .detach() before statistics to ensure we don't affect computation graph
            # Even .mean() and .std() can create new computation graph nodes, so we detach first
            # 1. Advantage statistics (compute combined for monitoring)
            advantages_combined = ((expert_advantages_all + gpu_advantages_all) / 2.0).detach()
            advantage_mean = advantages_combined.mean().item()
            advantage_std = advantages_combined.std().item()
            
            # 2. Policy ratio statistics
            expert_ratios_all = torch.exp(expert_log_prob - expert_log_old_prob.detach())  # [b_size, seq_len]
            gpu_ratios_all = torch.exp(gpu_log_prob - gpu_log_old_prob.detach())  # [b_size, seq_len]
            expert_ratios_all_detached = expert_ratios_all.detach()
            gpu_ratios_all_detached = gpu_ratios_all.detach()
            expert_ratio_mean = expert_ratios_all_detached.mean().item()
            expert_ratio_std = expert_ratios_all_detached.std().item()
            gpu_ratio_mean = gpu_ratios_all_detached.mean().item()
            gpu_ratio_std = gpu_ratios_all_detached.std().item()
            
            # 3. Value prediction statistics (compute combined for monitoring)
            # CRITICAL: Compute combined values and returns from expert and gpu for monitoring
            values_pred_combined = ((expert_values_pred_all + gpu_values_pred_all) / 2.0).detach()
            returns_combined = ((expert_returns_all + gpu_returns_all) / 2.0).detach()
            value_pred_mean = values_pred_combined.mean().item()
            value_pred_std = values_pred_combined.std().item()
            returns_mean = returns_combined.mean().item()
            returns_std = returns_combined.std().item()
            
            # 4. Critic loss statistics
            expert_critic_loss_val = expert_critic_loss.item()
            gpu_critic_loss_val = gpu_critic_loss.item()
            
            # ===== OPTIMAL SOLUTION: Completely separate backward passes without retain_graph =====
            # retain_graph=True 的作用：
            # 1. 保留计算图，允许多次 backward
            # 2. 如果两个loss共享计算图节点，必须使用 retain_graph=True
            # 
            # 但是，retain_graph=True 的问题：
            # 1. 如果共享节点被inplace操作修改，会导致版本冲突错误
            # 2. 内存占用更大（需要保留整个计算图）
            # 
            # 最佳方案：完全分离两个loss的计算图，然后分别 backward，不使用 retain_graph=True
            # 这样：
            # 1. 避免版本冲突（因为计算图完全独立）
            # 2. 内存更高效（第一个backward后释放计算图）
            # 3. 数学上等价（两个loss本来就是独立的）
            # 
            # 我们已经确保了：
            # 1. expert_advantages_all 和 gpu_advantages_all 完全独立计算
            # 2. expert_returns_all 和 gpu_returns_all 完全独立计算
            # 3. expert_value_loss 和 gpu_value_loss 完全独立计算
            # 4. 所有view操作都通过clone()打破
            # 5. expert_policy 和 gpu_policy 是完全独立的网络
            # 6. expert_critic 和 gpu_critic 是完全独立的网络
            # 
            # 因此，total_expert_loss 和 total_gpu_loss 的计算图应该是完全独立的
            # 我们可以先 backward total_expert_loss 并 step，然后 backward total_gpu_loss 并 step
            
            # CRITICAL FIX: Use retain_graph=True for k_epochs > 1
            # Problem: expert_values_pred_all, gpu_values_pred_all, expert_advantages_all, etc.
            # are computed OUTSIDE the k_epochs loop but used INSIDE the loop
            # After first backward, their computation graph is released, causing "backward through graph a second time" error
            # Solution: Use retain_graph=True when k_epochs > 1, but ensure no shared nodes between expert and gpu losses
            
            # Expert update (policy + critic) - first backward
            # CRITICAL FIX: No longer need retain_graph=True because values/advantages are recomputed each iteration
            # Each iteration has a fresh computation graph with no shared nodes across iterations
            self.expert_optimizer.zero_grad()
            total_expert_loss.backward()  # No retain_graph needed - fresh computation graph each iteration
            # Gradient clipping after backward
            # OPTIMIZATION: Use stricter clipping for critic to prevent gradient explosion
            expert_policy_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.expert_policy.parameters(), max_norm=self.max_grad_norm_policy
            )
            expert_critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.expert_critic.parameters(), max_norm=self.max_grad_norm_critic
            )
            # Step optimizer immediately after backward and clipping
            self.expert_optimizer.step()
            
            # GPU update (policy + critic) - second backward
            # CRITICAL: total_gpu_loss is completely independent of total_expert_loss
            # We've ensured this through separate GAE computation, separate returns, separate value losses
            # No retain_graph needed - fresh computation graph each iteration
            self.gpu_optimizer.zero_grad()
            total_gpu_loss.backward()  # No retain_graph needed - fresh computation graph each iteration
            # Gradient clipping after backward
            # OPTIMIZATION: Use stricter clipping for critic to prevent gradient explosion
            gpu_policy_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.gpu_policy.parameters(), max_norm=self.max_grad_norm_policy
            )
            gpu_critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.gpu_critic.parameters(), max_norm=self.max_grad_norm_critic
            )
            # Step optimizer immediately after backward and clipping
            self.gpu_optimizer.step()
            
            # Store monitoring metrics (if last epoch, log them)
            if _ == configs.k_epochs - 1:
                # Store metrics for this update
                if not hasattr(self, 'update_metrics'):
                    self.update_metrics = {
                        'advantage_mean': [],
                        'advantage_std': [],
                        'expert_ratio_mean': [],
                        'expert_ratio_std': [],
                        'gpu_ratio_mean': [],
                        'gpu_ratio_std': [],
                        'value_pred_mean': [],
                        'value_pred_std': [],
                        'returns_mean': [],
                        'returns_std': [],
                        'expert_critic_loss': [],
                        'gpu_critic_loss': [],
                        'expert_policy_grad_norm': [],
                        'expert_critic_grad_norm': [],
                        'gpu_policy_grad_norm': [],
                        'gpu_critic_grad_norm': []
                    }
                
                self.update_metrics['advantage_mean'].append(advantage_mean)
                self.update_metrics['advantage_std'].append(advantage_std)
                self.update_metrics['expert_ratio_mean'].append(expert_ratio_mean)
                self.update_metrics['expert_ratio_std'].append(expert_ratio_std)
                self.update_metrics['gpu_ratio_mean'].append(gpu_ratio_mean)
                self.update_metrics['gpu_ratio_std'].append(gpu_ratio_std)
                self.update_metrics['value_pred_mean'].append(value_pred_mean)
                self.update_metrics['value_pred_std'].append(value_pred_std)
                self.update_metrics['returns_mean'].append(returns_mean)
                self.update_metrics['returns_std'].append(returns_std)
                self.update_metrics['expert_critic_loss'].append(expert_critic_loss_val)
                self.update_metrics['gpu_critic_loss'].append(gpu_critic_loss_val)
                self.update_metrics['expert_policy_grad_norm'].append(expert_policy_grad_norm.item())
                self.update_metrics['expert_critic_grad_norm'].append(expert_critic_grad_norm.item())
                self.update_metrics['gpu_policy_grad_norm'].append(gpu_policy_grad_norm.item())
                self.update_metrics['gpu_critic_grad_norm'].append(gpu_critic_grad_norm.item())
            
            # weight decay
            if configs.decayflag:
                self.expert_scheduler.step()
                self.gpu_scheduler.step()
        
        self.old_expert_policy.load_state_dict(self.expert_policy.state_dict())
        self.old_gpu_policy.load_state_dict(self.gpu_policy.state_dict())
        
        # Return losses and monitoring metrics (if collected)
        monitoring_metrics = None
        if hasattr(self, 'update_metrics') and len(self.update_metrics['advantage_mean']) > 0:
            # Compute average metrics across all epochs
            monitoring_metrics = {
                'advantage_mean': np.mean(self.update_metrics['advantage_mean']),
                'advantage_std': np.mean(self.update_metrics['advantage_std']),
                'expert_ratio_mean': np.mean(self.update_metrics['expert_ratio_mean']),
                'expert_ratio_std': np.mean(self.update_metrics['expert_ratio_std']),
                'gpu_ratio_mean': np.mean(self.update_metrics['gpu_ratio_mean']),
                'gpu_ratio_std': np.mean(self.update_metrics['gpu_ratio_std']),
                'value_pred_mean': np.mean(self.update_metrics['value_pred_mean']),
                'value_pred_std': np.mean(self.update_metrics['value_pred_std']),
                'returns_mean': np.mean(self.update_metrics['returns_mean']),
                'returns_std': np.mean(self.update_metrics['returns_std']),
                'expert_critic_loss': np.mean(self.update_metrics['expert_critic_loss']),
                'gpu_critic_loss': np.mean(self.update_metrics['gpu_critic_loss']),
                'expert_policy_grad_norm': np.mean(self.update_metrics['expert_policy_grad_norm']),
                'expert_critic_grad_norm': np.mean(self.update_metrics['expert_critic_grad_norm']),
                'gpu_policy_grad_norm': np.mean(self.update_metrics['gpu_policy_grad_norm']),
                'gpu_critic_grad_norm': np.mean(self.update_metrics['gpu_critic_grad_norm'])
            }
            # Clear metrics for next update
            for key in self.update_metrics:
                self.update_metrics[key].clear()
        
        # Clear GPU cache after update to free memory
        if device.type == "cuda":
            torch.cuda.empty_cache()
        
        return expert_loss_sum.mean().item(), gpu_loss_sum.mean().item(), monitoring_metrics


def main(epochs):
    """
    主训练函数：支持layer级别的放置方案管理
    
    训练流程：
    1. 对每个batch，依次处理所有MoE layer（layer 0, 1, 2, ..., num_moe_layers-1）
    2. 每个layer独立管理放置方案，互不干扰
    3. 使用PPO算法更新策略
    """
    # ========== 初始化阶段 ==========
    # 1. 设备初始化
    if configs.device.startswith("cuda:"):
        device_id = int(configs.device.split(":")[1])
        if torch.cuda.is_available() and device_id < torch.cuda.device_count():
            torch.cuda.set_device(device_id)
    
    # 2. 检查是否为rank 0（分布式训练）
    try:
        import torch.distributed as dist
        is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
    except:
        is_rank_0 = True
    
    # 3. 设备配置和验证
    cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    if configs.device.startswith("cuda:"):
        device_id = int(configs.device.split(":")[1])
        if torch.cuda.is_available():
            actual_device_count = torch.cuda.device_count()
            if cuda_visible_devices is not None:
                visible_list = [int(x.strip()) for x in cuda_visible_devices.split(',') if x.strip()]
                if device_id in visible_list:
                    remapped_index = visible_list.index(device_id)
                    device = torch.device(f"cuda:{remapped_index}")
                    torch.cuda.set_device(remapped_index)
                    if is_rank_0:
                        print(f"[DEVICE] GPU {device_id} remapped to {device} (CUDA_VISIBLE_DEVICES={cuda_visible_devices})")
                else:
                    device = torch.device("cuda:0")
                    torch.cuda.set_device(0)
                    if is_rank_0:
                        print(f"[DEVICE] Warning: GPU {device_id} not in CUDA_VISIBLE_DEVICES. Using {device} instead.")
            else:
                if device_id < actual_device_count:
                    device = torch.device(configs.device)
                    torch.cuda.set_device(device_id)
                else:
                    device = torch.device("cuda:0")
                    torch.cuda.set_device(0)
            torch.cuda.empty_cache()
        else:
            device = torch.device("cpu")
            if is_rank_0:
                print("[DEVICE] CUDA not available, using CPU")
    else:
        device = torch.device("cpu")
    
    if device.type == "cuda":
        torch.cuda.set_device(device.index)
        current_device = torch.cuda.current_device()
        if is_rank_0:
            print(f"[DEVICE] Using GPU {device.index}, Current CUDA device: {current_device}")
    
    configs.device = str(device)
    
    # 4. 模块导入
    try:
        from .uniform_instance import Regular_Dataset
        from .Simulate_Env import Simulate_Env
        from .agent_utils import update_gpu_nodes, update_gpu_links, calculate_average_except_one
    except ImportError:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        import importlib.util
        
        if 'fmoe.Params' not in sys.modules:
            spec_params = importlib.util.spec_from_file_location("fmoe.Params", os.path.join(current_dir, "Params.py"))
            Params_module = importlib.util.module_from_spec(spec_params)
            sys.modules['fmoe.Params'] = Params_module
            if 'fmoe' not in sys.modules:
                sys.modules['fmoe'] = type(sys)('fmoe')
            sys.modules['fmoe'].Params = Params_module
            spec_params.loader.exec_module(Params_module)
        
        spec_uniform = importlib.util.spec_from_file_location("fmoe.uniform_instance", os.path.join(current_dir, "uniform_instance.py"))
        uniform_instance = importlib.util.module_from_spec(spec_uniform)
        uniform_instance.__package__ = 'fmoe'
        uniform_instance.__name__ = 'fmoe.uniform_instance'
        sys.modules['fmoe.uniform_instance'] = uniform_instance
        spec_uniform.loader.exec_module(uniform_instance)
        Regular_Dataset = uniform_instance.Regular_Dataset
        
        spec_sim = importlib.util.spec_from_file_location("fmoe.Simulate_Env", os.path.join(current_dir, "Simulate_Env.py"))
        Simulate_Env_mod = importlib.util.module_from_spec(spec_sim)
        Simulate_Env_mod.__package__ = 'fmoe'
        Simulate_Env_mod.__name__ = 'fmoe.Simulate_Env'
        sys.modules['fmoe.Simulate_Env'] = Simulate_Env_mod
        spec_sim.loader.exec_module(Simulate_Env_mod)
        Simulate_Env = Simulate_Env_mod.Simulate_Env
        
        spec_agent = importlib.util.spec_from_file_location("fmoe.agent_utils", os.path.join(current_dir, "agent_utils.py"))
        agent_utils = importlib.util.module_from_spec(spec_agent)
        agent_utils.__package__ = 'fmoe'
        agent_utils.__name__ = 'fmoe.agent_utils'
        agent_utils.Params = sys.modules['fmoe.Params']
        sys.modules['fmoe.agent_utils'] = agent_utils
        spec_agent.loader.exec_module(agent_utils)
        update_gpu_nodes = agent_utils.update_gpu_nodes
        update_gpu_links = agent_utils.update_gpu_links
        calculate_average_except_one = agent_utils.calculate_average_except_one
    
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    
    # 5. 数据加载
    if not configs.use_data:
        if is_rank_0:
            print("Error: use_data must be True. Please set configs.use_data=True and provide data_path")
        return
    
    if is_rank_0:
        print(f"Loading data from: {configs.data_path}")
    data = np.load(configs.data_path)
    if is_rank_0:
        print(f"Data shape: {data.shape}, Target train_step: {configs.train_step}")
    
    train_dataset = Regular_Dataset(data, target_train_step=configs.train_step)
    train_dataset, validat_dataset = torch.utils.data.random_split(
        train_dataset, [train_dataset.train_size, train_dataset.val_size]
    )
    data_loader = DataLoader(train_dataset, batch_size=configs.batch_size, shuffle=True)
    valid_loader = DataLoader(validat_dataset, batch_size=configs.batch_size, shuffle=False)
    
    # 6. 初始化PPO
    ppo = PPO(
        configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
        n_e=configs.n_e, n_g=configs.n_g,
        num_layers=configs.num_layers,
        neighbor_pooling_type=configs.neighbor_pooling_type,
        input_dim=configs.input_dim,
        hidden_dim=configs.hidden_dim,
        num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
        num_mlp_layers_actor=configs.num_mlp_layers_actor,
        hidden_dim_actor=configs.hidden_dim_actor,
        num_mlp_layers_critic=configs.num_mlp_layers_critic,
        hidden_dim_critic=configs.hidden_dim_critic
    )
    
    if device.type == "cuda":
        torch.cuda.set_device(device.index)
    
    ppo.expert_policy = ppo.expert_policy.to(device)
    ppo.gpu_policy = ppo.gpu_policy.to(device)
    ppo.old_expert_policy = ppo.old_expert_policy.to(device)
    ppo.old_gpu_policy = ppo.old_gpu_policy.to(device)
    ppo.expert_critic = ppo.expert_critic.to(device)
    ppo.gpu_critic = ppo.gpu_critic.to(device)
    
    # 7. 加载预训练权重（可选）
    if getattr(configs, 'use_pretrained_predictor', False):
        try:
            from .utils.weight_transfer import load_and_transfer_weights
        except ImportError:
            import importlib.util
            current_dir = os.path.dirname(os.path.abspath(__file__))
            spec_weight_transfer = importlib.util.spec_from_file_location(
                "fmoe.utils.weight_transfer",
                os.path.join(current_dir, "utils", "weight_transfer.py")
            )
            weight_transfer_module = importlib.util.module_from_spec(spec_weight_transfer)
            spec_weight_transfer.loader.exec_module(weight_transfer_module)
            load_and_transfer_weights = weight_transfer_module.load_and_transfer_weights
        
        predictor_path = getattr(configs, 'pretrained_predictor_path',
                                './saved_models/routing_predictor_v4/best_model.pth')
        if os.path.exists(predictor_path):
            if is_rank_0:
                print(f"\n{'='*60}")
                print(f"加载预训练LSTM权重: {predictor_path}")
                print(f"{'='*60}")
            try:
                transfer_stats = load_and_transfer_weights(predictor_path, ppo.expert_policy, device=str(device))
                ppo.old_expert_policy.load_state_dict(ppo.expert_policy.state_dict())
                if is_rank_0:
                    print(f"✓ 预训练权重加载完成: 匹配={transfer_stats['matched']}, "
                          f"适配={transfer_stats['adapted']}, 跳过={transfer_stats['skipped']}")
            except Exception as e:
                if is_rank_0:
                    print(f"⚠ 预训练权重加载失败: {e}，继续从头训练")
        else:
            if is_rank_0:
                print(f"⚠ 预训练权重文件不存在: {predictor_path}，继续从头训练")
    
    # 8. 加载RL checkpoint（可选）
    if configs.ckpt_path is not None:
        expert_ckpt = torch.load(os.path.join(configs.ckpt_path, "policy_expert.pth"), map_location=device, weights_only=False)
        gpu_ckpt = torch.load(os.path.join(configs.ckpt_path, "policy_gpu.pth"), map_location=device, weights_only=False)
        ppo.expert_policy.load_state_dict(expert_ckpt["model_state_dict"])
        ppo.gpu_policy.load_state_dict(gpu_ckpt["model_state_dict"])
        ppo.gpu_optimizer.load_state_dict(gpu_ckpt["optimizer_state_dict"])
        ppo.old_expert_policy.load_state_dict(expert_ckpt["model_state_dict"])
        ppo.old_gpu_policy.load_state_dict(gpu_ckpt["model_state_dict"])
        ppo.expert_optimizer.load_state_dict(expert_ckpt["optimizer_state_dict"])
        if is_rank_0:
            print(f"Loaded checkpoint from {configs.ckpt_path}")
    
    # ========== 训练阶段 ==========
    # 获取配置参数
    enable_layer_placement = getattr(configs, 'enable_layer_placement', True)
    num_moe_layers = getattr(configs, 'num_moe_layers', 12)
    layer_state_mapping = getattr(configs, 'layer_state_mapping', 'direct')
    
    if is_rank_0:
        print(f"\n{'='*60}")
        print(f"开始训练 - Layer级别放置方案管理")
        print(f"{'='*60}")
        print(f"MoE Layer数量: {num_moe_layers}")
        print(f"Layer-State映射: {layer_state_mapping}")
        print(f"训练轮数: {epochs}, 每轮batch数: {len(data_loader)}")
        print(f"{'='*60}\n")
    
    ppo.old_expert_policy.train()
    ppo.old_gpu_policy.train()
    
    record = 1000000
    times, costs = [], []
    expert_losses, gpu_losses = [], []
    
    # OPTIMIZED: Reward smoothing using EMA to reduce variance
    reward_ema = 0.0  # Exponential moving average of rewards
    reward_ema_alpha = 0.95  # EMA decay factor (0.95 = 95% old, 5% new)
    reward_ema_count = 0  # Counter for initialization
    
    # ========== 核心训练指标记录（简化版） ==========
    # 获取num_moe_layers用于初始化layer级别的指标列
    num_moe_layers_for_metrics = getattr(configs, 'num_moe_layers', 12)
    # 调整顺序：每个layer的所有数据相邻
    # RECORDING FIX: 添加iteration_idx字段，记录每个迭代的策略
    training_metrics = {
        'batch_idx': [],
        'iteration_idx': [],  # 新增：迭代索引（在batch内的迭代编号）
        'expert_loss': [],
        'gpu_loss': [],
        'reward_mean': [],
        'speedup_raw': [],
        'actual_speedup': [],
        'latency_rl': []
    }
    # 为每个layer添加所有指标（按layer分组，每个layer的所有数据相邻）
    for layer_id in range(num_moe_layers_for_metrics):
        training_metrics[f'latency_rl_layer_{layer_id}'] = []
        training_metrics[f'latency_baseline_layer_{layer_id}'] = []
        training_metrics[f'speedup_layer_{layer_id}'] = []
        training_metrics[f'expert_load_ratio_layer_{layer_id}'] = []  # 专家负载比例（归一化后的负载分布）
        training_metrics[f'expert_selected_layer_{layer_id}'] = []  # RL策略选择的专家索引（众数）
        training_metrics[f'gpu_selected_layer_{layer_id}'] = []  # RL策略选择的GPU索引（众数）
        training_metrics[f'replica_created_layer_{layer_id}'] = []  # 是否创建副本（1=创建，0=未创建，-1=删除）
    
    metrics_file = None
    rl_routing_file = None
    rl_replica_file = None
    
    # 全局batch计数器（跨epoch连续计数）
    global_batch_idx = 0
    if is_rank_0:
        import csv
        import json
        metrics_dir = os.path.join(configs.save_path, 'training_metrics')
        os.makedirs(metrics_dir, exist_ok=True)
        metrics_file = os.path.join(metrics_dir, 'training_metrics.csv')
        with open(metrics_file, 'w', newline='') as f:
            writer = csv.writer(f)
            # RECORDING FIX: 添加iteration_idx到表头
            header = ['batch_idx', 'iteration_idx'] + [k for k in training_metrics.keys() if k != 'batch_idx']
            writer.writerow(header)
        
        # 创建RL监控文件（分离路由数据和replica_map）
        rl_routing_file = os.path.join(metrics_dir, 'rl_routing_data.jsonl')  # 路由数据文件
        rl_replica_file = os.path.join(metrics_dir, 'rl_replica_map.jsonl')  # replica_map文件
        # JSONL格式：每行一个JSON对象，分别记录路由数据和replica_map
        # 每次训练开始时重新创建文件（清空旧内容）
        with open(rl_routing_file, 'w', encoding='utf-8') as f:
            pass  # 创建空文件
        with open(rl_replica_file, 'w', encoding='utf-8') as f:
            pass  # 创建空文件
    
    
    # ========== 学习率调度器初始化 ==========
    enable_lr_scheduler = getattr(configs, 'enable_lr_scheduler', False)
    lr_scheduler = None
    lr_scheduler_verbose = False  # 默认值，如果启用调度器会被覆盖
    if enable_lr_scheduler:
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        lr_scheduler_type = getattr(configs, 'lr_scheduler_type', 'plateau')
        lr_scheduler_factor = getattr(configs, 'lr_scheduler_factor', 0.5)
        lr_scheduler_patience = getattr(configs, 'lr_scheduler_patience', 3)
        lr_scheduler_min_lr = getattr(configs, 'lr_scheduler_min_lr', 1e-6)
        lr_scheduler_verbose = getattr(configs, 'lr_scheduler_verbose', True)
        
        if lr_scheduler_type == 'plateau':
            # 使用validation_loss作为监控指标（越小越好），mode='min'
            lr_scheduler = ReduceLROnPlateau(
                ppo.expert_optimizer, 
                mode='min', 
                factor=lr_scheduler_factor, 
                patience=lr_scheduler_patience,
                min_lr=lr_scheduler_min_lr,
                verbose=lr_scheduler_verbose
            )
            if is_rank_0:
                print(f"[LR_SCHEDULER] 启用Plateau学习率调度器: factor={lr_scheduler_factor}, patience={lr_scheduler_patience}, min_lr={lr_scheduler_min_lr}")
    
    # 外层循环：epoch循环
    for epoch in range(epochs):
        if is_rank_0:
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'='*60}\n")
        
        # 内层循环：遍历每个batch
        for batch_idx, batch in enumerate(data_loader):
            global_batch_idx = epoch * len(data_loader) + batch_idx
        start = time.time()
        
        # 创建环境（启用layer级别管理）
        env = Simulate_Env(
            configs.n_e * configs.n_g, 
            configs.n_g,
            num_moe_layers=num_moe_layers,
            enable_layer_placement=enable_layer_placement
        )
        # 数据格式：每个batch是一条数据 [train_step, n_e, n_g]
        # 如果没有batch维度，直接使用；如果有batch维度，取第一个
        data_batch_raw = batch.numpy()
        if len(data_batch_raw.shape) == 3:
            # [train_step, n_e, n_g] - 单条数据，无batch维度
            data_batch = data_batch_raw[np.newaxis, :, :, :]  # 添加batch维度 [1, train_step, n_e, n_g]
        elif len(data_batch_raw.shape) == 4:
            # [batch_size, train_step, n_e, n_g] - 有batch维度，只使用第一条
            data_batch = data_batch_raw[0:1, :, :, :]  # 只取第一条 [1, train_step, n_e, n_g]
        else:
            raise ValueError(f"Unexpected data shape: {data_batch_raw.shape}, expected [train_step, n_e, n_g] or [batch_size, train_step, n_e, n_g]")
        
        # 验证数据形状
        if len(data_batch.shape) != 4:
            raise ValueError(f"Expected data_batch shape [1, train_step, n_e, n_g], got {data_batch.shape}")
        if data_batch.shape[1] < configs.train_step:
            raise ValueError(f"data_batch train_step dimension ({data_batch.shape[1]}) is less than configs.train_step ({configs.train_step})")
        if data_batch.shape[2] != configs.n_e * configs.n_g:
            raise ValueError(f"data_batch expert dimension ({data_batch.shape[2]}) does not match n_e * n_g ({configs.n_e * configs.n_g})")
        if data_batch.shape[3] != configs.n_g:
            raise ValueError(f"data_batch GPU dimension ({data_batch.shape[3]}) does not match n_g ({configs.n_g})")
        
        # 初始化所有layer的初始放置方案p0（通过reset）
        # 使用第一个时间步的数据进行初始化
        expert_nodes_init, gpu_links_init, gpu_nodes_init, replica_map_init = env.reset(
            data_batch[0:1, 0, :, :], configs.simu_tokens, configs.expert_size,
            configs.token_size, configs.rnn_hidden_dim
        )
        
        # 创建memory用于存储轨迹数据
        memory = Memory(support_cross_iteration=False)
        
        # 记录action和rewards（跨所有迭代和layer）
        expert_log_prob = []
        gpu_log_prob = []
        env_rewards = []
        env_done = []
        values_expert_list = []
        values_gpu_list = []
        hidden_state = None
        
        # 迭代循环：每个batch进行多次迭代
        # 数据格式：[train_step, n_e, n_g]
        # 数据组织：每个时间步对应一次迭代的一个layer
        # 时间步 0 = 迭代 0 的 layer 0，时间步 1 = 迭代 0 的 layer 1，...
        # 时间步 12 = 迭代 1 的 layer 0，时间步 13 = 迭代 1 的 layer 1，...
        # 所以，对于迭代iteration和layer layer_id，数据索引为：state = iteration * num_moe_layers + layer_id
        # 如果train_step=700，num_moe_layers=12，则最多支持700/12≈58次迭代
        max_possible_iterations = data_batch.shape[1] // num_moe_layers
        num_iterations = min(configs.train_step, max_possible_iterations) if max_possible_iterations > 0 else 1
        
        for iteration in range(num_iterations):
            # 内层循环：依次处理所有layer（layer 0, 1, 2, ..., N-1）
            # 关键：同一迭代内，不同layer的放置方案互相独立
            for layer_id in range(num_moe_layers):
                # 1. 获取该layer的当前放置方案
                # 第一次迭代使用初始放置方案p0，后续迭代使用上一次迭代的放置方案
                if iteration == 0:
                    current_placement = env.get_layer_placement(0, layer_id)
                else:
                    # 使用上一次迭代的放置方案
                    current_placement = env.get_layer_placement(iteration - 1, layer_id)
                
                # 2. 计算数据索引
                # 数据组织：每个时间步对应一次迭代，每次迭代包含所有layer的数据
                # 对于迭代iteration和layer layer_id，数据索引为：iteration * num_moe_layers + layer_id
                # 但需要确保不超出train_step范围
                if layer_state_mapping == 'direct':
                    # 直接映射：迭代iteration的layer layer_id使用对应时间步的数据
                    # 如果数据是按迭代组织的，则：state = iteration
                    # 如果数据是按layer组织的，则：state = iteration * num_moe_layers + layer_id
                    # 根据数据收集逻辑，每次迭代的所有layer数据是连续收集的
                    # 所以：state = iteration * num_moe_layers + layer_id
                    state = iteration * num_moe_layers + layer_id
                    # 确保不超出范围
                    if state >= data_batch.shape[1]:
                        # 如果超出范围，使用取模循环
                        state = state % data_batch.shape[1]
                elif layer_state_mapping == 'random':
                    # 随机映射：增加数据多样性
                    np.random.seed((batch_idx * num_iterations * num_moe_layers + iteration * num_moe_layers + layer_id) % (2**31))
                    state = np.random.randint(0, data_batch.shape[1])
                else:
                    # 默认使用direct映射
                    state = iteration * num_moe_layers + layer_id
                    if state >= data_batch.shape[1]:
                        state = state % data_batch.shape[1]
                
                # 3. 获取该layer对应的数据（确保索引在有效范围内）
                assert state < data_batch.shape[1], f"State index {state} out of bounds for data_batch shape {data_batch.shape}"
                data_s = data_batch[0, state, :, :]  # [n_e, n_g] - 单条数据
                data_s = data_s[np.newaxis, :, :]  # [1, n_e, n_g] - 添加batch维度以兼容env接口
                
                # 下一个时间步的数据（用于step）
                data_new_idx = (state + 1) % data_batch.shape[1]  # 循环使用数据
                data_new = data_batch[0, data_new_idx, :, :]  # [n_e, n_g] - 单条数据
                data_new = data_new[np.newaxis, :, :]  # [1, n_e, n_g] - 添加batch维度以兼容env接口
            
                # 4. 基于当前layer的放置方案准备状态
                if enable_layer_placement:
                    expert_nodes, gpu_links, gpu_nodes = env.prepare_state_for_layer(
                        layer_id, current_placement, data_s
                    )
                else:
                    # 未启用layer级别管理：使用全局状态
                    if iteration == 0:
                        expert_nodes = expert_nodes_init
                        gpu_nodes = gpu_nodes_init
                        gpu_links = gpu_links_init
                    else:
                        # 后续迭代使用上一次迭代的状态
                        expert_nodes = expert_nodes_init
                        gpu_nodes = gpu_nodes_init
                        gpu_links = gpu_links_init
                
                # 5. 确保device设置正确
                if device.type == "cuda":
                    torch.cuda.set_device(device.index)
                
                # 6. 转换为tensor并移动到device
                env_expert_nodes = torch.from_numpy(expert_nodes).to(device=device, dtype=torch.float32).requires_grad_(False)
                gpu_nodes_tensor = torch.from_numpy(gpu_nodes).to(device=device, dtype=torch.float32)
                
                # 7. 提取GPU load summary
                if gpu_nodes_tensor.shape[2] >= 9:
                    gpu_load_summary = gpu_nodes_tensor[:, :, [0, 1, 2, 8]].mean(dim=1)
                else:
                    gpu_load_summary = gpu_nodes_tensor[:, :, [0, 1, 2]].mean(dim=1)
                    if gpu_load_summary.shape[1] < 4:
                        padding = torch.zeros(gpu_load_summary.shape[0], 4 - gpu_load_summary.shape[1], 
                                             device=gpu_load_summary.device)
                        gpu_load_summary = torch.cat([gpu_load_summary, padding], dim=1)
                
                # 8. 确保hidden_state在正确的device上
                if hidden_state is not None:
                    if isinstance(hidden_state, tuple):
                        hidden_state = (hidden_state[0].to(device=device), hidden_state[1].to(device=device))
                    else:
                        hidden_state = hidden_state.to(device=device)
                
                # 9. Expert策略选择action
                expert_prob, expert_index, ep_prob, hidden_state, rnn_output = ppo.old_expert_policy(
                    ep_nodes=env_expert_nodes,
                    gpu_load_summary=gpu_load_summary,
                    hidden_state=hidden_state,
                    old_policy=True
                )
                
                # 10. 提取expert confidence
                expert_confidence = torch.gather(ep_prob, 1, expert_index.unsqueeze(1))
                hidden_one = rnn_output.clone().detach().to(device=device).requires_grad_(False)
                del rnn_output
                
                # 11. 计算update_nodes和update_links
                global_n_e = configs.n_e * configs.n_g
                update_nodes = update_gpu_nodes(
                    gpu_nodes, expert_index.cpu().numpy(), global_n_e, configs.n_g,
                    current_placement, data_s, hidden_one.cpu().numpy()
                )
                update_links = update_gpu_links(
                    gpu_links, expert_index.cpu().numpy(), global_n_e, configs.n_g,
                    current_placement, data_s, configs.token_size, configs.data_size, configs.expert_size
                )
                
                # 12. GPU策略选择action
                gpu_update_nodes = torch.from_numpy(update_nodes).to(device).requires_grad_(False)
                gpu_update_links = torch.from_numpy(update_links).to(device).requires_grad_(False)
                
                gpu_result = ppo.old_gpu_policy(
                    gp_nodes=gpu_update_nodes,
                    gp_links=gpu_update_links,
                    old_policy=True,
                    expert_confidence=expert_confidence
                )
                # 支持多GPU选择模式（返回4个值）或单GPU模式（返回3个值）
                if len(gpu_result) == 4:
                    gpu_prob, gpu_index, gp_prob, gpu_mask = gpu_result
                else:
                    gpu_prob, gpu_index, gp_prob = gpu_result
                    gpu_mask = None
                
                # 13. 执行step，更新layer的放置方案
                # CRITICAL FIX: gpu_index可能来自n_nodes（n_g*2），需要解码
                # 但env.step_layer内部会解码，所以这里直接传递原始值即可
                # 在判断是否创建副本时，需要使用解码后的值
                if enable_layer_placement:
                    new_placement = env.step_layer(
                        layer_id, expert_index.cpu().numpy(), gpu_index.cpu().numpy(),
                        data_new, current_placement, state=iteration, faster=True
                    )
                    # 保存该layer的放置方案（用于下一次迭代）
                    env.update_layer_placement(iteration, layer_id, new_placement)
                else:
                    # 未启用layer级别管理：使用全局step
                    expert_nodes, gpu_nodes, gpu_links, replica_map = env.step(
                        expert_index.cpu().numpy(),
                        gpu_index.cpu().numpy(),
                        data_new, iteration, faster=True
                    )
                    new_placement = replica_map
                
                # 14. 计算value predictions（用于GAE）
                # 每个layer只处理一条数据，batch_size固定为1
                actual_data_batch_size = 1
                
                with torch.no_grad():
                    # 计算value predictions
                    env_batch_size = env_expert_nodes.shape[0]
                    expert_features_mean = env_expert_nodes.mean(dim=1).clone()
                    expert_val_env_raw = ppo.expert_critic(expert_features_mean)
                    expert_val_env = expert_val_env_raw.clone().reshape(-1)
                    del expert_val_env_raw
                    
                    gpu_features_base = gpu_nodes_tensor[:, :, :configs.gpu_feature_dim].mean(dim=1).clone()
                    gpu_val_env_raw = ppo.gpu_critic(gpu_features_base)
                    gpu_val_env = gpu_val_env_raw.clone().reshape(-1)
                    del gpu_val_env_raw
                    
                    # 使用repeat处理维度匹配
                    if env_batch_size == 1:
                        expert_val_replicated = expert_val_env.repeat(actual_data_batch_size)
                        gpu_val_replicated = gpu_val_env.repeat(actual_data_batch_size)
                    elif env_batch_size == actual_data_batch_size:
                        expert_val_replicated = expert_val_env
                        gpu_val_replicated = gpu_val_env
                    else:
                        if actual_data_batch_size > env_batch_size:
                            expert_val_replicated = torch.cat([
                                expert_val_env,
                                expert_val_env[-1:].repeat(actual_data_batch_size - env_batch_size)
                            ])
                            gpu_val_replicated = torch.cat([
                                gpu_val_env,
                                gpu_val_env[-1:].repeat(actual_data_batch_size - env_batch_size)
                            ])
                        else:
                            expert_val_replicated = expert_val_env[:actual_data_batch_size]
                            gpu_val_replicated = gpu_val_env[:actual_data_batch_size]
                    
                    values_expert_list.append(expert_val_replicated.cpu().clone())
                    values_gpu_list.append(gpu_val_replicated.cpu().clone())
                
                # 15. 计算reward（基于latency和load balance）
                try:
                    from .agent_utils import calculate_reward, calcu_loadbalance, calculate_baseline_latency
                except ImportError:
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    import importlib.util
                    spec_agent = importlib.util.spec_from_file_location("fmoe.agent_utils", os.path.join(current_dir, "agent_utils.py"))
                    agent_utils = importlib.util.module_from_spec(spec_agent)
                    agent_utils.__package__ = 'fmoe'
                    agent_utils.__name__ = 'fmoe.agent_utils'
                    agent_utils.Params = sys.modules['fmoe.Params']
                    sys.modules['fmoe.agent_utils'] = agent_utils
                    spec_agent.loader.exec_module(agent_utils)
                    calculate_reward = agent_utils.calculate_reward
                    calcu_loadbalance = agent_utils.calcu_loadbalance
                    calculate_baseline_latency = agent_utils.calculate_baseline_latency
                
                # 计算reward（每个layer只处理一条数据）
                reward_list = []
                # 保存奖励组件用于分析
                reward_components_list = []  # 每个元素的格式: {'speedup': ..., 'load_balance': ..., 'communication': ..., 'replica': ..., 'total': ...}
                exp_per_gpu = env.number_of_experts // env.number_of_gpus
                
                # 提取当前layer的放置方案和状态
                current_replica_map = new_placement[0:1, :, :] if new_placement.shape[0] > 1 else new_placement
                current_gpu_nodes = gpu_nodes[0:1, :, :] if gpu_nodes.shape[0] > 1 else gpu_nodes
                current_gpu_links = gpu_links[0:1, :, :, :] if len(gpu_links.shape) > 3 else gpu_links[np.newaxis, :, :, :]
                current_data_new = data_new[0:1, :, :] if data_new.shape[0] > 1 else data_new
                
                # 计算RL策略的latency
                latency_rl = calculate_reward(
                    current_replica_map[0, :, :],
                    env.number_of_gpus,
                    env.number_of_experts,
                    configs.expert_size,
                    configs.token_size,
                    current_gpu_links[0, :, :, :],
                    current_gpu_nodes[0, :, :],
                        configs.simu_tokens
                    )
                
                # 计算baseline latency
                gpu_links_base = current_gpu_links[0, :, :, 0]
                latency_baseline = calculate_baseline_latency(
                current_data_new,
                env.number_of_gpus,
                env.number_of_experts,
                exp_per_gpu,
                configs.token_size,
                    configs.expert_size,
                    gpu_links_base
                )
                if isinstance(latency_baseline, np.ndarray):
                    latency_baseline = latency_baseline.item() if latency_baseline.size == 1 else latency_baseline[0]
                
                # 计算speedup reward
                if latency_rl > 1e-6:
                    speedup = latency_baseline / latency_rl
                else:
                    speedup = 1.0
                
                # 使用非线性reward函数增强小的speedup改进的信号强度
                speedup_reward_raw = speedup - 1.0
                if speedup_reward_raw > 0:
                    speedup_reward = np.log(1 + speedup_reward_raw * 10) * 5.0
                else:
                    speedup_reward = speedup_reward_raw * 15.0
                speedup_reward = np.clip(speedup_reward, -5.0, 10.0)
                
                # 计算load balance reward
                load_balance_raw = calcu_loadbalance(
                    current_gpu_nodes[0, :, :],
                    env.number_of_experts,
                    env.number_of_gpus
                )
                load_balance_reward_raw = (1.0 / (load_balance_raw + 1e-6)) - 1.0
                load_balance_reward = np.clip(load_balance_reward_raw, -1.0, 0.0)
                
                # 计算communication reduction reward
                baseline_comm_total = 0.0
                for gp in range(env.number_of_gpus):
                    gp_expert_range = slice(gp * exp_per_gpu, (gp + 1) * exp_per_gpu)
                    local_tokens = np.sum(current_data_new[0, gp_expert_range, gp])
                    remote_tokens = np.sum(current_data_new[0, gp_expert_range, :]) - local_tokens
                    baseline_comm_total += remote_tokens
                
                rl_comm_total = np.sum(current_gpu_nodes[0, :, 1])
                
                if baseline_comm_total > 1e-6:
                    comm_reduction_ratio = (baseline_comm_total - rl_comm_total) / baseline_comm_total
                    communication_reduction_reward = np.clip(comm_reduction_ratio * 2.0, -1.0, 1.0)
                else:
                    communication_reduction_reward = 0.0
                
                if communication_reduction_reward < -0.99:
                    communication_reduction_reward = -0.5
                
                # 计算replica penalty和奖励
                replica_map_2d = current_replica_map[0, :, :]
                n_e_global = env.number_of_experts
                n_g = env.number_of_gpus
                
                total_replicas = np.sum(replica_map_2d)
                ideal_replicas = n_e_global
                max_replicas_allowed = n_e_global * n_g
                target_replicas = ideal_replicas * 1.5
                
                if total_replicas < ideal_replicas:
                    replica_creation_reward = (total_replicas / ideal_replicas) * 3.0
                elif total_replicas <= target_replicas:
                    replica_creation_reward = 1.5 - (total_replicas - ideal_replicas) / (target_replicas - ideal_replicas + 1e-6) * 0.5
                else:
                    excess_ratio_soft = (total_replicas - target_replicas) / (max_replicas_allowed - target_replicas + 1e-6)
                    replica_creation_reward = -0.5 * np.sqrt(np.clip(excess_ratio_soft, 0, 1))
                
                excess_replicas = max(0.0, total_replicas - target_replicas)
                excess_ratio = excess_replicas / (max_replicas_allowed - target_replicas + 1e-6)
                total_penalty = -np.sqrt(np.clip(excess_ratio, 0, 1))
                
                replicas_per_gpu = np.sum(replica_map_2d, axis=0)
                experts_per_gpu_avg = n_e_global // n_g
                max_replicas_per_gpu = experts_per_gpu_avg * 2.0
                gpu_violations = np.maximum(0, replicas_per_gpu - max_replicas_per_gpu)
                gpu_violation_ratio = np.sum(gpu_violations) / (n_g * max_replicas_per_gpu + 1e-6)
                gpu_penalty = -np.sqrt(np.clip(gpu_violation_ratio, 0, 1))
                
                replica_penalty_base = total_penalty * 0.6 + gpu_penalty * 0.4
                replica_penalty = replica_penalty_base - replica_creation_reward
                replica_penalty = np.clip(replica_penalty, -3.0, 0.0)
                
                # 先判断是否创建副本（需要在load_matching_reward计算之前）
                expert_idx = int(expert_index.cpu().item())
                # CRITICAL FIX: gpu_index可能来自n_nodes（n_g*2），需要解码为实际GPU索引
                gpu_idx_raw = int(gpu_index.cpu().item())
                n_g = configs.n_g
                gpu_idx = gpu_idx_raw % n_g  # 解码：取模得到实际GPU索引
                replica_created = 0  # 0=未创建，1=创建，-1=删除
                if current_placement is not None and new_placement is not None:
                    # 确保gpu_idx在有效范围内
                    if 0 <= gpu_idx < current_placement.shape[2]:
                        had_replica_before = current_placement[0, expert_idx, gpu_idx] > 0
                        has_replica_after = new_placement[0, expert_idx, gpu_idx] > 0
                    else:
                        # 如果gpu_idx超出范围，跳过判断（可能是无效的action）
                        had_replica_before = False
                        has_replica_after = False
                    if not had_replica_before and has_replica_after:
                        replica_created = 1  # 创建副本
                    elif had_replica_before and not has_replica_after:
                        replica_created = -1  # 删除副本
                    # else: 0 (无变化)
                
                # STRATEGY FIX: 简化reward shaping - 直接鼓励高负载专家创建副本，低负载专家删除副本
                # 策略：计算被选择专家的负载排名，根据排名和副本操作给予奖励
                load_matching_reward = 0.0
                if current_placement is not None and new_placement is not None:
                    # 计算所有专家的负载并排序
                    expert_loads = current_data_new[0, :, :].sum(axis=1)  # [n_e] 每个专家的总负载
                    # 计算被选择专家的负载排名（1=最高负载，n_e=最低负载）
                    sorted_indices = np.argsort(expert_loads)[::-1]  # 从高到低排序
                    expert_rank = np.where(sorted_indices == expert_idx)[0]
                    if len(expert_rank) > 0:
                        expert_rank = expert_rank[0] + 1  # 排名从1开始（1=最高负载）
                    else:
                        expert_rank = len(expert_loads)  # 如果找不到，设为最低排名
                    
                    # 归一化排名到[0, 1]：排名越小（负载越高），值越大
                    n_e_total = len(expert_loads)
                    rank_normalized = 1.0 - (expert_rank - 1) / (n_e_total - 1 + 1e-8)  # [0, 1]，1表示最高负载
                    
                    # 简单有效的奖励规则（增强版）：
                    # 1. 创建副本：高负载专家（rank_normalized > 0.5）给予奖励，低负载专家给予惩罚
                    # 2. 删除副本：低负载专家（rank_normalized < 0.5）给予奖励，高负载专家给予惩罚
                    if replica_created == 1:  # 创建副本
                        # 高负载专家创建副本：rank_normalized越大，奖励越大
                        # 使用非线性函数增强信号：高负载专家（rank_normalized>0.7）给予更大奖励
                        if rank_normalized > 0.7:  # 前30%高负载专家
                            load_matching_reward = 3.0  # 固定大奖励
                        elif rank_normalized > 0.5:  # 中等负载专家
                            load_matching_reward = rank_normalized * 2.0  # 线性奖励
                        else:  # 低负载专家创建副本：不鼓励
                            load_matching_reward = -1.0  # 惩罚
                    elif replica_created == -1:  # 删除副本
                        # 低负载专家删除副本：(1 - rank_normalized)越大，奖励越大
                        # 使用非线性函数增强信号：低负载专家（rank_normalized<0.3）给予更大奖励
                        if rank_normalized < 0.3:  # 后30%低负载专家
                            load_matching_reward = 3.0  # 固定大奖励
                        elif rank_normalized < 0.5:  # 中等负载专家
                            load_matching_reward = (1.0 - rank_normalized) * 2.0  # 线性奖励
                        else:  # 高负载专家删除副本：不鼓励
                            load_matching_reward = -1.0  # 惩罚
                    # replica_created == 0: 无变化，load_matching_reward = 0.0
                
                # 组合reward（添加load_matching_reward）
                beta_load_matching = getattr(configs, 'beta_load_matching', 2.0)  # 负载匹配权重
                reward = (
                    configs.beta_speedup * speedup_reward +
                    configs.beta_balance * load_balance_reward +
                    configs.beta_reducecom * communication_reduction_reward +
                    configs.beta_replicas * replica_penalty +
                    beta_load_matching * load_matching_reward
                )
                
                reward_shaping = load_matching_reward
                
                # 检查NaN和Inf值
                if not np.isfinite(reward):
                    reward = -1.0
                    try:
                        if is_rank_0 and batch_idx % 10 == 0 and iteration == 0 and layer_id == 0:
                            print(f"[WARNING] Invalid reward: speedup={speedup}, latency_rl={latency_rl:.6f}, latency_baseline={latency_baseline:.6f}")
                    except NameError:
                        pass
                
                # STABILITY FIX: Further clip reward to improve training stability
                # Reduced range from [-10.0, 50.0] to [-5.0, 20.0] to prevent extreme values and reward spikes
                reward = np.clip(reward, -5.0, 20.0)
                reward_list.append(reward)
                
                # 计算专家负载比例（归一化后的负载分布）
                expert_loads = current_data_new[0, :, :].sum(axis=1)  # [n_e] 每个专家的总负载
                total_load = expert_loads.sum()
                expert_load_ratio = expert_loads / (total_load + 1e-8)  # [n_e] 归一化后的负载比例
                
                # 保存奖励组件
                reward_components_list.append({
                    'speedup': speedup_reward,
                    'load_balance': load_balance_reward,
                    'communication': communication_reduction_reward,
                    'replica': replica_penalty,
                    'load_matching': load_matching_reward,  # 新增：负载匹配reward
                    'total': reward,
                    'speedup_raw': speedup,
                    'latency_rl': latency_rl,
                    'latency_baseline': latency_baseline,
                    'load_balance_raw': load_balance_raw,
                    'reward_shaping': reward_shaping,
                    'routing_data': current_data_new[0, :, :].tolist(),
                    'replica_map': current_replica_map[0, :, :].tolist(),
                    'expert_index': expert_idx,  # 选择的expert索引
                    'gpu_index': gpu_idx,  # 选择的GPU索引
                    'replica_created': replica_created,  # 是否创建副本
                    'expert_load_ratio': expert_load_ratio.tolist(),  # 专家负载比例
                    'layer_id': layer_id,
                    'iteration': iteration
                })
                
                # 转换为numpy数组
                reward = np.array(reward_list) if len(reward_list) > 0 else np.array([0.0])
                
                # EMA平滑reward
                reward_mean_batch = np.mean(reward)
                if reward_ema_count == 0:
                    reward_ema = reward_mean_batch
                else:
                    reward_ema = reward_ema_alpha * reward_ema + (1 - reward_ema_alpha) * reward_mean_batch
                
                reward_centered = reward - reward_mean_batch + reward_ema
                reward = reward_centered
                reward_ema_count += 1
                
                # 设置done标志（最后一个迭代的最后一个layer设置为done=1）
                is_last_iteration = (iteration >= num_iterations - 1)
                is_last_layer = (layer_id >= num_moe_layers - 1)
                done = np.array([1 if (is_last_iteration and is_last_layer) else 0])
                
                # 存储到memory
                memory.expert_selection.append(expert_index.cpu().clone().numpy())
                memory.gpu_selection.append(gpu_index.cpu().clone().numpy())
                memory.expert_node_fea.append(expert_nodes.copy())
                memory.gpu_node_fea.append(gpu_nodes.copy())
                memory.gpu_link_fea.append(gpu_links.copy())
                memory.data.append(data_s.copy())
                memory.exp_gpu_history.append(new_placement.copy())
                expert_log_prob.append(expert_prob)
                gpu_log_prob.append(gpu_prob)
                env_rewards.append(reward.copy())
                env_done.append(done.copy())
                
                # 保存奖励组件
                if not hasattr(env, '_batch_reward_components'):
                    env._batch_reward_components = []
                env._batch_reward_components.append(reward_components_list)
                
                # RECORDING FIX: 在每个迭代的最后一个layer结束后，记录该迭代的策略
                if layer_id == num_moe_layers - 1:  # 最后一个layer，表示该迭代完成
                    # 收集该迭代所有layer的奖励组件（最后num_moe_layers个）
                    iteration_reward_components = []
                    if hasattr(env, '_batch_reward_components') and len(env._batch_reward_components) >= num_moe_layers:
                        # 获取该迭代的所有layer组件（最后num_moe_layers个）
                        for layer_components in env._batch_reward_components[-num_moe_layers:]:
                            if layer_components:
                                iteration_reward_components.extend(layer_components)
                    
                    # 记录该迭代的策略到CSV
                    if is_rank_0 and metrics_file and len(iteration_reward_components) > 0:
                        # 计算该迭代的统计信息
                        iteration_speedup_vals = [c.get('speedup_raw', 1.0) for c in iteration_reward_components]
                        iteration_latency_rl_vals = [c.get('latency_rl', 0.0) for c in iteration_reward_components]
                        iteration_latency_baseline_vals = [c.get('latency_baseline', 0.0) for c in iteration_reward_components]
                        iteration_reward_vals = [c.get('total', 0.0) for c in iteration_reward_components]
                        
                        iteration_actual_speedup = 1.0
                        if len(iteration_latency_baseline_vals) > 0 and np.mean(iteration_latency_baseline_vals) > 1e-6:
                            iteration_actual_speedup = np.mean(iteration_latency_baseline_vals) / np.mean(iteration_latency_rl_vals)
                        
                        # 按layer_id分组统计每个layer的延迟和策略信息
                        layer_latency_rl = {}
                        layer_latency_baseline = {}
                        layer_speedup = {}
                        layer_expert_selected = {}
                        layer_gpu_selected = {}
                        layer_replica_created = {}
                        layer_expert_load_ratio = {}
                        
                        for comp in iteration_reward_components:
                            layer_id_comp = comp.get('layer_id', 0)
                            if 'latency_rl' in comp:
                                layer_latency_rl[layer_id_comp] = comp['latency_rl']
                            if 'latency_baseline' in comp:
                                layer_latency_baseline[layer_id_comp] = comp['latency_baseline']
                            if 'speedup_raw' in comp:
                                layer_speedup[layer_id_comp] = comp['speedup_raw']
                            if 'expert_index' in comp:
                                layer_expert_selected[layer_id_comp] = comp['expert_index']
                            if 'gpu_index' in comp:
                                layer_gpu_selected[layer_id_comp] = comp['gpu_index']
                            if 'replica_created' in comp:
                                layer_replica_created[layer_id_comp] = comp['replica_created']
                            if 'expert_load_ratio' in comp and 'expert_index' in comp:
                                # 计算被选择专家的负载排名（1=负载最高，2=负载第二高，...）
                                expert_load_ratio = np.array(comp['expert_load_ratio'])
                                expert_selected = comp['expert_index']
                                sorted_indices = np.argsort(expert_load_ratio)[::-1]  # 从高到低排序的专家索引
                                expert_rank = np.where(sorted_indices == expert_selected)[0]
                                if len(expert_rank) > 0:
                                    layer_expert_load_ratio[layer_id_comp] = int(expert_rank[0]) + 1  # 排名从1开始
                                else:
                                    layer_expert_load_ratio[layer_id_comp] = -1  # 未找到，可能是无效索引
                        
                        # 立即写入CSV（每个迭代都写入）
                        try:
                            import csv
                            row_data = [
                                global_batch_idx + 1,  # batch_idx
                                iteration + 1,  # iteration_idx
                                expert_loss if iteration == num_iterations - 1 else 0.0,  # 只在最后一个迭代记录loss
                                gpu_loss if iteration == num_iterations - 1 else 0.0,  # 只在最后一个迭代记录loss
                                np.mean(iteration_reward_vals) if len(iteration_reward_vals) > 0 else 0.0,  # reward_mean
                                np.mean(iteration_speedup_vals) if len(iteration_speedup_vals) > 0 else 1.0,  # speedup_raw
                                iteration_actual_speedup if iteration_actual_speedup > 0 else 1.0,  # actual_speedup
                                np.mean(iteration_latency_rl_vals) if len(iteration_latency_rl_vals) > 0 else 0.0  # latency_rl
                            ]
                            # 按layer分组添加数据
                            for layer_id_metric in range(num_moe_layers):
                                row_data.append(layer_latency_rl.get(layer_id_metric, 0.0))
                                row_data.append(layer_latency_baseline.get(layer_id_metric, 0.0))
                                row_data.append(layer_speedup.get(layer_id_metric, 1.0))
                                row_data.append(layer_expert_load_ratio.get(layer_id_metric, -1))
                                row_data.append(layer_expert_selected.get(layer_id_metric, -1))
                                row_data.append(layer_gpu_selected.get(layer_id_metric, -1))
                                row_data.append(layer_replica_created.get(layer_id_metric, 0))
                            
                            with open(metrics_file, 'a', newline='') as f:
                                writer = csv.writer(f)
                                writer.writerow(row_data)
                        except Exception as e:
                            if is_rank_0:
                                print(f"[WARNING] Failed to write iteration metrics: {e}")
                
                # 清理内存
                del env_expert_nodes, gpu_update_nodes, gpu_update_links
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        
        # 整理memory数据（用于PPO update）
        memory.expert_logprobs.append(expert_log_prob)
        memory.gpu_logprobs.append(gpu_log_prob)
        
        # 转换为tensor并组织为PPO update期望的格式
        # 每个layer只有一条数据，所以actual_data_batch_size=1
        if len(env_rewards) > 0:
            env_rewards_array = np.array(env_rewards)  # [num_layers, 1] - 每个layer一条数据
            env_rewards_tensor = torch.from_numpy(env_rewards_array).float().to(device=device)
            env_rewards_tensor = env_rewards_tensor.permute(1, 0)  # [1, num_layers] - 转置为[batch_size, num_layers]
            memory.env_rewards.append(env_rewards_tensor)
        else:
            # 每个layer只有一条数据，batch_size=1
            memory.env_rewards.append(torch.zeros((1, num_moe_layers), dtype=torch.float32, device=device))
        
        if len(env_done) > 0:
            env_done_array = np.array(env_done)  # [num_layers, 1] - 每个layer一条数据
            env_done_tensor = torch.from_numpy(env_done_array).float().to(device=device)
            env_done_tensor = env_done_tensor.permute(1, 0)  # [1, num_layers] - 转置为[batch_size, num_layers]
            memory.env_done.append(env_done_tensor)
        else:
            # 每个layer只有一条数据，batch_size=1
            memory.env_done.append(torch.zeros((1, num_moe_layers), dtype=torch.float32, device=device))
        
        if len(values_expert_list) > 0:
            memory.values_expert.append(torch.stack(values_expert_list, dim=1))
            memory.values_gpu.append(torch.stack(values_gpu_list, dim=1))
        else:
            memory.values_expert.append(torch.zeros((data_batch.shape[0], num_moe_layers), dtype=torch.float32, device=device))
            memory.values_gpu.append(torch.zeros((data_batch.shape[0], num_moe_layers), dtype=torch.float32, device=device))
        
        # 更新策略
        expert_loss, gpu_loss, monitoring_metrics = ppo.update(memory, batch_idx)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        
        expert_losses.append(expert_loss)
        gpu_losses.append(gpu_loss)
        
        # ========== RL核心训练指标统计和输出 ==========
        # 计算奖励统计
        reward_stats = {}
        reward_components_all = []  # 聚合所有layer的奖励组件
        if len(env_rewards) > 0:
            all_rewards = np.concatenate([r.flatten() if isinstance(r, np.ndarray) else [r] for r in env_rewards])
            reward_stats = {
                'mean': float(np.mean(all_rewards)),
                'std': float(np.std(all_rewards)),
                'min': float(np.min(all_rewards)),
                'max': float(np.max(all_rewards)),
                'median': float(np.median(all_rewards))
            }
        
        # 聚合奖励组件（从env中获取，如果有的话）
        if hasattr(env, '_batch_reward_components') and len(env._batch_reward_components) > 0:
            for layer_components in env._batch_reward_components:
                if layer_components:  # 确保不是空列表
                    reward_components_all.extend(layer_components)
        
        # 计算延迟和性能统计（从env中获取，如果有的话）
        latency_stats = {}
        if hasattr(env, 'current_token') and len(env_rewards) > 0:
            try:
                # 尝试提取延迟相关信息
                if hasattr(env, 'gpu_nodes'):
                    gpu_loads = env.gpu_nodes[:, :, 0].flatten()  # 计算负载
                    latency_stats['gpu_load_mean'] = float(np.mean(gpu_loads))
                    latency_stats['gpu_load_std'] = float(np.std(gpu_loads))
            except:
                pass
        
        # 打印RL核心训练指标（每个batch）
        if is_rank_0:
            print(f"\n{'='*80}")
            print(f"Batch {batch_idx + 1}/{len(data_loader)} - RL训练核心指标")
            print(f"{'='*80}")
            
            # 1. 损失信息
            print(f"📊 损失 (Losses):")
            print(f"   Expert策略损失: {expert_loss:.6f}")
            print(f"   GPU策略损失: {gpu_loss:.6f}")
            if len(expert_losses) > 1:
                expert_loss_avg = np.mean(expert_losses[-min(7, len(expert_losses)):])
                gpu_loss_avg = np.mean(gpu_losses[-min(7, len(gpu_losses)):])
                print(f"   Expert损失(近7批平均): {expert_loss_avg:.6f}")
                print(f"   GPU损失(近7批平均): {gpu_loss_avg:.6f}")
            
            # 2. 奖励统计
            if reward_stats:
                print(f"\n🎯 奖励统计 (Reward Statistics):")
                print(f"   平均奖励: {reward_stats['mean']:.6f} ± {reward_stats['std']:.6f}")
                print(f"   奖励范围: [{reward_stats['min']:.6f}, {reward_stats['max']:.6f}]")
                print(f"   奖励中位数: {reward_stats['median']:.6f}")
            
            # 2.1. 奖励组件统计（如果可用）
            speedup_vals = []
            load_balance_vals = []
            comm_vals = []
            replica_vals = []
            speedup_raw_vals = []
            latency_rl_vals = []
            latency_baseline_vals = []
            actual_speedup = 1.0
            
            if reward_components_all and len(reward_components_all) > 0:
                print(f"\n🎯 奖励组件分解 (Reward Components Breakdown):")
                speedup_vals = [c['speedup'] for c in reward_components_all]
                load_balance_vals = [c['load_balance'] for c in reward_components_all]
                comm_vals = [c['communication'] for c in reward_components_all]
                replica_vals = [c['replica'] for c in reward_components_all]
                speedup_raw_vals = [c.get('speedup_raw', 1.0) for c in reward_components_all]
                
                print(f"   Speedup奖励: {np.mean(speedup_vals):.6f} ± {np.std(speedup_vals):.6f} (实际speedup: {np.mean(speedup_raw_vals):.4f}x)")
                print(f"   负载均衡奖励: {np.mean(load_balance_vals):.6f} ± {np.std(load_balance_vals):.6f}")
                print(f"   通信减少奖励: {np.mean(comm_vals):.6f} ± {np.std(comm_vals):.6f}")
                print(f"   副本惩罚: {np.mean(replica_vals):.6f} ± {np.std(replica_vals):.6f}")
                
                # 显示延迟信息（如果有）
                if 'latency_rl' in reward_components_all[0] and 'latency_baseline' in reward_components_all[0]:
                    latency_rl_vals = [c['latency_rl'] for c in reward_components_all]
                    latency_baseline_vals = [c['latency_baseline'] for c in reward_components_all]
                    print(f"\n   ⚡ 延迟信息 (Latency Info):")
                    print(f"     RL策略延迟: {np.mean(latency_rl_vals):.6f} ± {np.std(latency_rl_vals):.6f}")
                    print(f"     Baseline延迟: {np.mean(latency_baseline_vals):.6f} ± {np.std(latency_baseline_vals):.6f}")
                    if len(latency_baseline_vals) > 0 and np.mean(latency_baseline_vals) > 1e-6:
                        actual_speedup = np.mean(latency_baseline_vals) / np.mean(latency_rl_vals)
                        print(f"     实际加速比: {actual_speedup:.4f}x")
                
                # 清理用于下一batch
                if hasattr(env, '_batch_reward_components'):
                    env._batch_reward_components = []
            
            # RECORDING FIX: 移除batch级别的记录逻辑，因为现在每个迭代都会记录
            # 旧的batch级别记录已移动到迭代循环内（每个迭代的最后一个layer结束后）
            # 这里只保留用于打印的统计信息
            if False:  # 禁用旧的batch级别记录
                if is_rank_0 and metrics_file:
                    pass  # 已移动到迭代循环内
                    # 按layer_id分组（每个layer只有一条数据）
                    layer_latency_rl = {}
                    layer_latency_baseline = {}
                    layer_speedup = {}
                    layer_expert_selected = {}
                    layer_gpu_selected = {}
                    layer_replica_created = {}
                    layer_expert_load_ratio = {}
                    
                    for comp in reward_components_all:
                        layer_id = comp.get('layer_id', 0)
                        # 每个layer只有一条数据，直接记录
                        if 'latency_rl' in comp:
                            layer_latency_rl[layer_id] = comp['latency_rl']
                        if 'latency_baseline' in comp:
                            layer_latency_baseline[layer_id] = comp['latency_baseline']
                        if 'speedup_raw' in comp:
                            layer_speedup[layer_id] = comp['speedup_raw']
                        if 'expert_index' in comp:
                            layer_expert_selected[layer_id] = comp['expert_index']
                        if 'gpu_index' in comp:
                            layer_gpu_selected[layer_id] = comp['gpu_index']
                        if 'replica_created' in comp:
                            layer_replica_created[layer_id] = comp['replica_created']
                        if 'expert_load_ratio' in comp and 'expert_index' in comp:
                            # 计算被选择专家的负载排名（1=负载最高，2=负载第二高，...）
                            expert_load_ratio = np.array(comp['expert_load_ratio'])
                            expert_selected = comp['expert_index']
                            # 使用argsort得到负载从高到低的排名（值越大，排名越小）
                            # argsort返回的是从小到大的索引，所以需要反转
                            sorted_indices = np.argsort(expert_load_ratio)[::-1]  # 从高到低排序的专家索引
                            # 找到被选择专家在排序后的位置（排名从1开始）
                            expert_rank = np.where(sorted_indices == expert_selected)[0]
                            if len(expert_rank) > 0:
                                layer_expert_load_ratio[layer_id] = int(expert_rank[0]) + 1  # 排名从1开始
                            else:
                                layer_expert_load_ratio[layer_id] = -1  # 未找到，可能是无效索引
                    
                    # 记录每个layer的延迟和策略信息（直接记录，不取平均）
                    for layer_id in range(num_moe_layers):
                        if layer_id in layer_latency_rl:
                            training_metrics[f'latency_rl_layer_{layer_id}'].append(layer_latency_rl[layer_id])
                        else:
                            training_metrics[f'latency_rl_layer_{layer_id}'].append(0.0)
                        
                        if layer_id in layer_latency_baseline:
                            training_metrics[f'latency_baseline_layer_{layer_id}'].append(layer_latency_baseline[layer_id])
                        else:
                            training_metrics[f'latency_baseline_layer_{layer_id}'].append(0.0)
                        
                        if layer_id in layer_speedup:
                            training_metrics[f'speedup_layer_{layer_id}'].append(layer_speedup[layer_id])
                        else:
                            training_metrics[f'speedup_layer_{layer_id}'].append(1.0)
                        
                        # 记录策略信息
                        if layer_id in layer_expert_selected:
                            training_metrics[f'expert_selected_layer_{layer_id}'].append(layer_expert_selected[layer_id])
                        else:
                            training_metrics[f'expert_selected_layer_{layer_id}'].append(-1)  # -1表示未选择
                        
                        if layer_id in layer_gpu_selected:
                            training_metrics[f'gpu_selected_layer_{layer_id}'].append(layer_gpu_selected[layer_id])
                        else:
                            training_metrics[f'gpu_selected_layer_{layer_id}'].append(-1)  # -1表示未选择
                        
                        if layer_id in layer_replica_created:
                            training_metrics[f'replica_created_layer_{layer_id}'].append(layer_replica_created[layer_id])
                        else:
                            training_metrics[f'replica_created_layer_{layer_id}'].append(0)  # 0表示无变化
                        
                        if layer_id in layer_expert_load_ratio:
                            training_metrics[f'expert_load_ratio_layer_{layer_id}'].append(layer_expert_load_ratio[layer_id])
                        else:
                            training_metrics[f'expert_load_ratio_layer_{layer_id}'].append(-1)  # -1表示无数据
                else:
                    # 如果没有数据，填充默认值
                    for layer_id in range(num_moe_layers):
                        training_metrics[f'latency_rl_layer_{layer_id}'].append(0.0)
                        training_metrics[f'latency_baseline_layer_{layer_id}'].append(0.0)
                        training_metrics[f'speedup_layer_{layer_id}'].append(1.0)
                        training_metrics[f'expert_selected_layer_{layer_id}'].append(-1)
                        training_metrics[f'gpu_selected_layer_{layer_id}'].append(-1)
                        training_metrics[f'replica_created_layer_{layer_id}'].append(0)
                        training_metrics[f'expert_load_ratio_layer_{layer_id}'].append(-1)
                
                try:
                    import csv
                    with open(metrics_file, 'a', newline='') as f:
                        writer = csv.writer(f)
                        # 构建完整的行数据（按照training_metrics字典的顺序）
                        # 基础指标
                        row_data = [
                            training_metrics['batch_idx'][-1],
                            training_metrics['expert_loss'][-1],
                            training_metrics['gpu_loss'][-1],
                            training_metrics['reward_mean'][-1],
                            training_metrics['speedup_raw'][-1],
                            training_metrics['actual_speedup'][-1],
                            training_metrics['latency_rl'][-1]
                        ]
                        # 按layer分组添加数据（每个layer的所有数据相邻）
                        for layer_id in range(num_moe_layers):
                            row_data.append(training_metrics[f'latency_rl_layer_{layer_id}'][-1])
                            row_data.append(training_metrics[f'latency_baseline_layer_{layer_id}'][-1])
                            row_data.append(training_metrics[f'speedup_layer_{layer_id}'][-1])
                            row_data.append(training_metrics[f'expert_load_ratio_layer_{layer_id}'][-1])
                            row_data.append(training_metrics[f'expert_selected_layer_{layer_id}'][-1])
                            row_data.append(training_metrics[f'gpu_selected_layer_{layer_id}'][-1])
                            row_data.append(training_metrics[f'replica_created_layer_{layer_id}'][-1])
                        writer.writerow(row_data)
                except Exception as e:
                    pass  # 忽略写入错误
            
            # 记录RL策略监控数据到JSONL文件（分离路由数据和replica_map）
            if is_rank_0 and rl_routing_file and rl_replica_file and reward_components_all:
                try:
                    import json
                    # 按layer_id分组聚合数据（分别处理路由数据和策略信息）
                    layer_routing_data = {}
                    layer_policy_data = {}  # 策略数据（expert和GPU选择）
                    for comp in reward_components_all:
                        layer_id = comp.get('layer_id', 0)
                        if layer_id not in layer_routing_data:
                            layer_routing_data[layer_id] = {
                                'routing_data_list': [],
                                'latency_rl_list': []
                            }
                            layer_policy_data[layer_id] = {
                                'expert_indices': [],
                                'gpu_indices': [],
                                'latency_rl_list': []
                            }
                        if 'routing_data' in comp:
                            layer_routing_data[layer_id]['routing_data_list'].append(comp['routing_data'])
                        if 'expert_index' in comp:
                            layer_policy_data[layer_id]['expert_indices'].append(comp['expert_index'])
                        if 'gpu_index' in comp:
                            layer_policy_data[layer_id]['gpu_indices'].append(comp['gpu_index'])
                        if 'latency_rl' in comp:
                            layer_routing_data[layer_id]['latency_rl_list'].append(comp['latency_rl'])
                            layer_policy_data[layer_id]['latency_rl_list'].append(comp['latency_rl'])
                    
                    # 计算路由数据的平均值
                    routing_summary = {}
                    for layer_id, data in layer_routing_data.items():
                        if data['routing_data_list']:
                            avg_routing = np.mean(data['routing_data_list'], axis=0).tolist()
                            avg_latency_rl = np.mean(data['latency_rl_list']) if data['latency_rl_list'] else 0.0
                            routing_summary[layer_id] = {
                                'avg_routing_data': avg_routing,  # [n_e, n_g] 平均路由分布
                                'avg_latency_rl': float(avg_latency_rl),
                                'sample_count': len(data['routing_data_list'])
                            }
                    
                    # 计算策略信息（只输出选择的expert和GPU，不输出完整的replica_map）
                    policy_summary = {}
                    for layer_id, data in layer_policy_data.items():
                        if data['expert_indices'] and data['gpu_indices']:
                            # 计算最常选择的expert和GPU（众数）
                            expert_indices = np.array(data['expert_indices'])
                            gpu_indices = np.array(data['gpu_indices'])
                            # 使用numpy的bincount计算众数（最常出现的值）
                            expert_mode = int(np.bincount(expert_indices).argmax())
                            gpu_mode = int(np.bincount(gpu_indices).argmax())
                            
                            avg_latency_rl = np.mean(data['latency_rl_list']) if data['latency_rl_list'] else 0.0
                            policy_summary[layer_id] = {
                                'expert_index': expert_mode,  # 最常选择的expert索引
                                'gpu_index': gpu_mode,  # 最常选择的GPU索引
                                'expert_indices': expert_indices.tolist(),  # 所有选择的expert索引列表
                                'gpu_indices': gpu_indices.tolist(),  # 所有选择的GPU索引列表
                                'avg_latency_rl': float(avg_latency_rl),
                                'sample_count': len(data['expert_indices'])
                            }
                    
                    # 写入路由数据文件（追加模式）
                    routing_record = {
                        'epoch': epoch + 1,
                        'batch_idx_in_epoch': batch_idx + 1,
                        'global_batch_idx': global_batch_idx + 1,
                        'rl_batch_size': configs.batch_size,
                        'total_samples_in_batch': len(reward_components_all),
                        'layers': routing_summary,
                        'batch_stats': {
                            'avg_latency_rl': float(np.mean(latency_rl_vals)) if len(latency_rl_vals) > 0 else 0.0,
                            'avg_latency_baseline': float(np.mean(latency_baseline_vals)) if len(latency_baseline_vals) > 0 else 0.0,
                            'avg_speedup': float(actual_speedup) if actual_speedup > 0 else 1.0
                        }
                    }
                    with open(rl_routing_file, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(routing_record, ensure_ascii=False) + '\n')
                    
                    # 写入策略文件（只输出RL策略：选择的expert和GPU，不输出完整的replica_map）
                    policy_record = {
                        'epoch': epoch + 1,
                        'batch_idx_in_epoch': batch_idx + 1,
                        'global_batch_idx': global_batch_idx + 1,
                        'rl_batch_size': configs.batch_size,
                        'total_samples_in_batch': len(reward_components_all),
                        'layers': policy_summary,  # 只包含策略信息（expert_index和gpu_index）
                        'batch_stats': {
                            'avg_latency_rl': float(np.mean(latency_rl_vals)) if len(latency_rl_vals) > 0 else 0.0,
                            'avg_latency_baseline': float(np.mean(latency_baseline_vals)) if len(latency_baseline_vals) > 0 else 0.0,
                            'avg_speedup': float(actual_speedup) if actual_speedup > 0 else 1.0
                        }
                    }
                    with open(rl_replica_file, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(policy_record, ensure_ascii=False) + '\n')
                except Exception as e:
                    pass  # 忽略写入错误
            
            # 3. PPO监控指标
            if monitoring_metrics is not None:
                print(f"\n📈 PPO监控指标 (PPO Monitoring Metrics):")
                print(f"   优势值 (Advantage):")
                print(f"     均值: {monitoring_metrics.get('advantage_mean', 0):.6f} ± {monitoring_metrics.get('advantage_std', 0):.6f}")
                
                print(f"   策略比率 (Policy Ratio):")
                print(f"     Expert: {monitoring_metrics.get('expert_ratio_mean', 0):.6f} ± {monitoring_metrics.get('expert_ratio_std', 0):.6f}")
                print(f"     GPU: {monitoring_metrics.get('gpu_ratio_mean', 0):.6f} ± {monitoring_metrics.get('gpu_ratio_std', 0):.6f}")
                
                print(f"   价值预测 (Value Predictions):")
                print(f"     均值: {monitoring_metrics.get('value_pred_mean', 0):.6f} ± {monitoring_metrics.get('value_pred_std', 0):.6f}")
                
                print(f"   回报 (Returns):")
                print(f"     均值: {monitoring_metrics.get('returns_mean', 0):.6f} ± {monitoring_metrics.get('returns_std', 0):.6f}")
                
                print(f"   Critic损失:")
                print(f"     Expert: {monitoring_metrics.get('expert_critic_loss', 0):.6f}")
                print(f"     GPU: {monitoring_metrics.get('gpu_critic_loss', 0):.6f}")
                
                print(f"   梯度范数 (Gradient Norms):")
                print(f"     Expert策略: {monitoring_metrics.get('expert_policy_grad_norm', 0):.6f}")
                print(f"     Expert Critic: {monitoring_metrics.get('expert_critic_grad_norm', 0):.6f}")
                print(f"     GPU策略: {monitoring_metrics.get('gpu_policy_grad_norm', 0):.6f}")
                print(f"     GPU Critic: {monitoring_metrics.get('gpu_critic_grad_norm', 0):.6f}")
            
            # 4. 性能统计
            cost = time.time() - start
            costs.append(cost)
            if len(costs) > 0:
                avg_time = np.mean(costs[-min(7, len(costs)):])
                print(f"\n⏱️  性能统计 (Performance):")
                print(f"   本批次耗时: {cost:.4f}s")
                print(f"   平均耗时(近7批): {avg_time:.4f}s")
                if batch_idx > 0:
                    estimated_remaining = (len(data_loader) - batch_idx - 1) * avg_time
                    print(f"   预计剩余时间: {estimated_remaining/60:.2f}分钟")
            
            # 5. GPU内存使用（如果可用）
            if device.type == "cuda":
                try:
                    torch.cuda.synchronize()
                    allocated = torch.cuda.memory_allocated(device.index) / 1024**3  # GB
                    reserved = torch.cuda.memory_reserved(device.index) / 1024**3   # GB
                    print(f"\n💾 GPU内存 (GPU Memory):")
                    print(f"   已分配: {allocated:.2f} GB")
                    print(f"   已保留: {reserved:.2f} GB")
                except:
                    pass
            
            print(f"{'='*80}\n")
        
        memory.clear_memory()
        del memory
        if device.type == "cuda":
            torch.cuda.empty_cache()
        
        cost = time.time() - start
        if 'cost' not in locals() or 'cost' not in dir():
            costs.append(cost)
    
        # 每N个batch保存模型和验证
        if (batch_idx + 1) % 7 == 0:
            end = time.time()
            times.append(end - start)
            start = end
            expert_mean_loss = np.mean(expert_losses[-7:]) if len(expert_losses) >= 7 else np.mean(expert_losses)
            gpu_mean_loss = np.mean(gpu_losses[-7:]) if len(gpu_losses) >= 7 else np.mean(gpu_losses)
            
            filename = "saved_network/" + (configs.result_path if configs.result_path else "default")
            if not os.path.isdir(filename):
                os.makedirs(filename)
            epoch_dir = os.path.join(filename, '%s_%s' % (100, batch_idx))
            if not os.path.exists(epoch_dir):
                os.makedirs(epoch_dir)
            expert_savePath = os.path.join(epoch_dir, 'policy_expert.pth')
            gpu_savePath = os.path.join(epoch_dir, 'policy_gpu.pth')
            
            torch.save({
                'model_state_dict': ppo.expert_policy.state_dict(),
                "optimizer_state_dict": ppo.expert_optimizer.state_dict()
            }, expert_savePath)
            torch.save({
                'model_state_dict': ppo.gpu_policy.state_dict(),
                "optimizer_state_dict": ppo.gpu_optimizer.state_dict()
            }, gpu_savePath)
            
            if is_rank_0:
                print(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx+1}/{len(data_loader)}, expert_loss: {expert_mean_loss:.4f}, gpu_loss: {gpu_mean_loss:.4f}, took: {times[-1]:.4f}s')
            
            # 保存最佳模型（基于训练loss）
            if expert_loss + gpu_loss < record:
                epoch_dir = os.path.join(filename, 'best_value100')
                if not os.path.exists(epoch_dir):
                    os.makedirs(epoch_dir)
                expert_savePath = os.path.join(epoch_dir, 'policy_expert.pth')
                gpu_savePath = os.path.join(epoch_dir, 'policy_gpu.pth')
                
                torch.save({
                    'model_state_dict': ppo.expert_policy.state_dict(),
                    "optimizer_state_dict": ppo.expert_optimizer.state_dict()
                }, expert_savePath)
                torch.save({
                    'model_state_dict': ppo.gpu_policy.state_dict(),
                    "optimizer_state_dict": ppo.gpu_optimizer.state_dict()
                }, gpu_savePath)
                record = expert_loss + gpu_loss
            
            # 学习率调度（如果启用）
            if enable_lr_scheduler and lr_scheduler is not None:
                # 使用训练loss作为监控指标
                current_loss = expert_loss + gpu_loss
                lr_scheduler.step(current_loss)
                current_lr = ppo.expert_optimizer.param_groups[0]['lr']
                if is_rank_0 and lr_scheduler_verbose:
                    print(f'[LR_SCHEDULER] Current learning rate: {current_lr:.2e}')
            
            # 每7个batch生成一次训练曲线图
            if is_rank_0 and metrics_file and (batch_idx + 1) % 7 == 0 and len(training_metrics['batch_idx']) > 1:
                try:
                    _plot_training_curves(training_metrics, metrics_file)
                except:
                    pass
    
    if is_rank_0:
        print(f"\n训练完成，总耗时: {sum(costs):.2f}秒")
        if metrics_file and len(training_metrics['batch_idx']) > 1:
            try:
                _plot_training_curves(training_metrics, metrics_file)
            except:
                pass


def _plot_training_curves(training_metrics, metrics_file):
    """绘制核心训练曲线（简化版）"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('RL训练核心指标', fontsize=14, fontweight='bold')
        batches = training_metrics['batch_idx']
        
        # 1. Loss曲线
        axes[0, 0].plot(batches, training_metrics['expert_loss'], 'b-', label='Expert Loss', linewidth=1.5)
        axes[0, 0].plot(batches, training_metrics['gpu_loss'], 'r-', label='GPU Loss', linewidth=1.5)
        axes[0, 0].set_xlabel('Batch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('策略损失')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Reward曲线
        axes[0, 1].plot(batches, training_metrics['reward_mean'], 'g-', label='平均Reward', linewidth=1.5)
        axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[0, 1].set_xlabel('Batch')
        axes[0, 1].set_ylabel('Reward')
        axes[0, 1].set_title('奖励')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Speedup曲线
        speedup = [x for x in training_metrics['actual_speedup'] if x > 0]
        speedup_batches = [batches[i] for i, x in enumerate(training_metrics['actual_speedup']) if x > 0]
        if speedup:
            axes[1, 0].plot(speedup_batches, speedup, 'orange', marker='o', markersize=3, label='Speedup', linewidth=1.5)
            axes[1, 0].axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='Baseline')
            axes[1, 0].set_xlabel('Batch')
            axes[1, 0].set_ylabel('Speedup (x)')
            axes[1, 0].set_title('实际加速比')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Speedup Raw
        speedup_raw = [x for x in training_metrics['speedup_raw'] if x > 0]
        if speedup_raw:
            axes[1, 1].plot(batches[:len(speedup_raw)], speedup_raw, 'purple', marker='s', markersize=3, label='Speedup Raw', linewidth=1.5)
            axes[1, 1].axhline(y=1.0, color='k', linestyle='--', alpha=0.5)
            axes[1, 1].set_xlabel('Batch')
            axes[1, 1].set_ylabel('Speedup Raw')
            axes[1, 1].set_title('原始Speedup')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(os.path.dirname(metrics_file), 'training_curves.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
    except:
        pass


if __name__ == '__main__':
    total1 = time.time()
    main(configs.max_epochs)
    total2 = time.time()
    
    try:
        import torch.distributed as dist
        is_rank_0_final = not dist.is_initialized() or dist.get_rank() == 0
    except:
        is_rank_0_final = True
    
    if is_rank_0_final:
        print(f"训练总时间: {total2 - total1:.2f}秒")
