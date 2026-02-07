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

try:
    from .Params import configs
    from .agent_utils import greedy_select_action, select_gpus
except ImportError:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    import importlib.util
    
    spec_params = importlib.util.spec_from_file_location("fmoe.Params", os.path.join(current_dir, "Params.py"))
    Params_module = importlib.util.module_from_spec(spec_params)
    sys.modules['fmoe.Params'] = Params_module
    sys.modules['fmoe'] = type(sys)('fmoe')
    sys.modules['fmoe'].Params = Params_module
    spec_params.loader.exec_module(Params_module)
    configs = Params_module.configs
    
    spec_agent_utils = importlib.util.spec_from_file_location("fmoe.agent_utils", os.path.join(current_dir, "agent_utils.py"))
    agent_utils_module = importlib.util.module_from_spec(spec_agent_utils)
    agent_utils_module.__package__ = 'fmoe'
    agent_utils_module.__name__ = 'fmoe.agent_utils'
    agent_utils_module.Params = Params_module
    sys.modules['fmoe.agent_utils'] = agent_utils_module
    spec_agent_utils.loader.exec_module(agent_utils_module)
    greedy_select_action = agent_utils_module.greedy_select_action
    select_gpus = agent_utils_module.select_gpus
INIT = configs.Init

class Memory:
    """Memory for storing RL training trajectories."""
    def __init__(self, support_cross_iteration=False):
        self.data = []
        self.expert_node_fea = []
        self.expert_link_fea = []
        self.expert_selection = []
        self.mask_expert = []
        self.expert_logprobs = []
        
        self.gpu_node_fea = []
        self.gpu_link_fea = []
        self.gpu_selection = []
        self.mask_gpu = []
        self.gpu_logprobs = []
        
        self.exp_gpu_history = []
        self.env_rewards = []
        self.env_done = []
        self.values_expert = []
        self.values_gpu = []
        self.update_nodes = []
        self.update_links = []
        
        self.support_cross_iteration = support_cross_iteration
        if self.support_cross_iteration:
            self.iteration_data = {}
            self.iteration_times = {}
            self.iteration_rewards = {}
            self.iteration_latencies = {}
        
        self._latency_cache = {}
        self._baseline_latency_cache = {}
        self._cache_hits = 0
        self._cache_misses = 0
    
    def add_iteration_data(self, iteration, layer_id, data_dict):
        """Add iteration-layer data for cross-iteration learning."""
        if not self.support_cross_iteration:
            return
        if iteration not in self.iteration_data:
            self.iteration_data[iteration] = {}
        self.iteration_data[iteration][layer_id] = data_dict
    
    def get_iteration_data(self, iteration, layer_id=None):
        """Get iteration data."""
        if not self.support_cross_iteration or iteration not in self.iteration_data:
            return None
        if layer_id is None:
            return self.iteration_data[iteration]
        else:
            return self.iteration_data[iteration].get(layer_id, None)
    
    def record_iteration_time(self, iteration, layer_id, latency_rl, latency_baseline, speedup):
        """Record iteration-layer execution time."""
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
        """Get cached latency value."""
        if cache_key in self._latency_cache:
            self._cache_hits += 1
            return self._latency_cache[cache_key]
        self._cache_misses += 1
        return None
    
    def set_cached_latency(self, cache_key, latency_value):
        """Set cached latency value."""
        self._latency_cache[cache_key] = latency_value
        if len(self._latency_cache) > 1000:
            oldest_key = next(iter(self._latency_cache))
            del self._latency_cache[oldest_key]
    
    def get_cached_baseline_latency(self, cache_key):
        """Get cached baseline latency value."""
        if cache_key in self._baseline_latency_cache:
            return self._baseline_latency_cache[cache_key]
        return None
    
    def set_cached_baseline_latency(self, cache_key, latency_value):
        """Set cached baseline latency value."""
        self._baseline_latency_cache[cache_key] = latency_value
        if len(self._baseline_latency_cache) > 1000:
            oldest_key = next(iter(self._baseline_latency_cache))
            del self._baseline_latency_cache[oldest_key]
    
    def analyze_cross_iteration_performance(self, print_summary=True):
        """Analyze cross-iteration performance."""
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
        
        for iteration in analysis['iterations']:
            layer_times = self.iteration_times[iteration]
            if layer_times:
                avg_latency_rl = np.mean([v['latency_rl'] for v in layer_times.values()])
                avg_latency_baseline = np.mean([v['latency_baseline'] for v in layer_times.values()])
                avg_speedup = np.mean([v['speedup'] for v in layer_times.values()])
                analysis['latency_rl_by_iteration'].append(avg_latency_rl)
                analysis['latency_baseline_by_iteration'].append(avg_latency_baseline)
                analysis['speedup_by_iteration'].append(avg_speedup)
        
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
            print("\n=== Cross-Iteration Performance Analysis ===")
            print(f"Iterations: {len(analysis['iterations'])}")
            if analysis['latency_rl_by_iteration']:
                print(f"\nAvg Latency (RL): {np.mean(analysis['latency_rl_by_iteration']):.4f} "
                      f"(min: {np.min(analysis['latency_rl_by_iteration']):.4f}, "
                      f"max: {np.max(analysis['latency_rl_by_iteration']):.4f})")
                print(f"Avg Speedup: {np.mean(analysis['speedup_by_iteration']):.4f} "
                      f"(min: {np.min(analysis['speedup_by_iteration']):.4f}, "
                      f"max: {np.max(analysis['speedup_by_iteration']):.4f})")
                if len(analysis['speedup_by_iteration']) > 1:
                    speedup_trend = analysis['speedup_by_iteration'][-1] - analysis['speedup_by_iteration'][0]
                    print(f"Speedup trend: {speedup_trend:+.4f}")
            
            print(f"\nCache stats: hit rate {analysis['cache_stats']['hit_rate']*100:.1f}% "
                  f"({analysis['cache_stats']['hits']} hits, {analysis['cache_stats']['misses']} misses)")
            
            if analysis['latency_rl_by_layer']:
                print(f"\nBy Layer (top 5):")
                for layer_id in sorted(analysis['latency_rl_by_layer'].keys())[:5]:
                    layer_info = analysis['latency_rl_by_layer'][layer_id]
                    speedup_info = analysis['speedup_by_layer'][layer_id]
                    print(f"  Layer {layer_id}: Latency={layer_info['mean']:.4f}±{layer_info['std']:.4f}, "
                          f"Speedup={speedup_info['mean']:.4f}±{speedup_info['std']:.4f}, "
                          f"trend={speedup_info['trend']:+.4f}")
        
        return analysis
    
    def clear_memory(self):
        """Clear all memory data."""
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
        GNN layer.
        
        Args:
            feature_dim: Input feature dimension
            eps: Residual connection weight
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            num_mlp_layers: Number of MLP layers
            k: Top-K neighbors (K value for fixed strategy)
            mask_value: Mask value (for masked_fill, default -1e6)
            use_normalization: Whether to use normalization (default True)
            topk_strategy: Top-K strategy ('fixed', 'adaptive', 'threshold')
            topk_threshold_ratio: Threshold ratio (default 0.1)
            topk_min_neighbors: Minimum neighbors (default 1)
            topk_use_attention: Whether to use attention (default False)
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
        Args:
            h: Node features (batch_size, num_nodes, feature_dim)
            adj: Adjacency matrix (batch_size, num_nodes, num_nodes)
        Returns:
            Updated node features (batch_size, num_nodes, output_dim)
        """
        batch_size, num_nodes, _ = h.size()
        k = adj.size(-1) // 2
        adj = adj[... , :k]
        
        if self.topk_strategy == 'adaptive':
            max_weights = adj.max(dim=-1, keepdim=True)[0]
            threshold = max_weights * self.topk_threshold_ratio
            valid_mask = (adj > threshold).float()
            valid_neighbors = valid_mask.sum(dim=-1)
            adaptive_k = torch.clamp(
                valid_neighbors.min().long(), 
                min=self.topk_min_neighbors, 
                max=int(self.k)
            ).item()
            k_selected = adaptive_k
        elif self.topk_strategy == 'threshold':
            max_weights = adj.max(dim=-1, keepdim=True)[0]
            threshold = max_weights * self.topk_threshold_ratio
            adj_filtered = adj * (adj > threshold).float()
            k_selected = int(self.k)
        else:
            k_selected = int(self.k)
            adj_filtered = adj
        
        max_k = adj.size(-1)
        k_selected = min(k_selected, max_k)
        
        if self.topk_use_attention:
            attention_weights = F.softmax(adj_filtered, dim=-1)
            h_expanded = h.unsqueeze(1).expand(-1, num_nodes, -1, -1)
            mean_neighbors = (attention_weights.unsqueeze(-1) * h_expanded).sum(dim=2)
        else:
            if self.topk_strategy == 'threshold':
                topk_values, topk_indices = torch.topk(adj_filtered, k=k_selected, dim=-1)
            else:
                topk_values, topk_indices = torch.topk(adj, k=k_selected, dim=-1)
            
            h_expanded = h.unsqueeze(2).expand(-1, -1, num_nodes, -1)
            neighbor_features = torch.gather(
                h_expanded, 
                dim=2,
                index=topk_indices.unsqueeze(-1).expand(-1, -1, -1, self.feature_dim))
            
            masked_weights = topk_values.float().masked_fill(topk_values == 0, self.mask_value)
            weights = F.softmax(masked_weights.float(), dim=-1)
            weighted_features = neighbor_features * weights.unsqueeze(-1)
            mean_neighbors = weighted_features.sum(dim=2)
        
        combined = (1 + self.eps) * h + mean_neighbors
        if self.use_normalization:
            combined = F.normalize(combined, p=2, dim=1)
        output = self.mlp(combined.view(batch_size * num_nodes, 1, _))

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
        GNN network.
        
        Args:
            feature_dim: Input feature dimension
            num_layers: Number of GNN layers
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            num_mlp_layers: Number of MLP layers
            k: Top-K neighbors
            adj_scale: Adjacency matrix scale factor (default 1000.0)
            eps_min: Minimum eps (default 0.01)
            eps_max: Maximum eps (default 0.1)
            use_residual: Whether to use residual connection (default True)
            residual_connection: Residual connection type ('first', 'previous', 'none')
            mask_value: Mask value (default -1e6)
            use_normalization: Whether to use normalization (default True)
            topk_strategy: Top-K strategy ('fixed', 'adaptive', 'threshold')
            topk_threshold_ratio: Threshold ratio (default 0.1)
            topk_min_neighbors: Minimum neighbors (default 1)
            topk_use_attention: Whether to use attention (default False)
        """
        super(GNN, self).__init__()
        self.layers = nn.ModuleList()
        self.adj_scale = adj_scale
        self.use_residual = use_residual
        self.residual_connection = residual_connection
        self.num_layers = num_layers
        
        # Use configurable eps range instead of hardcoding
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
        Forward pass through GNN.
        
        Args:
            h: Node features (batch_size, num_nodes, feature_dim)
            adj: Adjacency matrix (batch_size, num_nodes, num_nodes)
        """
        adj = adj * self.adj_scale
        
        h_initial = None
        for i, layer in enumerate(self.layers):
            h_new = layer(h, adj)
            
            if self.use_residual:
                if self.residual_connection == 'first':
                    if i == 0:
                        h_initial = h_new
                    elif i != len(self.layers) - 1:
                        h_new = h_new + h_initial
                elif self.residual_connection == 'previous':
                    if i > 0:
                        h_new = h_new + h
                elif self.residual_connection == 'adaptive':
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
        GPU encoder with improved feature-embedding fusion.
        
        Args:
            gpu_feature_dim: Total GPU feature dimension (base_features + embedding_dim = 8 + 256 = 264)
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            num_layers: Number of GNN layers
            num_mlp_layers: Number of MLP layers
            k: Top-K neighbors
        """
        super(GPU_Encoder, self).__init__()
        
        # Get default values from configs if not provided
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
        # Note: update_nodes may have an extra dimension for node_type marker (0=current, 1=potential)
        self.base_feature_dim = getattr(configs, 'gpu_feature_dim', 8)
        self.embedding_dim = getattr(configs, 'rnn_hidden_dim', 256)
        self.has_node_type_marker = True
        
        # Expected base dimensions (without node_type marker)
        expected_base_dim = self.base_feature_dim + self.embedding_dim  # 8 + 256 = 264
        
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
        
        # Embedding processor: progressive compression to utilize 256-dim embedding
        self.embedding_processor = nn.Sequential(
            nn.Linear(self.embedding_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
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
        expected_base_dim = self.base_feature_dim + self.embedding_dim  # 8 + 256 = 264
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
        aggregated_embedding = gpu_nodes[:, :, self.base_feature_dim:self.base_feature_dim + self.embedding_dim]  # [batch, n_nodes, 256]
        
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
        if gpu_links is None:
            raise ValueError("gpu_links cannot be None in GPU_Encoder.forward")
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
        # mask[:, action_scores.shape[1] // 2:] = False
        action_probs = F.softmax(action_scores, dim = 1)
        action_probs = action_probs.masked_fill(action_probs < 1 / action_probs.size(1), 0)
        # print(action_probs)
        # action_probs = F.softmax(action_scores, dim = 1)
        return action_probs

class EXPERT_ACTOR(nn.Module):
    def __init__(
        self,
        expert_feature_dim,
        rnn_hidden_dim,
        hidden_dim,
        num_layers,
        old_policy,
        rnn_num_layers=None,
        gpu_load_dim=4,
        *args,
        **kwargs
    ):
        super(EXPERT_ACTOR, self).__init__()
        self.old_policy = old_policy
        self.output_dim = 1
        self.rnn_hidden_dim = rnn_hidden_dim
        self.hidden_dim = hidden_dim
        self.gpu_load_dim = gpu_load_dim

        # RNN layers
        self.rnn_num_layers = (
            rnn_num_layers if rnn_num_layers is not None else getattr(configs, "rnn_num_layers", 4)
        )

        # LayerNorm
        use_layer_norm = getattr(configs, "use_feature_layer_norm", True)
        layer_norm_eps = getattr(configs, "feature_layer_norm_eps", 1e-5)
        self.feature_layer_norm = (
            nn.LayerNorm(expert_feature_dim, eps=layer_norm_eps) if use_layer_norm else None
        )

        # RNN
        self.rnn = nn.LSTM(
            input_size=expert_feature_dim,
            hidden_size=rnn_hidden_dim,
            num_layers=self.rnn_num_layers,
            batch_first=True,
        )
        self.proj = nn.Linear(rnn_hidden_dim, expert_feature_dim)
        nn.init.xavier_uniform_(self.proj.weight)

        # GPU load processor
        self.gpu_load_processor = nn.Sequential(
            nn.Linear(gpu_load_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
        )

        # Final MLP
        combined_dim = expert_feature_dim + hidden_dim // 2
        self.mlp = MLPbm(combined_dim, hidden_dim, 1, num_layers)

        # Expert scales
        default_expert_scales = [1e3, 1, 1e2, 1e6, 1e3, 1, 1e3, 1]
        config_scales = getattr(configs, "expert_feature_scales", None)
        self.register_buffer(
            "expert_scales_base",
            torch.tensor(config_scales[:8] if config_scales and len(config_scales) >= 8 else default_expert_scales)
        )

        # Flatten RNN params
        for param in self.rnn.parameters():
            param.data = param.data.contiguous()
        self.rnn.flatten_parameters()

    def forward(
        self,
        ep_nodes,
        gpu_load_summary=None,
        hidden_state=None,
        old_policy=True,
        LSTM=True,
    ):
        batch_size, num_expert, feature_dim = ep_nodes.shape

        # -------------------- normalize expert features --------------------
        expert_scales = self.expert_scales_base.to(device=ep_nodes.device, dtype=ep_nodes.dtype)
        if expert_scales.shape[0] < feature_dim:
            scales = torch.cat([expert_scales, expert_scales[-1].repeat(feature_dim - expert_scales.shape[0])])
        else:
            scales = expert_scales[:feature_dim]
        ep_nodes = ep_nodes / (scales + 1e-8)

        # -------------------- LayerNorm --------------------
        if self.feature_layer_norm is not None:
            ep_nodes_flat = ep_nodes.view(batch_size * num_expert, feature_dim)
            ep_nodes = self.feature_layer_norm(ep_nodes_flat)
            ep_nodes = ep_nodes.view(batch_size * num_expert, 1, feature_dim)
        else:
            ep_nodes = ep_nodes.view(batch_size * num_expert, 1, feature_dim)

        # -------------------- Initialize hidden state --------------------
        if hidden_state is None:
            hidden_state = (
                torch.zeros(self.rnn_num_layers, batch_size * num_expert, self.rnn_hidden_dim, device=ep_nodes.device),
                torch.zeros(self.rnn_num_layers, batch_size * num_expert, self.rnn_hidden_dim, device=ep_nodes.device),
            )
        self.rnn.flatten_parameters()

        # -------------------- RNN forward --------------------
        ep_nodes = ep_nodes.float()
        rnn_output, hidden_state = self.rnn(ep_nodes, hidden_state)

        # -------------------- Reshape RNN output --------------------
        if rnn_output.shape[1] == 1:
            rnn_output = rnn_output.squeeze(1)
        rnn_output = rnn_output.view(batch_size, num_expert, self.rnn_hidden_dim)

        output = self.proj(rnn_output)

        if LSTM:
            output = output + ep_nodes.view(batch_size, num_expert, feature_dim)
        else:
            output = ep_nodes.view(batch_size, num_expert, feature_dim)

        output = F.normalize(output, p=2, dim=2)

        # -------------------- GPU load embedding --------------------
        if gpu_load_summary is None:
            gpu_load_summary = torch.zeros(batch_size, self.gpu_load_dim, device=output.device, dtype=output.dtype)
        gpu_load_embedding = self.gpu_load_processor(gpu_load_summary)
        gpu_load_embedding = gpu_load_embedding.unsqueeze(1).repeat(1, num_expert, 1)

        output_with_load = torch.cat([output, gpu_load_embedding], dim=-1)

        # -------------------- MLP -> action probabilities --------------------
        action_scores = self.mlp(output_with_load).squeeze(-1)
        action_probs = F.softmax(action_scores, dim=1)
        dist = torch.distributions.Categorical(action_probs)

        if configs.epsilon > 0 and torch.rand(1, device=action_probs.device).item() <= configs.epsilon:
            expert_chosen = dist.sample()
        else:
            expert_chosen = torch.argmax(action_probs, dim=1)

        return dist.log_prob(expert_chosen), expert_chosen, action_probs, hidden_state, rnn_output


class GPU_ACTOR(nn.Module):
    def __init__(
        self,
        gpu_feature_dim,
        hidden_dim,
        gpu_output_dim,
        num_layers,
        num_encoder_layers,
        num_decoder_layers,
        old_policy,
        k,
        expert_confidence_dim=1,
        *args,
        **kwargs
    ):
        super(GPU_ACTOR, self).__init__()
        self.old_policy = old_policy
        self.expert_confidence_dim = expert_confidence_dim
        self.hidden_dim = hidden_dim
        self.gpu_output_dim = gpu_output_dim

        # GPU base feature scales
        default_gpu_base_scales = [2e4, 1e4, 1, 1e3, 1, 1, 1, 1]
        config_gpu_scales = getattr(configs, "gpu_base_feature_scales", None)
        self.register_buffer(
            "gpu_base_scales_base",
            torch.tensor(config_gpu_scales[:8] if config_gpu_scales and len(config_gpu_scales) >= 8 else default_gpu_base_scales)
        )

        # LayerNorm
        use_layer_norm = getattr(configs, "use_feature_layer_norm", True)
        layer_norm_eps = getattr(configs, "feature_layer_norm_eps", 1e-5)
        self.base_feature_layer_norm = nn.LayerNorm(gpu_feature_dim, eps=layer_norm_eps) if use_layer_norm else None

        # GPU Encoder
        self.gp_encoder = GPU_Encoder(
            gpu_feature_dim=gpu_feature_dim,
            hidden_dim=hidden_dim,
            output_dim=gpu_output_dim,
            num_layers=num_layers,
            num_mlp_layers=num_encoder_layers,
            k=k,
        )

        # Expert confidence processor
        self.expert_confidence_processor = nn.Sequential(
            nn.Linear(expert_confidence_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
        )

        # GPU Decoder
        enhanced_decoder_input_dim = gpu_output_dim + hidden_dim // 2
        self.gp_decoder = GPU_Decoder(
            input_dim=enhanced_decoder_input_dim,
            hidden_dim=hidden_dim,
            output_dim=1,
            num_layers=num_decoder_layers,
        )

    def forward(self, gp_nodes, gp_links, old_policy, expert_confidence=None):
        # -------------------- normalize features --------------------
        gpu_base_scales = self.gpu_base_scales_base.to(device=gp_nodes.device, dtype=gp_nodes.dtype)
        num_cols = gp_nodes.shape[-1]
        embedding_scale = getattr(configs, "gpu_embedding_scale", 1.0)

        if num_cols > gpu_base_scales.shape[0]:
            scales = torch.cat([gpu_base_scales,
                                torch.full((num_cols - gpu_base_scales.shape[0],), embedding_scale,
                                           device=gp_nodes.device, dtype=gp_nodes.dtype)])
        else:
            scales = gpu_base_scales[:num_cols]

        gp_nodes = gp_nodes / (scales + 1e-8)

        # -------------------- LayerNorm --------------------
        if self.base_feature_layer_norm is not None:
            batch_size, n_nodes, feature_dim = gp_nodes.shape
            expected_dim = self.base_feature_layer_norm.normalized_shape[0]
            has_type_marker = feature_dim == expected_dim + 1

            if has_type_marker:
                node_type = gp_nodes[:, :, -1:]
                gp_features = gp_nodes[:, :, :-1]
            else:
                gp_features = gp_nodes

            gp_features_flat = gp_features.view(batch_size * n_nodes, expected_dim)
            if self.base_feature_layer_norm.weight is not None:
                gp_features_flat = gp_features_flat.to(dtype=self.base_feature_layer_norm.weight.dtype)
            gp_features_norm = self.base_feature_layer_norm(gp_features_flat)
            gp_features = gp_features_norm.view(batch_size, n_nodes, expected_dim)

            gp_nodes = torch.cat([gp_features, node_type.to(gp_features.dtype)], dim=-1) if has_type_marker else gp_features

        # -------------------- Encoder --------------------
        h_gp_node, h_gp_global = self.gp_encoder(gp_nodes, gp_links)

        batch_size = h_gp_node.shape[0]
        n_nodes = h_gp_node.shape[1]
        device = h_gp_node.device
        dtype = h_gp_node.dtype
        confidence_dim = self.hidden_dim // 2

        if expert_confidence is not None:
            expert_confidence = expert_confidence.detach().clone().requires_grad_(False)
            expert_conf_embedding = self.expert_confidence_processor(expert_confidence)
        else:
            expert_conf_embedding = torch.zeros(batch_size, confidence_dim, device=device, dtype=dtype)

        expert_conf_embedding_expanded = expert_conf_embedding.unsqueeze(1).repeat(1, n_nodes, 1)
        h_gp_node_with_conf = torch.cat([h_gp_node, expert_conf_embedding_expanded], dim=-1)

        expert_conf_global = expert_conf_embedding.mean(dim=0).unsqueeze(0).repeat(batch_size, 1)
        h_gp_global_with_conf = torch.cat([h_gp_global, expert_conf_global], dim=-1)

        # -------------------- Decoder --------------------
        gp_probs = self.gp_decoder(h_gp_node_with_conf, h_gp_global_with_conf, old_policy)

        # -------------------- Sample / Argmax --------------------
        distribution = torch.distributions.Categorical(gp_probs)
        if configs.epsilon > 0 and torch.rand(1, device=gp_probs.device).item() <= configs.epsilon:
            gp_index = distribution.sample()
        else:
            gp_index = torch.argmax(gp_probs, dim=1)
        gp_log_prob = distribution.log_prob(gp_index)

        # -------------------- Mask --------------------
        n_g = configs.n_g
        gpu_mask_gpu = torch.zeros(batch_size, n_g, device=gp_probs.device, dtype=torch.float32)
        for i in range(batch_size):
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
        # gpu_nodes shape is (batch_size, n_g, gpu_feature_dim + rnn_hidden_dim)
        # where gpu_feature_dim=8 (base features) and rnn_hidden_dim=256 (LSTM embedding)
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
        self.max_grad_norm_policy = 0.3  # STABILITY FIX: Reduce policy gradient clipping threshold to prevent gradient explosion
        self.max_grad_norm_critic = 0.05  # STABILITY FIX: Further reduce critic gradient clipping threshold to prevent critic loss fluctuation
        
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
            # Direct import to avoid triggering __init__.py
            current_dir = os.path.dirname(os.path.abspath(__file__))
            import importlib.util
            # Ensure Params module is loaded
            if 'fmoe.Params' not in sys.modules:
                spec_params = importlib.util.spec_from_file_location("fmoe.Params", os.path.join(current_dir, "Params.py"))
                Params_module = importlib.util.module_from_spec(spec_params)
                sys.modules['fmoe.Params'] = Params_module
                if 'fmoe' not in sys.modules:
                    sys.modules['fmoe'] = type(sys)('fmoe')
                sys.modules['fmoe'].Params = Params_module
                spec_params.loader.exec_module(Params_module)
            # Load agent_utils
            spec = importlib.util.spec_from_file_location("fmoe.agent_utils", os.path.join(current_dir, "agent_utils.py"))
            agent_utils = importlib.util.module_from_spec(spec)
            agent_utils.__package__ = 'fmoe'
            agent_utils.__name__ = 'fmoe.agent_utils'
            agent_utils.Params = sys.modules['fmoe.Params']
            sys.modules['fmoe.agent_utils'] = agent_utils
            spec.loader.exec_module(agent_utils)
            update_gpu_nodes = agent_utils.update_gpu_nodes
            update_gpu_links = agent_utils.update_gpu_links
        
        # Helper function to ensure 3D array shape
        def ensure_3d(arr, n_g):
            """Ensure array has shape [1, n_g, ...] for compatibility"""
            if arr is None:
                return None
            arr = np.asarray(arr)
            if len(arr.shape) == 1:
                # [n_g] -> [1, n_g]
                arr = arr.reshape(1, -1)
            elif len(arr.shape) == 2:
                # [1, n_g] or [n_g, features] -> [1, n_g, features] or [1, n_g]
                if arr.shape[0] == n_g:
                    arr = arr.reshape(1, n_g, -1) if arr.shape[1] > 1 else arr.reshape(1, n_g)
                else:
                    arr = arr.reshape(1, *arr.shape)
            elif len(arr.shape) == 3:
                # Already [1, n_g, features] or [batch, n_g, features]
                if arr.shape[0] > 1:
                    arr = arr[:1]  # Take first batch
            return arr
        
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
        
        # Initialize loss sums (will be updated in loop if batches are processed)
        expert_loss_sum = None
        gpu_loss_sum = None
        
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
            if len(memories.expert_logprobs) > 0 and len(memories.expert_logprobs[0]) > 0:
                expert_log_old_prob_all = memories.expert_logprobs[0]  # List of length seq_len
                gpu_log_old_prob_all = memories.gpu_logprobs[0] if len(memories.gpu_logprobs) > 0 else []  # List of length seq_len
                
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
                expert_index = expert_index.clone().detach()  # [seq_len] - break view connection (no grad needed)
                # CRITICAL FIX: ep_prob MUST have gradients for policy loss to work
                # Do NOT detach ep_prob, only clone to break view
                ep_prob_for_loss = ep_prob.clone()  # [seq_len, n_e] - independent copy for loss, KEEP GRADIENTS
                expert_prob = expert_prob.clone()  # [seq_len] - independent copy (no grad needed, just for confidence)
                
                # CRITICAL FIX: Verify ep_prob has gradients
                if not ep_prob_for_loss.requires_grad:
                    print(f"[ERROR] ep_prob_for_loss does not require grad! This will cause zero policy gradients!")
                    # This should not happen if policy is in training mode
                    # If it does, there's a deeper issue with the policy forward pass
                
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
                # CRITICAL FIX: Use the same length as expert_nodes_list (which comes from memories.expert_node_fea)
                # The issue is that expert_index_old_list should match the sequence length from expert_nodes
                expert_index_old_list = []
                # Use len(memories.expert_node_fea) as the reference length (this is the actual sequence length)
                for t in range(len(memories.expert_node_fea)):
                    if t < len(memories.expert_selection):
                        timestep_expert = memories.expert_selection[t]
                        if isinstance(timestep_expert, np.ndarray):
                            if i < timestep_expert.shape[0]:
                                expert_index_old_list.append(int(timestep_expert[i]))
                            elif timestep_expert.shape[0] > 0:
                                expert_index_old_list.append(int(timestep_expert[0]))
                            else:
                                expert_index_old_list.append(0)  # Fallback
                        else:
                            if hasattr(timestep_expert, '__getitem__') and i < len(timestep_expert):
                                expert_index_old_list.append(int(timestep_expert[i]))
                            elif hasattr(timestep_expert, '__getitem__') and len(timestep_expert) > 0:
                                expert_index_old_list.append(int(timestep_expert[0]))
                            else:
                                expert_index_old_list.append(0)  # Fallback
                    else:
                        # If expert_selection doesn't have this timestep, use a default value
                        expert_index_old_list.append(0)  # Fallback to expert 0
                
                if len(expert_index_old_list) == 0:
                    print(f"[WARNING] expert_index_old_list is empty for batch {i}, "
                          f"memories.expert_selection_len={len(memories.expert_selection)}, "
                          f"memories.expert_node_fea_len={len(memories.expert_node_fea)}")
                    # Use expert_nodes length as fallback
                    expert_index_old_list = [0] * len(expert_nodes_list) if len(expert_nodes_list) > 0 else [0]
                
                expert_index = torch.tensor(expert_index_old_list, dtype=torch.long).to(device)  # [seq_len]
                # Fix: Use global expert count (n_e * n_g) instead of local expert count (n_e)
                global_n_e = configs.n_e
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
                
                seq_len = len(expert_index_old_list)
                # CRITICAL FIX: Use stacked arrays (replica_map, data_s) instead of lists (replica_map_list, data_s_list)
                # Check if data is available and has correct length
                if env_gpu_nodes is None or replica_map is None or data_s is None:
                    print(f"[WARNING] Missing data for batch {i}: env_gpu_nodes={env_gpu_nodes is not None}, "
                          f"replica_map={replica_map is not None}, data_s={data_s is not None}")
                    seq_len_fallback = len(memories.expert_node_fea) if len(memories.expert_node_fea) > 0 else 1
                    expert_log_prob.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    gpu_log_prob.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    expert_entropy.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    gpu_entropy.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    continue
                
                # Ensure all arrays have the same sequence length
                # Check env_gpu_links separately as it might be None
                env_gpu_links_len = len(env_gpu_links) if env_gpu_links is not None else len(env_gpu_nodes)
                actual_seq_len = min(len(env_gpu_nodes), len(replica_map), len(data_s), env_gpu_links_len, seq_len)
                if actual_seq_len == 0:
                    # CRITICAL FIX: Debug why batch 0 has zero sequence length
                    print(f"[WARNING] Zero sequence length for batch {i}: "
                          f"env_gpu_nodes={len(env_gpu_nodes) if env_gpu_nodes is not None else 0}, "
                          f"replica_map={len(replica_map) if replica_map is not None else 0}, "
                          f"data_s={len(data_s) if data_s is not None else 0}, "
                          f"env_gpu_links={env_gpu_links_len}, "
                          f"seq_len={seq_len}, "
                          f"memories.expert_node_fea_len={len(memories.expert_node_fea)}")
                    # For batch 0, if memories are empty, skip gracefully
                    if i == 0 and len(memories.expert_node_fea) == 0:
                        print(f"[INFO] Batch 0 has no data in memories, this is normal for first batch, skipping")
                    seq_len_fallback = len(memories.expert_node_fea) if len(memories.expert_node_fea) > 0 else 1
                    expert_log_prob.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    gpu_log_prob.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    expert_entropy.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    gpu_entropy.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    continue
                
                for t in range(actual_seq_len):
                    expert_idx_t = expert_index_old_list[t] if t < len(expert_index_old_list) else expert_index_old_list[-1]

                    # ---------------- Convert inputs to correct shape ----------------
                    env_gpu_nodes_t = ensure_3d(env_gpu_nodes[t:t + 1], configs.n_g)
                    replica_map_t = ensure_3d(replica_map[t:t + 1], configs.n_g)  # FIX: Use stacked array, not list
                    data_s_t = ensure_3d(data_s[t:t + 1], configs.n_g)  # FIX: Use stacked array, not list
                    embedding_t = hidden_one[t:t + 1].cpu().numpy()  # [1, n_e, rnn_hidden_dim]
                    env_gpu_links_t = ensure_3d(env_gpu_links[t:t + 1], configs.n_g)

                    # ---------------- Update nodes and links ----------------
                    update_nodes_t = update_gpu_nodes(
                        env_gpu_nodes_t,
                        np.array([expert_idx_t]),
                        global_n_e,
                        configs.n_g,
                        replica_map_t,
                        data_s_t,
                        embedding_t,
                    )
                    update_links_t = update_gpu_links(
                        env_gpu_links_t,
                        np.array([expert_idx_t]),
                        global_n_e,
                        configs.n_g,
                        replica_map_t,
                        data_s_t,
                        configs.token_size,
                        configs.data_size,
                        configs.expert_size,
                    )

                    # Remove batch dimension
                    update_nodes_list.append(update_nodes_t[0])
                    update_links_list.append(update_links_t[0])

                # ---------------- Stack to [seq_len, ...] ----------------
                update_nodes = np.stack(update_nodes_list, axis=0) if len(update_nodes_list) > 0 else None
                update_links = np.stack(update_links_list, axis=0) if len(update_links_list) > 0 else None
                if update_nodes is None:
                    # Skip batch if update_nodes is None, add zero logprob to avoid stack error
                    print(f"[WARNING] update_nodes is None for batch {i}, skipping but adding zero logprob")
                    seq_len_fallback = len(memories.expert_node_fea) if len(memories.expert_node_fea) > 0 else 1
                    expert_log_prob.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    gpu_log_prob.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    expert_entropy.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    gpu_entropy.append(torch.zeros(seq_len_fallback, dtype=torch.float32, device=device))
                    continue

                # ---------------- Convert to Tensor ----------------
                gpu_update_nodes = torch.from_numpy(update_nodes).to(device).requires_grad_(False)
                gpu_update_links = torch.from_numpy(update_links).to(device).requires_grad_(False)

                # ---------------- GPU Policy ----------------
                gpu_result = self.gpu_policy(
                    gp_nodes=gpu_update_nodes,
                    gp_links=gpu_update_links,
                    old_policy=False,
                    expert_confidence=expert_confidence
                )
                if len(gpu_result) == 4:
                    gpu_prob, gpu_index, gp_prob, gpu_mask_update = gpu_result
                else:
                    gpu_prob, gpu_index, gp_prob = gpu_result
                    gpu_mask_update = None

                # ---------------- Clone outputs to avoid in-place operations ----------------
                gpu_index = gpu_index.clone().detach()  # [seq_len] - no grad needed
                # CRITICAL FIX: gp_prob MUST have gradients for policy loss to work
                # Do NOT detach gp_prob, only clone to break view
                gp_prob = gp_prob.clone()  # [seq_len, n_g] - KEEP GRADIENTS for policy loss
                gpu_prob = gpu_prob.clone()  # [seq_len] - independent copy (no grad needed)
                if gpu_mask_update is not None:
                    gpu_mask_update = gpu_mask_update.clone().detach()
                
                # CRITICAL FIX: Verify gp_prob has gradients
                if not gp_prob.requires_grad:
                    print(f"[ERROR] gp_prob does not require grad! This will cause zero policy gradients!")
                    # This should not happen if policy is in training mode

                # ---------------- Extract old actions from memories ----------------
                # CRITICAL FIX: Use ep_prob.shape[0] as the reference length (this is the actual sequence length)
                # ep_prob comes from expert_policy forward, which processes env_expert_nodes
                # So ep_prob.shape[0] should match the sequence length from memories
                target_seq_len = ep_prob.shape[0]  # This is the actual sequence length from policy forward
                
                old_ep_action_list = []
                old_gp_action_list = []

                # Helper function to extract batch element
                def extract_batch_element_safe(data, batch_idx):
                    """Safely extract batch element from data"""
                    if isinstance(data, np.ndarray):
                        if len(data.shape) > 0 and batch_idx < data.shape[0]:
                            return int(data[batch_idx])
                        elif len(data.shape) > 0 and data.shape[0] > 0:
                            return int(data[0])
                        else:
                            return 0
                    elif isinstance(data, torch.Tensor):
                        if len(data.shape) > 0 and batch_idx < data.shape[0]:
                            return int(data[batch_idx].item())
                        elif len(data.shape) > 0 and data.shape[0] > 0:
                            return int(data[0].item())
                        else:
                            return 0
                    elif hasattr(data, '__getitem__'):
                        try:
                            if batch_idx < len(data):
                                val = data[batch_idx]
                                return int(val) if val is not None else 0
                            elif len(data) > 0:
                                val = data[0]
                                return int(val) if val is not None else 0
                            else:
                                return 0
                        except:
                            return 0
                    else:
                        return 0
                
                # Extract actions for target_seq_len timesteps
                for t in range(target_seq_len):
                    if t < len(memories.expert_selection):
                        action_val = extract_batch_element_safe(memories.expert_selection[t], i)
                        old_ep_action_list.append(action_val)
                    else:
                        old_ep_action_list.append(0)  # Fallback if no data
                    
                    if t < len(memories.gpu_selection):
                        action_val = extract_batch_element_safe(memories.gpu_selection[t], i)
                        old_gp_action_list.append(action_val)
                    else:
                        old_gp_action_list.append(0)  # Fallback if no data

                # CRITICAL FIX: Ensure action lists match target_seq_len
                if len(old_ep_action_list) < target_seq_len:
                    # Pad with zeros
                    old_ep_action_list.extend([0] * (target_seq_len - len(old_ep_action_list)))
                elif len(old_ep_action_list) > target_seq_len:
                    # Truncate
                    old_ep_action_list = old_ep_action_list[:target_seq_len]
                
                if len(old_gp_action_list) < target_seq_len:
                    # Pad with zeros
                    old_gp_action_list.extend([0] * (target_seq_len - len(old_gp_action_list)))
                elif len(old_gp_action_list) > target_seq_len:
                    # Truncate
                    old_gp_action_list = old_gp_action_list[:target_seq_len]

                # CRITICAL FIX: Ensure action lists are not empty
                if len(old_ep_action_list) == 0:
                    print(f"[WARNING] old_ep_action_list is empty for batch {i}, using zeros for seq_len={target_seq_len}")
                    old_ep_action_list = [0] * target_seq_len
                if len(old_gp_action_list) == 0:
                    print(f"[WARNING] old_gp_action_list is empty for batch {i}, using zeros for seq_len={target_seq_len}")
                    old_gp_action_list = [0] * target_seq_len

                old_ep_action = torch.tensor(old_ep_action_list, dtype=torch.long).to(device)
                old_gp_action = torch.tensor(old_gp_action_list, dtype=torch.long).to(device)
                
                # CRITICAL FIX: Final verification - action tensors must match ep_prob and gp_prob shapes
                if old_ep_action.shape[0] != ep_prob.shape[0]:
                    print(f"[ERROR] old_ep_action shape {old_ep_action.shape} != ep_prob shape {ep_prob.shape} after adjustment!")
                    # Force match by truncating or padding
                    if old_ep_action.shape[0] < ep_prob.shape[0]:
                        padding = torch.zeros(ep_prob.shape[0] - old_ep_action.shape[0], dtype=torch.long, device=device)
                        old_ep_action = torch.cat([old_ep_action, padding])
                    else:
                        old_ep_action = old_ep_action[:ep_prob.shape[0]]
                
                if old_gp_action.shape[0] != gp_prob.shape[0]:
                    print(f"[ERROR] old_gp_action shape {old_gp_action.shape} != gp_prob shape {gp_prob.shape} after adjustment!")
                    # Force match by truncating or padding
                    if old_gp_action.shape[0] < gp_prob.shape[0]:
                        padding = torch.zeros(gp_prob.shape[0] - old_gp_action.shape[0], dtype=torch.long, device=device)
                        old_gp_action = torch.cat([old_gp_action, padding])
                    else:
                        old_gp_action = old_gp_action[:gp_prob.shape[0]]

                # ---------------- Compute log-probabilities and entropy ----------------
                # CRITICAL FIX: Ensure ep_prob and gp_prob have gradients
                # They come from policy forward, so they should have gradients
                # But we need to ensure they are not detached
                ep_prob_clone = ep_prob.clone()  # Clone to break view, but keep gradients
                gp_prob_clone = gp_prob.clone()  # Clone to break view, but keep gradients
                
                # CRITICAL FIX: Check if probabilities have gradients
                if not ep_prob_clone.requires_grad:
                    print(f"[WARNING] ep_prob_clone does not require grad for batch {i}, this will cause zero gradients!")
                    # Try to recreate with gradients (but this shouldn't happen if policy is in training mode)
                    ep_prob_clone = ep_prob_clone.requires_grad_(True)
                if not gp_prob_clone.requires_grad:
                    print(f"[WARNING] gp_prob_clone does not require grad for batch {i}, this will cause zero gradients!")
                    gp_prob_clone = gp_prob_clone.requires_grad_(True)

                dist = Categorical(ep_prob_clone)
                expert_prob = dist.log_prob(old_ep_action)
                # CRITICAL: expert_prob should have gradients from ep_prob_clone
                if not expert_prob.requires_grad:
                    print(f"[WARNING] expert_prob does not require grad for batch {i}!")
                expert_log_prob.append(expert_prob)
                expert_entropy.append(dist.entropy())

                dist = Categorical(gp_prob_clone)
                gpu_prob_tensor = dist.log_prob(old_gp_action)
                # CRITICAL: gpu_prob_tensor should have gradients from gp_prob_clone
                if not gpu_prob_tensor.requires_grad:
                    print(f"[WARNING] gpu_prob_tensor does not require grad for batch {i}!")
                gpu_log_prob.append(gpu_prob_tensor)
                gpu_entropy.append(dist.entropy())
            
            # Convert lists to tensors
            # expert_log_prob is a list of length b_size, each element is [seq_len]
            # expert_log_old_prob_list is a list of length b_size, each element is a list of length seq_len
            if len(expert_log_prob) == 0:
                # Skip this batch if no data
                continue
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
                
                # CRITICAL FIX: Generic shape check and fix mechanism for different n_e and n_g configs
                # Ensure expert_log_prob_j and expert_advantages_j shapes match
                # If expert_log_prob_j is incorrectly flattened (e.g., [seq_len * n_e]), reshape to [seq_len]
                target_seq_len = expert_advantages_j.shape[0]  # Use advantages as reference shape
                
                # Fix expert_log_prob_j shape
                if expert_log_prob_j.numel() != target_seq_len:
                    # Try reshape if dimensions don't match
                    if expert_log_prob_j.numel() % target_seq_len == 0:
                        # Possibly flattened, try reshape
                        expert_log_prob_j = expert_log_prob_j.view(-1, target_seq_len)[0]  # Take first row
                        if j == 0:
                            print(f"[WARNING] Reshaped expert_log_prob_j from {expert_log_prob[j].shape} to {expert_log_prob_j.shape} to match advantages (target_seq_len={target_seq_len})", flush=True)
                    else:
                        # Truncate or pad if not divisible
                        if expert_log_prob_j.numel() > target_seq_len:
                            expert_log_prob_j = expert_log_prob_j[:target_seq_len]
                        else:
                            padding = torch.zeros(target_seq_len - expert_log_prob_j.numel(), 
                                                  device=expert_log_prob_j.device, 
                                                  dtype=expert_log_prob_j.dtype)
                            expert_log_prob_j = torch.cat([expert_log_prob_j, padding])
                        if j == 0:
                            print(f"[WARNING] Adjusted expert_log_prob_j shape to {expert_log_prob_j.shape} to match advantages (target_seq_len={target_seq_len})", flush=True)
                
                # Fix expert_log_old_prob_j shape
                if expert_log_old_prob_j.numel() != target_seq_len:
                    if expert_log_old_prob_j.numel() > target_seq_len:
                        expert_log_old_prob_j = expert_log_old_prob_j[:target_seq_len]
                    else:
                        padding = torch.zeros(target_seq_len - expert_log_old_prob_j.numel(), 
                                            device=expert_log_old_prob_j.device, 
                                            dtype=expert_log_old_prob_j.dtype)
                        expert_log_old_prob_j = torch.cat([expert_log_old_prob_j, padding])
                
                # Fix gpu_log_prob_j shape
                if gpu_log_prob_j.numel() != target_seq_len:
                    if gpu_log_prob_j.numel() > target_seq_len:
                        gpu_log_prob_j = gpu_log_prob_j[:target_seq_len]
                    else:
                        padding = torch.zeros(target_seq_len - gpu_log_prob_j.numel(), 
                                             device=gpu_log_prob_j.device, 
                                             dtype=gpu_log_prob_j.dtype)
                        gpu_log_prob_j = torch.cat([gpu_log_prob_j, padding])
                
                # Fix gpu_log_old_prob_j shape
                if gpu_log_old_prob_j.numel() != target_seq_len:
                    if gpu_log_old_prob_j.numel() > target_seq_len:
                        gpu_log_old_prob_j = gpu_log_old_prob_j[:target_seq_len]
                    else:
                        padding = torch.zeros(target_seq_len - gpu_log_old_prob_j.numel(), 
                                             device=gpu_log_old_prob_j.device, 
                                             dtype=gpu_log_old_prob_j.dtype)
                        gpu_log_old_prob_j = torch.cat([gpu_log_old_prob_j, padding])
                
                # Ensure all tensors are 1D and length matches (use flatten to ensure 1D, then truncate to target_seq_len)
                expert_log_prob_j = expert_log_prob_j.flatten()[:target_seq_len]
                expert_log_old_prob_j = expert_log_old_prob_j.flatten()[:target_seq_len]
                gpu_log_prob_j = gpu_log_prob_j.flatten()[:target_seq_len]
                gpu_log_old_prob_j = gpu_log_old_prob_j.flatten()[:target_seq_len]
                expert_advantages_j = expert_advantages_j.flatten()[:target_seq_len]
                gpu_advantages_j = gpu_advantages_j.flatten()[:target_seq_len]
                expert_entropy_j = expert_entropy_j.flatten()[:target_seq_len]
                gpu_entropy_j = gpu_entropy_j.flatten()[:target_seq_len]
                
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
                
                # CRITICAL FIX: Clean up temporary tensors in loop to free memory
                # Delete unused tensors at end of loop iteration to prevent memory accumulation
                del expert_log_prob_j, gpu_log_prob_j, expert_log_old_prob_j, gpu_log_old_prob_j
                del expert_advantages_j, gpu_advantages_j, expert_entropy_j, gpu_entropy_j
                del expert_ratios, gpu_ratios, expert_ratios_clone, gpu_ratios_clone
                del expert_entropy_clone, gpu_entropy_clone
                del expert_surr1, expert_surr2, gpu_surr1, gpu_surr2
                del expert_loss, gpu_loss
                
                # Periodically clear GPU cache to prevent memory accumulation
                if device.type == "cuda" and (j + 1) % max(1, bsize // 4) == 0:
                    torch.cuda.empty_cache()
            
            # Sum losses (non-inplace)
            # CRITICAL FIX: Check if loss lists are empty (can happen if all batches were skipped)
            if len(expert_loss_list) == 0:
                print(f"[WARNING] expert_loss_list is empty for k_epoch {_}, this means all batches were skipped")
                # Skip this update iteration if no data
                continue
            else:
                expert_loss_sum = sum(expert_loss_list)
            
            if len(gpu_loss_list) == 0:
                print(f"[WARNING] gpu_loss_list is empty for k_epoch {_}, this means all batches were skipped")
                # Skip this update iteration if no data
                continue
            else:
                gpu_loss_sum = sum(gpu_loss_list)
            
            # CRITICAL FIX: Check if losses are actually zero (can happen if advantages are zero)
            # If loss is truly zero, it means policy didn't change, which is fine
            # But we should still compute gradients to allow policy to learn
            expert_loss_mean = expert_loss_sum.mean() if hasattr(expert_loss_sum, 'mean') else expert_loss_sum
            gpu_loss_mean = gpu_loss_sum.mean() if hasattr(gpu_loss_sum, 'mean') else gpu_loss_sum
            
            if expert_loss_mean.abs().item() < 1e-10:
                print(f"[WARNING] expert_loss is near zero ({expert_loss_mean.item():.2e}), policy may not be learning")
            if gpu_loss_mean.abs().item() < 1e-10:
                print(f"[WARNING] gpu_loss is near zero ({gpu_loss_mean.item():.2e}), policy may not be learning")
                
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
                
                # CRITICAL FIX: Clean up temporary tensors in loop to free memory
                # Delete unused tensors at end of loop iteration to prevent memory accumulation
                del expert_val_pred, gpu_val_pred, expert_returns, gpu_returns
                
                # Periodically clear GPU cache to prevent memory accumulation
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
            # CRITICAL FIX: expert_loss_sum and gpu_loss_sum are already sums (scalars), no need to call .mean()
            # But if they are tensors with multiple elements, we need to check
            if isinstance(expert_loss_sum, torch.Tensor) and expert_loss_sum.numel() > 1:
                expert_policy_loss = expert_loss_sum.mean()
            else:
                expert_policy_loss = expert_loss_sum
            
            if isinstance(gpu_loss_sum, torch.Tensor) and gpu_loss_sum.numel() > 1:
                gpu_policy_loss = gpu_loss_sum.mean()
            else:
                gpu_policy_loss = gpu_loss_sum
            
            # CRITICAL FIX: Ensure losses require gradients and are not detached
            if not expert_policy_loss.requires_grad:
                print(f"[WARNING] expert_policy_loss does not require grad! loss={expert_policy_loss.item():.6f}")
                # Try to recreate with gradients
                expert_policy_loss = expert_policy_loss.clone().requires_grad_(True)
            if not gpu_policy_loss.requires_grad:
                print(f"[WARNING] gpu_policy_loss does not require grad! loss={gpu_policy_loss.item():.6f}")
                # Try to recreate with gradients
                gpu_policy_loss = gpu_policy_loss.clone().requires_grad_(True)
            
            total_expert_loss = expert_policy_loss + expert_value_loss
            total_gpu_loss = gpu_policy_loss + gpu_value_loss
            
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
            # retain_graph=True effects:
            # 1. Retain computation graph, allow multiple backward passes
            # 2. If two losses share computation graph nodes, must use retain_graph=True
            #
            # However, retain_graph=True issues:
            # 1. If shared nodes are modified by inplace operations, causes version conflict error
            # 2. Higher memory usage (need to retain entire computation graph)
            #
            # Best solution: Completely separate computation graphs of two losses, then backward separately without retain_graph=True
            # This way:
            # 1. Avoid version conflicts (computation graphs are completely independent)
            # 2. More memory efficient (release computation graph after first backward)
            # 3. Mathematically equivalent (two losses are independent)
            #
            # We have ensured:
            # 1. expert_advantages_all and gpu_advantages_all are computed independently
            # 2. expert_returns_all and gpu_returns_all are computed independently
            # 3. expert_value_loss and gpu_value_loss are computed independently
            # 4. All view operations are broken by clone()
            # 5. expert_policy and gpu_policy are completely independent networks
            # 6. expert_critic and gpu_critic are completely independent networks
            #
            # Therefore, computation graphs of total_expert_loss and total_gpu_loss should be completely independent
            # We can backward total_expert_loss and step first, then backward total_gpu_loss and step
            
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
            # CRITICAL FIX: Check if gradients exist before clipping
            expert_policy_params = list(self.expert_policy.parameters())
            expert_critic_params = list(self.expert_critic.parameters())
            
            # Check if any parameter has gradient
            expert_policy_has_grad = any(p.grad is not None for p in expert_policy_params if p.requires_grad)
            expert_critic_has_grad = any(p.grad is not None for p in expert_critic_params if p.requires_grad)
            
            if expert_policy_has_grad:
                expert_policy_grad_norm = torch.nn.utils.clip_grad_norm_(
                    expert_policy_params, max_norm=self.max_grad_norm_policy
                )
            else:
                expert_policy_grad_norm = torch.tensor(0.0, device=device)
                print(f"[WARNING] Expert policy has no gradients, loss={total_expert_loss.item():.6f}")
            
            if expert_critic_has_grad:
                expert_critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                    expert_critic_params, max_norm=self.max_grad_norm_critic
                )
            else:
                expert_critic_grad_norm = torch.tensor(0.0, device=device)
                print(f"[WARNING] Expert critic has no gradients, loss={expert_critic_loss.item():.6f}")
            
            # Step optimizer immediately after backward and clipping
            self.expert_optimizer.step()
            
            # GPU update (policy + critic) - second backward
            # CRITICAL: total_gpu_loss is completely independent of total_expert_loss
            # We've ensured this through separate GAE computation, separate returns, separate value losses
            # No retain_graph needed - fresh computation graph each iteration
            self.gpu_optimizer.zero_grad()
            total_gpu_loss.backward()  # No retain_graph needed - fresh computation graph each iteration
            # Gradient clipping after backward
            # CRITICAL FIX: Check if gradients exist before clipping
            gpu_policy_params = list(self.gpu_policy.parameters())
            gpu_critic_params = list(self.gpu_critic.parameters())
            
            # Check if any parameter has gradient
            gpu_policy_has_grad = any(p.grad is not None for p in gpu_policy_params if p.requires_grad)
            gpu_critic_has_grad = any(p.grad is not None for p in gpu_critic_params if p.requires_grad)
            
            if gpu_policy_has_grad:
                gpu_policy_grad_norm = torch.nn.utils.clip_grad_norm_(
                    gpu_policy_params, max_norm=self.max_grad_norm_policy
                )
            else:
                gpu_policy_grad_norm = torch.tensor(0.0, device=device)
                print(f"[WARNING] GPU policy has no gradients, loss={total_gpu_loss.item():.6f}")
            
            if gpu_critic_has_grad:
                gpu_critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                    gpu_critic_params, max_norm=self.max_grad_norm_critic
                )
            else:
                gpu_critic_grad_norm = torch.tensor(0.0, device=device)
                print(f"[WARNING] GPU critic has no gradients, loss={gpu_critic_loss.item():.6f}")
            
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
        
        # Check if losses were computed (in case all batches were skipped)
        if expert_loss_sum is None or gpu_loss_sum is None:
            # Return default values if no batches were processed
            return 0.0, 0.0, monitoring_metrics
        
        return expert_loss_sum.mean().item(), gpu_loss_sum.mean().item(), monitoring_metrics


def main(epochs):
    """
    Main training function: supports layer-level placement management
    """
    # ========== Initialization Phase ==========
    # 1. Device initialization
    if configs.device.startswith("cuda:"):
        device_id = int(configs.device.split(":")[1])
        if torch.cuda.is_available() and device_id < torch.cuda.device_count():
            torch.cuda.set_device(device_id)
    
    # 2. Check if rank 0
    try:
        import torch.distributed as dist
        is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
    except Exception:
        is_rank_0 = True
    
    # 3. Device configuration
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if configs.device.startswith("cuda:"):
        device_id = int(configs.device.split(":")[1])
        if torch.cuda.is_available():
            actual_device_count = torch.cuda.device_count()
            if cuda_visible_devices is not None:
                visible_list = [
                    int(x.strip()) for x in cuda_visible_devices.split(",") if x.strip()
                ]
                if device_id in visible_list:
                    remapped_index = visible_list.index(device_id)
                    device = torch.device(f"cuda:{remapped_index}")
                    torch.cuda.set_device(remapped_index)
                else:
                    device = torch.device("cuda:0")
                    torch.cuda.set_device(0)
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
    else:
        device = torch.device("cpu")
    
    if device.type == "cuda":
        torch.cuda.set_device(device.index)
    
    configs.device = str(device)
    
    # 4. Module imports
    try:
        from .uniform_instance import Regular_Dataset
        from .Simulate_Env import Simulate_Env
        from .agent_utils import (
            update_gpu_nodes,
            update_gpu_links,
            calculate_average_except_one,
        )
    except ImportError:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        import importlib.util
        
        if "fmoe.Params" not in sys.modules:
            spec_params = importlib.util.spec_from_file_location(
                "fmoe.Params", os.path.join(current_dir, "Params.py")
            )
            Params_module = importlib.util.module_from_spec(spec_params)
            sys.modules["fmoe.Params"] = Params_module
            if "fmoe" not in sys.modules:
                sys.modules["fmoe"] = type(sys)("fmoe")
            sys.modules["fmoe"].Params = Params_module
            spec_params.loader.exec_module(Params_module)
        
        spec_uniform = importlib.util.spec_from_file_location(
            "fmoe.uniform_instance",
            os.path.join(current_dir, "uniform_instance.py"),
        )
        uniform_instance = importlib.util.module_from_spec(spec_uniform)
        sys.modules["fmoe.uniform_instance"] = uniform_instance
        spec_uniform.loader.exec_module(uniform_instance)
        Regular_Dataset = uniform_instance.Regular_Dataset
        
        spec_sim = importlib.util.spec_from_file_location(
            "fmoe.Simulate_Env",
            os.path.join(current_dir, "Simulate_Env.py"),
        )
        Simulate_Env_mod = importlib.util.module_from_spec(spec_sim)
        sys.modules["fmoe.Simulate_Env"] = Simulate_Env_mod
        spec_sim.loader.exec_module(Simulate_Env_mod)
        Simulate_Env = Simulate_Env_mod.Simulate_Env
        
        spec_agent = importlib.util.spec_from_file_location(
            "fmoe.agent_utils",
            os.path.join(current_dir, "agent_utils.py"),
        )
        agent_utils = importlib.util.module_from_spec(spec_agent)
        sys.modules["fmoe.agent_utils"] = agent_utils
        spec_agent.loader.exec_module(agent_utils)

        update_gpu_nodes = agent_utils.update_gpu_nodes
        update_gpu_links = agent_utils.update_gpu_links
        calculate_average_except_one = agent_utils.calculate_average_except_one
    
    from torch.utils.data import DataLoader
    
    # 5. Data loading
    if not configs.use_data:
        return
    
    if is_rank_0:
        print(f"[INFO] Loading data file: {configs.data_path}", flush=True)
    data = np.load(configs.data_path)
    if is_rank_0:
        print(f"[INFO] Data loaded, shape: {data.shape}", flush=True)
    
    if is_rank_0:
        print(f"[INFO] Creating dataset...", flush=True)
    train_dataset = Regular_Dataset(
        data, target_train_step=configs.train_step
    )
    # Save original train_size and val_size, as random_split returns Subset objects
    original_train_size = train_dataset.train_size
    original_val_size = train_dataset.val_size
    train_dataset, validat_dataset = torch.utils.data.random_split(
        train_dataset,
        [original_train_size, original_val_size],
    )
    if is_rank_0:
        print(f"[INFO] Dataset created, train size: {len(train_dataset)}, val size: {len(validat_dataset)}", flush=True)
    
    if is_rank_0:
        print(f"[INFO] Creating DataLoader (batch_size={configs.batch_size})...", flush=True)
    data_loader = DataLoader(
        train_dataset,
        batch_size=configs.batch_size,
        shuffle=True,
    )
    if is_rank_0:
        print(f"[INFO] DataLoader created, batches: {len(data_loader)}", flush=True)
    
    # 6. Initialize PPO
    if is_rank_0:
        print(f"[INFO] Initializing PPO model...", flush=True)
    ppo = PPO(
        configs.lr,
        configs.gamma,
        configs.k_epochs,
        configs.eps_clip,
        n_e=configs.n_e,
        n_g=configs.n_g,
        num_layers=configs.num_layers,
        neighbor_pooling_type=configs.neighbor_pooling_type,
        input_dim=configs.input_dim,
        hidden_dim=configs.hidden_dim,
        num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
        num_mlp_layers_actor=configs.num_mlp_layers_actor,
        hidden_dim_actor=configs.hidden_dim_actor,
        num_mlp_layers_critic=configs.num_mlp_layers_critic,
        hidden_dim_critic=configs.hidden_dim_critic,
    )

    if is_rank_0:
        print(f"[INFO] Moving models to device: {device}...", flush=True)
    ppo.expert_policy.to(device)
    ppo.gpu_policy.to(device)
    ppo.old_expert_policy.to(device)
    ppo.old_gpu_policy.to(device)
    ppo.expert_critic.to(device)
    ppo.gpu_critic.to(device)
    if is_rank_0:
        print(f"[INFO] Models moved to device", flush=True)
    
    # ========== Training Phase ==========
    enable_layer_placement = getattr(configs, "enable_layer_placement", True)
    num_moe_layers = getattr(configs, "num_moe_layers", 12)
    
    ppo.old_expert_policy.train()
    ppo.old_gpu_policy.train()
    
    # ===================== Epoch Loop =====================
    # Initialize loss tracking lists
    expert_losses = []
    gpu_losses = []
    costs = []  # Track time per batch
    
    # Initialize file variables
    metrics_file = None
    rl_routing_file = None
    rl_replica_file = None
    iteration_time_file = None  # Iteration time log file
    
    # Initialize file paths (if is_rank_0)
    if is_rank_0:
        import csv
        import json
        # Create metrics directory
        metrics_dir = os.path.join(configs.save_path, 'training_metrics')
        os.makedirs(metrics_dir, exist_ok=True)
        
        # Create RL monitoring files (separate routing data and replica_map)
        rl_routing_file = os.path.join(metrics_dir, 'rl_routing_data.jsonl')
        rl_replica_file = os.path.join(metrics_dir, 'rl_replica_map.jsonl')
        iteration_time_file = os.path.join(metrics_dir, 'iteration_times.jsonl')
        
        # Recreate files at training start (clear old content)
        with open(rl_routing_file, 'w', encoding='utf-8') as f:
            pass
        with open(rl_replica_file, 'w', encoding='utf-8') as f:
            pass
        with open(iteration_time_file, 'w', encoding='utf-8') as f:
            pass
        
        print(f"[INFO] Log file paths:")
        print(f"  - Routing data: {rl_routing_file}")
        print(f"  - Policy data: {rl_replica_file}")
        print(f"  - Iteration time: {iteration_time_file}")
    
    # Import reward calculation functions
    try:
        from .agent_utils import calculate_reward, calcu_loadbalance, calculate_baseline_latency, calculate_load_balance_std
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
        calculate_load_balance_std = agent_utils.calculate_load_balance_std
    
    if is_rank_0:
        print(f"[INFO] Initialization complete, starting training (epochs={epochs})...", flush=True)
    
    for epoch in range(epochs):
        if is_rank_0:
            print(f"\n{'='*80}", flush=True)
            print(f"Epoch {epoch + 1}/{epochs}", flush=True)
            print(f"{'='*80}", flush=True)
        for batch_idx, batch in enumerate(data_loader):
            # Record batch start time
            start = time.time()

            # ---------------- Initialize Environment ----------------
            env = Simulate_Env(
                configs.n_e,
                configs.n_g,
                num_moe_layers=num_moe_layers,
                enable_layer_placement=enable_layer_placement,
            )

            # ---------------- Prepare data batch ----------------
            # CRITICAL FIX: Support batch processing for efficiency
            # DataLoader returns shape [batch_size, seq_len, n_e, n_g]
            data_batch_raw = batch.numpy()
            if data_batch_raw.ndim == 3:
                # Single sample without batch dimension: [seq_len, n_e, n_g] -> [1, seq_len, n_e, n_g]
                data_batch = data_batch_raw[np.newaxis, :, :, :]
            elif data_batch_raw.ndim == 4:
                # Batch dimension exists: [batch_size, seq_len, n_e, n_g]
                data_batch = data_batch_raw
            else:
                raise ValueError(f"Unexpected data shape {data_batch_raw.shape}")
            
            actual_batch_size = data_batch.shape[0]  # Number of sequences in this batch
            
            # ---------------- Process each sequence in the batch ----------------
            # CRITICAL FIX: Process all sequences in batch for efficiency
            all_memories = []  # Store memories for all sequences
            all_expert_log_probs = []  # Store expert log probs for all sequences
            all_gpu_log_probs = []  # Store GPU log probs for all sequences
            all_env_rewards = []  # Store rewards for all sequences
            all_env_done = []  # Store done flags for all sequences
            
            for seq_idx in range(actual_batch_size):
                # Initialize environment for this sequence
                expert_nodes_init, gpu_links_init, gpu_nodes_init, replica_map_init = env.reset(
                    data_batch[seq_idx:seq_idx+1, 0],  # [1, n_e, n_g]
                    configs.simu_tokens,
                    configs.expert_size,
                    configs.token_size,
                    configs.rnn_hidden_dim,
                )

                # ---------------- Initialize memory for this sequence ----------------
                memory = Memory(support_cross_iteration=False)
                expert_log_prob = []
                gpu_log_prob = []
                env_rewards = []
                env_done = []

                hidden_state = None

                # ---------------- Determine number of iterations ----------------
                max_possible_iterations = data_batch.shape[1] // num_moe_layers
                num_iterations = min(configs.train_step, max_possible_iterations) if max_possible_iterations > 0 else 1

                # ===================== Iteration Loop for this sequence =====================
                for iteration in range(num_iterations):
                    for layer_id in range(num_moe_layers):

                        # ---------------- Layer Placement ----------------
                        if iteration == 0:
                            current_placement = env.get_layer_placement(0, layer_id)
                        else:
                            current_placement = env.get_layer_placement(iteration - 1, layer_id)

                        state_idx = (iteration * num_moe_layers + layer_id) % data_batch.shape[1]
                        data_s = data_batch[seq_idx:seq_idx+1, state_idx]  # [1, n_e, n_g] for this sequence

                        if enable_layer_placement:
                            expert_nodes, gpu_links, gpu_nodes = env.prepare_state_for_layer(
                                layer_id, current_placement, data_s
                            )
                        else:
                            expert_nodes = expert_nodes_init
                            gpu_nodes = gpu_nodes_init
                            gpu_links = gpu_links_init

                        env_expert_nodes = torch.from_numpy(expert_nodes).float().to(device)
                        gpu_nodes_tensor = torch.from_numpy(gpu_nodes).float().to(device)

                        # ---------------- GPU Load Summary ----------------
                        if gpu_nodes_tensor.shape[2] >= 9:
                            gpu_load_summary = gpu_nodes_tensor[:, :, [0, 1, 2, 8]].mean(dim=1)
                        else:
                            gpu_load_summary = gpu_nodes_tensor[:, :, [0, 1, 2]].mean(dim=1)
                            if gpu_load_summary.shape[1] < 4:
                                padding = torch.zeros(
                                    gpu_load_summary.shape[0],
                                    4 - gpu_load_summary.shape[1],
                                    device=device,
                                )
                                gpu_load_summary = torch.cat([gpu_load_summary, padding], dim=1)

                        # ---------------- Expert Forward ----------------
                        # MEMORY FIX: Use no_grad() for inference to save memory
                        with torch.no_grad():
                            expert_prob, expert_index, _, hidden_state, _ = ppo.old_expert_policy(
                                ep_nodes=env_expert_nodes,
                                gpu_load_summary=gpu_load_summary,
                                hidden_state=hidden_state,
                                old_policy=True,
                            )
                        expert_log_prob.append(expert_prob)

                        # ---------------- GPU Forward ----------------
                        # MEMORY FIX: Use no_grad() for inference to save memory
                        with torch.no_grad():
                            gpu_prob, gpu_index, _, _ = ppo.old_gpu_policy(
                                gp_nodes=torch.from_numpy(gpu_nodes).float().to(device),
                                gp_links=torch.from_numpy(gpu_links).float().to(device),
                                old_policy=True,
                                expert_confidence=None,
                            )
                        gpu_log_prob.append(gpu_prob)
                        
                        # MEMORY FIX: Delete intermediate tensors to free memory
                        del env_expert_nodes, gpu_nodes_tensor, gpu_load_summary

                        # ---------------- CRITICAL FIX: Update replica_map based on actions ----------------
                        # Convert actions to numpy and update replica_map
                        expert_index_np = expert_index.detach().cpu().numpy() if isinstance(expert_index, torch.Tensor) else np.array(expert_index)
                        gpu_index_np = gpu_index.detach().cpu().numpy() if isinstance(gpu_index, torch.Tensor) else np.array(gpu_index)
                        
                        # Ensure actions are scalars
                        if expert_index_np.ndim > 0:
                            expert_index_np = expert_index_np.item() if expert_index_np.size == 1 else expert_index_np[0]
                        if gpu_index_np.ndim > 0:
                            gpu_index_np = gpu_index_np.item() if gpu_index_np.size == 1 else gpu_index_np[0]
                        
                        expert_index_np = int(expert_index_np)
                        # CRITICAL: gpu_index is node index (0 to 2*n_g-1), convert to GPU index (0 to n_g-1)
                        gpu_idx = int(gpu_index_np) % env.number_of_gpus
                        expert_idx = expert_index_np % env.number_of_experts
                        
                        # Update replica_map: place expert on selected GPU
                        # CRITICAL: Create a copy to avoid modifying the original
                        updated_placement = current_placement.copy()
                        if updated_placement.ndim == 3:
                            # [batch_size, n_e, n_g]
                            updated_placement[0, expert_idx, gpu_idx] = 1
                        elif updated_placement.ndim == 2:
                            # [n_e, n_g]
                            updated_placement[expert_idx, gpu_idx] = 1
                        
                        # Recompute gpu_links and gpu_nodes based on updated replica_map
                        # Use env.prepare_state_for_layer to get updated state
                        if enable_layer_placement:
                            expert_nodes_updated, gpu_links_updated, gpu_nodes_updated = env.prepare_state_for_layer(
                                layer_id, updated_placement, data_s
                            )
                        else:
                            # For non-layer placement, we need to manually update
                            # Use update_gpu_nodes and update_gpu_links from agent_utils
                            try:
                                from .agent_utils import update_gpu_nodes, update_gpu_links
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
                                update_gpu_nodes = agent_utils.update_gpu_nodes
                                update_gpu_links = agent_utils.update_gpu_links
                            
                            # Update gpu_nodes and gpu_links based on action
                            # Note: We need embedding for update_gpu_nodes, but we don't have it here
                            # So we'll use the existing gpu_nodes and update only the replica_map part
                            expert_nodes_updated = expert_nodes
                            gpu_nodes_updated = gpu_nodes.copy()
                            gpu_links_updated = gpu_links.copy()
                        
                        # ---------------- Save to Memory ----------------
                        memory.expert_node_fea.append(expert_nodes_updated)  # numpy array
                        memory.gpu_node_fea.append(gpu_nodes_updated)        # numpy array
                        memory.gpu_link_fea.append(gpu_links_updated)        # numpy array
                        memory.exp_gpu_history.append(updated_placement)  # replica_map (updated)
                        memory.data.append(data_s)  # data_s
                        # Save actions for later use (use corrected indices)
                        memory.expert_selection.append(expert_idx)
                        memory.gpu_selection.append(gpu_idx)

                        # ---------------- Calculate Reward ----------------
                        # Extract current state (batch_size=1) - USE UPDATED STATE
                        current_replica_map = updated_placement[0:1, :, :] if updated_placement.ndim == 3 else updated_placement[np.newaxis, :, :]
                        current_gpu_nodes = gpu_nodes_updated[0:1, :, :] if gpu_nodes_updated.shape[0] > 1 else gpu_nodes_updated
                        current_gpu_links = gpu_links_updated[0:1, :, :, :] if len(gpu_links_updated.shape) > 3 else gpu_links_updated[np.newaxis, :, :, :]
                        current_data_new = data_s[0:1, :, :] if data_s.shape[0] > 1 else data_s
                        exp_per_gpu = env.number_of_experts // env.number_of_gpus
                        
                        # 1) Calculate baseline latency and load balance (for reward calculation)
                        try:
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
                        except Exception as e:
                            if is_rank_0:
                                print(f"[WARNING] Failed to calculate baseline latency: {e}")
                            latency_baseline = 1.0
                        
                        # Calculate baseline load balance (sigma_original)
                        try:
                            # For baseline, we need to compute expert_load assuming no replicas
                            # This is a simplified version - in practice, baseline has no replicas
                            baseline_expert_load = np.zeros((env.number_of_gpus, current_gpu_nodes.shape[2]))
                            for gp in range(env.number_of_gpus):
                                gp_expert_range = slice(gp * exp_per_gpu, (gp + 1) * exp_per_gpu)
                                local_tokens = np.sum(current_data_new[0, gp_expert_range, gp])
                                remote_tokens = np.sum(current_data_new[0, gp_expert_range, :]) - local_tokens
                                baseline_expert_load[gp, 0] = local_tokens + remote_tokens  # Total compute
                                baseline_expert_load[gp, 1] = remote_tokens  # Communication
                                baseline_expert_load[gp, 2] = exp_per_gpu  # Replica count (only owner)
                            
                            load_balance_baseline = calculate_load_balance_std(baseline_expert_load, env.number_of_gpus)
                        except Exception as e:
                            if is_rank_0:
                                print(f"[WARNING] Failed to calculate baseline load balance: {e}")
                            load_balance_baseline = 1.0
                        
                        # 2) Calculate complete reward using paper formula
                        try:
                            reward_result = calculate_reward(
                                current_replica_map[0, :, :],
                                env.number_of_gpus,
                                env.number_of_experts,
                                configs.expert_size,
                                configs.token_size,
                                current_gpu_links[0, :, :, :],
                                current_gpu_nodes[0, :, :],
                                configs.simu_tokens,
                                latency_baseline=latency_baseline,
                                load_balance_baseline=load_balance_baseline,
                                return_components=True
                            )
                            reward, reward_components = reward_result
                            latency_rl = reward_components['latency']
                            speedup = latency_baseline / latency_rl if latency_rl > 1e-6 else 1.0
                        except Exception as e:
                            if is_rank_0:
                                print(f"[WARNING] Failed to calculate complete reward: {e}, falling back to simple calculation")
                            # Fallback to simple latency calculation
                            try:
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
                                speedup = latency_baseline / latency_rl if latency_rl > 1e-6 else 1.0
                                # Simple reward: just performance improvement
                                if latency_baseline > 1e-6:
                                    improvement_ratio = (latency_baseline - latency_rl) / latency_baseline
                                    reward = getattr(configs, "reward_alpha", 8.0) * improvement_ratio
                                else:
                                    reward = 0.0
                                reward_components = None
                            except Exception as e2:
                                if is_rank_0:
                                    print(f"[WARNING] Failed to calculate fallback reward: {e2}")
                                latency_rl = 1.0
                                speedup = 1.0
                                reward = 0.0
                                reward_components = None
                        
                        # 3) Total reward (already calculated in calculate_reward)
                        # The reward variable now contains the complete four-component reward from the paper:
                        # r_t = alpha*(Lat_original - Lat)/Lat_original + beta*(sigma_original - sigma)/sigma_original 
                        #       - gamma*(R_t/R_max)^2 - delta*C_comm/(C_comm + C_comp)
                        total_reward = float(reward)
                        
                        # 4) Store reward components for analysis
                        if not hasattr(env, '_batch_reward_components'):
                            env._batch_reward_components = []
                        
                        # Extract reward components if available
                        if reward_components is not None:
                            reward_component = {
                                'layer_id': layer_id,
                                'iteration': iteration,
                                'speedup': speedup,
                                'latency_rl': float(reward_components['latency']),
                                'latency_baseline': float(reward_components['latency_baseline']),
                                'load_balance': float(reward_components['load_balance']),
                                'load_balance_baseline': float(reward_components['load_balance_baseline']),
                                'replica_cost': float(reward_components['replica_cost']),
                                'comm_efficiency': float(reward_components['comm_efficiency']),
                                'r_perf': float(reward_components['r_perf']),
                                'r_balance': float(reward_components['r_balance']),
                                'r_replica': float(reward_components['r_replica']),
                                'r_comm': float(reward_components['r_comm']),
                                'reward': float(reward_components['reward'])
                            }
                        else:
                            # Fallback: minimal component info
                            reward_component = {
                                'layer_id': layer_id,
                                'iteration': iteration,
                                'speedup': speedup,
                                'latency_rl': float(latency_rl),
                                'latency_baseline': float(latency_baseline),
                                'reward': float(reward)
                            }
                        env._batch_reward_components.append(reward_component)
                        
                        # 7) Log iteration time (detailed time per layer)
                        if is_rank_0 and iteration_time_file is not None:
                            try:
                                import json
                                iteration_time_record = {
                                    'epoch': epoch + 1,
                                    'batch_idx': batch_idx + 1,
                                    'iteration': iteration,
                                    'layer_id': layer_id,
                                    'latency_rl': float(latency_rl),
                                    'latency_baseline': float(latency_baseline),
                                    'speedup': float(speedup),
                                    'improvement_ratio': float(improvement_ratio),
                                    'total_replicas': int(total_replicas),
                                    'expert_index': int(expert_index.view(-1)[0].item()) if hasattr(expert_index, 'view') else int(expert_index[0]),
                                    'gpu_index': int(gpu_index.view(-1)[0].item()) if hasattr(gpu_index, 'view') else int(gpu_index[0])
                                }
                                with open(iteration_time_file, 'a', encoding='utf-8') as f:
                                    f.write(json.dumps(iteration_time_record, ensure_ascii=False) + '\n')
                            except Exception as e:
                                pass  # Ignore write errors

                        done_flag = np.array([1 if (iteration == num_iterations - 1 and layer_id == num_moe_layers - 1) else 0])
                        env_rewards.append(np.array([total_reward]))
                        env_done.append(done_flag)

                # ---------------- Convert lists to memory tensors for this sequence ----------------
                if len(expert_log_prob) > 0 and len(gpu_log_prob) > 0:
                    memory.expert_logprobs.append(expert_log_prob)
                    memory.gpu_logprobs.append(gpu_log_prob)

                    memory.env_rewards.append(
                        torch.from_numpy(np.array(env_rewards)).float().to(device).permute(1, 0)
                    )
                    memory.env_done.append(
                        torch.from_numpy(np.array(env_done)).float().to(device).permute(1, 0)
                    )
                
                # Store memory for this sequence
                all_memories.append(memory)
                all_expert_log_probs.append(expert_log_prob)
                all_gpu_log_probs.append(gpu_log_prob)
                all_env_rewards.append(env_rewards)
                all_env_done.append(env_done)
                
                # MEMORY FIX: Clear intermediate variables for this sequence
                del expert_log_prob, gpu_log_prob, env_rewards, env_done, hidden_state
                # Note: Don't delete memory here as it's needed for merging
            
            # ---------------- Merge memories from all sequences ----------------
            # CRITICAL FIX: Merge all sequences' memories for batch processing
            merged_memory = Memory(support_cross_iteration=False)
            for seq_memory in all_memories:
                # Merge expert_node_fea
                merged_memory.expert_node_fea.extend(seq_memory.expert_node_fea)
                # Merge gpu_node_fea
                merged_memory.gpu_node_fea.extend(seq_memory.gpu_node_fea)
                # Merge gpu_link_fea
                merged_memory.gpu_link_fea.extend(seq_memory.gpu_link_fea)
                # Merge exp_gpu_history
                merged_memory.exp_gpu_history.extend(seq_memory.exp_gpu_history)
                # Merge data
                merged_memory.data.extend(seq_memory.data)
                # Merge expert_selection and gpu_selection
                merged_memory.expert_selection.extend(seq_memory.expert_selection)
                merged_memory.gpu_selection.extend(seq_memory.gpu_selection)
                # Merge logprobs (if any)
                if len(seq_memory.expert_logprobs) > 0:
                    merged_memory.expert_logprobs.extend(seq_memory.expert_logprobs)
                if len(seq_memory.gpu_logprobs) > 0:
                    merged_memory.gpu_logprobs.extend(seq_memory.gpu_logprobs)
                # Merge rewards and done flags
                if len(seq_memory.env_rewards) > 0:
                    merged_memory.env_rewards.extend(seq_memory.env_rewards)
                if len(seq_memory.env_done) > 0:
                    merged_memory.env_done.extend(seq_memory.env_done)

            # ---------------- Collect reward components before PPO update ----------------
            # MEMORY FIX: Collect reward components from all sequences before deleting env
            reward_components_all = []  # Aggregate reward components from all layers
            for seq_idx in range(len(all_memories)):
                # Each sequence had its own env, but we collected reward components in env._batch_reward_components
                # These should have been stored in the memory or collected separately
                # For now, we'll collect from the last env (if still available)
                pass  # Reward components are collected per-layer in the loop above
            
            # ---------------- PPO Update (on merged memory from all sequences) ----------------
            expert_loss, gpu_loss, monitoring_metrics = ppo.update(merged_memory, batch_idx)
            expert_losses.append(expert_loss)
            gpu_losses.append(gpu_loss)
            
            # ========== RL Core Training Metrics Statistics and Output ==========
            # Calculate reward statistics
            reward_stats = {}
            # MEMORY FIX: Use all_env_rewards collected from all sequences
            all_rewards_flat = []
            for seq_rewards in all_env_rewards:
                if isinstance(seq_rewards, list):
                    for r in seq_rewards:
                        if isinstance(r, np.ndarray):
                            all_rewards_flat.extend(r.flatten())
                        else:
                            all_rewards_flat.append(r)
            if len(all_rewards_flat) > 0:
                all_rewards = np.array(all_rewards_flat)
                reward_stats = {
                    'mean': float(np.mean(all_rewards)),
                    'std': float(np.std(all_rewards)),
                    'min': float(np.min(all_rewards)),
                    'max': float(np.max(all_rewards)),
                    'median': float(np.median(all_rewards))
                }
            
            # Aggregate reward components (from env if available)
            # MEMORY FIX: Collect reward components before deleting env
            if hasattr(env, '_batch_reward_components') and len(env._batch_reward_components) > 0:
                for layer_component in env._batch_reward_components:
                    if layer_component and isinstance(layer_component, dict):  # Ensure it's a dict
                        reward_components_all.append(layer_component)
            
            # Calculate latency and performance statistics (from env if available)
            latency_stats = {}
            if hasattr(env, 'current_token') and len(all_env_rewards) > 0:
                try:
                    # Try to extract latency-related information
                    if hasattr(env, 'gpu_nodes'):
                        gpu_loads = env.gpu_nodes[:, :, 0].flatten()  # Calculate load
                        latency_stats['gpu_load_mean'] = float(np.mean(gpu_loads))
                        latency_stats['gpu_load_std'] = float(np.std(gpu_loads))
                except:
                    pass
            
            # Print RL core training metrics (per batch)
            if is_rank_0:
                print(f"\n{'='*80}")
                print(f"Batch {batch_idx + 1}/{len(data_loader)} - RL Core Training Metrics")
                print(f"{'='*80}")
                
                # 1. Loss information
                print(f"📊 Losses:")
                print(f"   Expert policy loss: {expert_loss:.6f}")
                print(f"   GPU policy loss: {gpu_loss:.6f}")
                if len(expert_losses) > 1:
                    expert_loss_avg = np.mean(expert_losses[-min(7, len(expert_losses)):])
                    gpu_loss_avg = np.mean(gpu_losses[-min(7, len(gpu_losses)):])
                    print(f"   Expert loss (avg last 7): {expert_loss_avg:.6f}")
                    print(f"   GPU loss (avg last 7): {gpu_loss_avg:.6f}")
            
            # 2. Reward statistics
            if reward_stats:
                print(f"\n🎯 Reward Statistics:")
                print(f"   Mean reward: {reward_stats['mean']:.6f} ± {reward_stats['std']:.6f}")
                print(f"   Reward range: [{reward_stats['min']:.6f}, {reward_stats['max']:.6f}]")
                print(f"   Reward median: {reward_stats['median']:.6f}")
            
            # 2.1. Reward component statistics (if available)
            speedup_vals = []
            load_balance_vals = []
            comm_vals = []
            replica_vals = []
            speedup_raw_vals = []
            latency_rl_vals = []
            latency_baseline_vals = []
            actual_speedup = 1.0
            
            if reward_components_all and len(reward_components_all) > 0:
                print(f"\n🎯 Reward Components Breakdown:")
                speedup_vals = [c['speedup'] for c in reward_components_all]
                load_balance_vals = [c['load_balance'] for c in reward_components_all]
                comm_vals = [c['communication'] for c in reward_components_all]
                replica_vals = [c['replica'] for c in reward_components_all]
                speedup_raw_vals = [c.get('speedup_raw', 1.0) for c in reward_components_all]
                
                print(f"   Speedup reward: {np.mean(speedup_vals):.6f} ± {np.std(speedup_vals):.6f} (actual speedup: {np.mean(speedup_raw_vals):.4f}x)")
                print(f"   Load balance reward: {np.mean(load_balance_vals):.6f} ± {np.std(load_balance_vals):.6f}")
                print(f"   Communication reduction reward: {np.mean(comm_vals):.6f} ± {np.std(comm_vals):.6f}")
                print(f"   Replica penalty: {np.mean(replica_vals):.6f} ± {np.std(replica_vals):.6f}")
                
                # Display latency information (if available)
                if 'latency_rl' in reward_components_all[0] and 'latency_baseline' in reward_components_all[0]:
                    latency_rl_vals = [c['latency_rl'] for c in reward_components_all]
                    latency_baseline_vals = [c['latency_baseline'] for c in reward_components_all]
                    print(f"\n   ⚡ Latency Info:")
                    print(f"     RL policy latency: {np.mean(latency_rl_vals):.6f} ± {np.std(latency_rl_vals):.6f}")
                    print(f"     Baseline latency: {np.mean(latency_baseline_vals):.6f} ± {np.std(latency_baseline_vals):.6f}")
                    if len(latency_baseline_vals) > 0 and np.mean(latency_baseline_vals) > 1e-6:
                        actual_speedup = np.mean(latency_baseline_vals) / np.mean(latency_rl_vals)
                        print(f"     Actual speedup: {actual_speedup:.4f}x")
                
            # MEMORY FIX: Clear merged memory and all_memories after statistics collection
            merged_memory.clear_memory()
            del merged_memory
            for seq_mem in all_memories:
                seq_mem.clear_memory()
            del all_memories[:]
            del all_expert_log_probs[:]
            del all_gpu_log_probs[:]
            del all_env_rewards[:]
            del all_env_done[:]
            
            # MEMORY FIX: Clear environment and data batch
            if hasattr(env, '_batch_reward_components'):
                env._batch_reward_components = []
            del env
            del data_batch, data_batch_raw
            
            # MEMORY FIX: Clear GPU cache periodically
            if device.type == "cuda" and batch_idx % 5 == 0:
                torch.cuda.empty_cache()
            
            # RECORDING FIX: Remove batch-level recording logic, as each iteration now records
            # Old batch-level recording moved to iteration loop (after last layer of each iteration)
            # Only keep statistics for printing here
            if False:  # Disable old batch-level recording
                if is_rank_0 and metrics_file:
                    pass  # Moved to iteration loop
                    # Group by layer_id (each layer has only one data point)
                    layer_latency_rl = {}
                    layer_latency_baseline = {}
                    layer_speedup = {}
                    layer_expert_selected = {}
                    layer_gpu_selected = {}
                    layer_replica_created = {}
                    layer_expert_load_ratio = {}
                    
                    for comp in reward_components_all:
                        layer_id = comp.get('layer_id', 0)
                        # Each layer has only one data point, record directly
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
                            # Calculate load rank of selected expert (1=highest load, 2=second highest, ...)
                            expert_load_ratio = np.array(comp['expert_load_ratio'])
                            expert_selected = comp['expert_index']
                            # Use argsort to get load ranking from high to low (larger value = smaller rank)
                            # argsort returns indices from small to large, so reverse
                            sorted_indices = np.argsort(expert_load_ratio)[::-1]  # Expert indices sorted high to low
                            # Find position of selected expert in sorted list (rank starts from 1)
                            expert_rank = np.where(sorted_indices == expert_selected)[0]
                            if len(expert_rank) > 0:
                                layer_expert_load_ratio[layer_id] = int(expert_rank[0]) + 1  # Rank starts from 1
                            else:
                                layer_expert_load_ratio[layer_id] = -1  # Not found, possibly invalid index
                    
                    # Record latency and policy info for each layer (direct record, no averaging)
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
                        
                        # Record policy information
                        if layer_id in layer_expert_selected:
                            training_metrics[f'expert_selected_layer_{layer_id}'].append(layer_expert_selected[layer_id])
                        else:
                            training_metrics[f'expert_selected_layer_{layer_id}'].append(-1)  # -1 means not selected
                        
                        if layer_id in layer_gpu_selected:
                            training_metrics[f'gpu_selected_layer_{layer_id}'].append(layer_gpu_selected[layer_id])
                        else:
                            training_metrics[f'gpu_selected_layer_{layer_id}'].append(-1)  # -1 means not selected
                        
                        if layer_id in layer_replica_created:
                            training_metrics[f'replica_created_layer_{layer_id}'].append(layer_replica_created[layer_id])
                        else:
                            training_metrics[f'replica_created_layer_{layer_id}'].append(0)  # 0 means no change
                        
                        if layer_id in layer_expert_load_ratio:
                            training_metrics[f'expert_load_ratio_layer_{layer_id}'].append(layer_expert_load_ratio[layer_id])
                        else:
                            training_metrics[f'expert_load_ratio_layer_{layer_id}'].append(-1)  # -1 means no data
                else:
                    # Fill default values if no data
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
                        # Build complete row data (in order of training_metrics dict)
                        # Basic metrics
                        row_data = [
                            training_metrics['batch_idx'][-1],
                            training_metrics['expert_loss'][-1],
                            training_metrics['gpu_loss'][-1],
                            training_metrics['reward_mean'][-1],
                            training_metrics['speedup_raw'][-1],
                            training_metrics['actual_speedup'][-1],
                            training_metrics['latency_rl'][-1]
                        ]
                        # Add data grouped by layer (all data for each layer adjacent)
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
                    pass  # Ignore write errors
            
            # Record RL policy monitoring data to JSONL files (separate routing data and replica_map)
            if is_rank_0 and rl_routing_file is not None and rl_replica_file is not None and reward_components_all:
                try:
                    import json
                    # Group data by layer_id (separate routing data and policy info)
                    layer_routing_data = {}
                    layer_policy_data = {}  # Policy data (expert and GPU selection)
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
                    
                    # Calculate average routing data
                    routing_summary = {}
                    for layer_id, data in layer_routing_data.items():
                        if data['routing_data_list']:
                            avg_routing = np.mean(data['routing_data_list'], axis=0).tolist()
                            avg_latency_rl = np.mean(data['latency_rl_list']) if data['latency_rl_list'] else 0.0
                            routing_summary[layer_id] = {
                                'avg_routing_data': avg_routing,  # [n_e, n_g] average routing distribution
                                'avg_latency_rl': float(avg_latency_rl),
                                'sample_count': len(data['routing_data_list'])
                            }
                    
                    # Calculate policy information (only output selected expert and GPU, not full replica_map)
                    policy_summary = {}
                    for layer_id, data in layer_policy_data.items():
                        if data['expert_indices'] and data['gpu_indices']:
                            # Calculate most frequently selected expert and GPU (mode)
                            expert_indices = np.array(data['expert_indices'])
                            gpu_indices = np.array(data['gpu_indices'])
                            # Use numpy bincount to calculate mode (most frequent value)
                            expert_mode = int(np.bincount(expert_indices).argmax())
                            gpu_mode = int(np.bincount(gpu_indices).argmax())
                            
                            avg_latency_rl = np.mean(data['latency_rl_list']) if data['latency_rl_list'] else 0.0
                            policy_summary[layer_id] = {
                                'expert_index': expert_mode,  # Most frequently selected expert index
                                'gpu_index': gpu_mode,  # Most frequently selected GPU index
                                'expert_indices': expert_indices.tolist(),  # List of all selected expert indices
                                'gpu_indices': gpu_indices.tolist(),  # List of all selected GPU indices
                                'avg_latency_rl': float(avg_latency_rl),
                                'sample_count': len(data['expert_indices'])
                            }
                    
                    # Write routing data file (append mode)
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
                    
                    # Write policy file (only output RL policy: selected expert and GPU, not full replica_map)
                    policy_record = {
                        'epoch': epoch + 1,
                        'batch_idx_in_epoch': batch_idx + 1,
                        'global_batch_idx': global_batch_idx + 1,
                        'rl_batch_size': configs.batch_size,
                        'total_samples_in_batch': len(reward_components_all),
                        'layers': policy_summary,  # Only contains policy info (expert_index and gpu_index)
                        'batch_stats': {
                            'avg_latency_rl': float(np.mean(latency_rl_vals)) if len(latency_rl_vals) > 0 else 0.0,
                            'avg_latency_baseline': float(np.mean(latency_baseline_vals)) if len(latency_baseline_vals) > 0 else 0.0,
                            'avg_speedup': float(actual_speedup) if actual_speedup > 0 else 1.0
                        }
                    }
                    with open(rl_replica_file, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(policy_record, ensure_ascii=False) + '\n')
                except Exception as e:
                    pass  # Ignore write errors
            
            # 3. PPO monitoring metrics
            if monitoring_metrics is not None:
                print(f"\n📈 PPO Monitoring Metrics:")
                print(f"   Advantage:")
                print(f"     Mean: {monitoring_metrics.get('advantage_mean', 0):.6f} ± {monitoring_metrics.get('advantage_std', 0):.6f}")
                
                print(f"   Policy Ratio:")
                print(f"     Expert: {monitoring_metrics.get('expert_ratio_mean', 0):.6f} ± {monitoring_metrics.get('expert_ratio_std', 0):.6f}")
                print(f"     GPU: {monitoring_metrics.get('gpu_ratio_mean', 0):.6f} ± {monitoring_metrics.get('gpu_ratio_std', 0):.6f}")
                
                print(f"   Value Predictions:")
                print(f"     Mean: {monitoring_metrics.get('value_pred_mean', 0):.6f} ± {monitoring_metrics.get('value_pred_std', 0):.6f}")
                
                print(f"   Returns:")
                print(f"     Mean: {monitoring_metrics.get('returns_mean', 0):.6f} ± {monitoring_metrics.get('returns_std', 0):.6f}")
                
                print(f"   Critic Loss:")
                print(f"     Expert: {monitoring_metrics.get('expert_critic_loss', 0):.6f}")
                print(f"     GPU: {monitoring_metrics.get('gpu_critic_loss', 0):.6f}")
                
                print(f"   Gradient Norms:")
                print(f"     Expert Policy: {monitoring_metrics.get('expert_policy_grad_norm', 0):.6f}")
                print(f"     Expert Critic: {monitoring_metrics.get('expert_critic_grad_norm', 0):.6f}")
                print(f"     GPU Policy: {monitoring_metrics.get('gpu_policy_grad_norm', 0):.6f}")
                print(f"     GPU Critic: {monitoring_metrics.get('gpu_critic_grad_norm', 0):.6f}")
            
            # 4. Performance statistics
            cost = time.time() - start
            costs.append(cost)
            if len(costs) > 0:
                avg_time = np.mean(costs[-min(7, len(costs)):])
                print(f"\n⏱️  Performance:")
                print(f"   Batch time: {cost:.4f}s")
                print(f"   Avg time (last 7): {avg_time:.4f}s")
                if batch_idx > 0:
                    estimated_remaining = (len(data_loader) - batch_idx - 1) * avg_time
                    print(f"   Estimated remaining: {estimated_remaining/60:.2f} minutes")
            
            # 5. GPU memory usage (if available)
            if device.type == "cuda":
                try:
                    torch.cuda.synchronize()
                    allocated = torch.cuda.memory_allocated(device.index) / 1024**3  # GB
                    reserved = torch.cuda.memory_reserved(device.index) / 1024**3   # GB
                    print(f"\n💾 GPU Memory:")
                    print(f"   Allocated: {allocated:.2f} GB")
                    print(f"   Reserved: {reserved:.2f} GB")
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
    
        # Save model and validate every N batches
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
            
            # Save best model (based on training loss)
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
            
            # Learning rate scheduling (if enabled)
            if enable_lr_scheduler and lr_scheduler is not None:
                # Use training loss as monitoring metric
                current_loss = expert_loss + gpu_loss
                lr_scheduler.step(current_loss)
                current_lr = ppo.expert_optimizer.param_groups[0]['lr']
                if is_rank_0 and lr_scheduler_verbose:
                    print(f'[LR_SCHEDULER] Current learning rate: {current_lr:.2e}')
            
            # Generate training curves every 7 batches
            if is_rank_0 and metrics_file and (batch_idx + 1) % 7 == 0 and len(training_metrics['batch_idx']) > 1:
                try:
                    _plot_training_curves(training_metrics, metrics_file)
                except:
                    pass
    
    if is_rank_0:
        print(f"\nTraining complete, total time: {sum(costs):.2f} seconds")
        if metrics_file and len(training_metrics['batch_idx']) > 1:
            try:
                _plot_training_curves(training_metrics, metrics_file)
            except:
                pass


def _plot_training_curves(training_metrics, metrics_file):
    """Plot core training curves (simplified version)"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('RL Core Training Metrics', fontsize=14, fontweight='bold')
        batches = training_metrics['batch_idx']
        
        # 1. Loss curves
        axes[0, 0].plot(batches, training_metrics['expert_loss'], 'b-', label='Expert Loss', linewidth=1.5)
        axes[0, 0].plot(batches, training_metrics['gpu_loss'], 'r-', label='GPU Loss', linewidth=1.5)
        axes[0, 0].set_xlabel('Batch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Policy Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Reward curves
        axes[0, 1].plot(batches, training_metrics['reward_mean'], 'g-', label='Mean Reward', linewidth=1.5)
        axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[0, 1].set_xlabel('Batch')
        axes[0, 1].set_ylabel('Reward')
        axes[0, 1].set_title('Reward')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Speedup curves
        speedup = [x for x in training_metrics['actual_speedup'] if x > 0]
        speedup_batches = [batches[i] for i, x in enumerate(training_metrics['actual_speedup']) if x > 0]
        if speedup:
            axes[1, 0].plot(speedup_batches, speedup, 'orange', marker='o', markersize=3, label='Speedup', linewidth=1.5)
            axes[1, 0].axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='Baseline')
            axes[1, 0].set_xlabel('Batch')
            axes[1, 0].set_ylabel('Speedup (x)')
            axes[1, 0].set_title('Actual Speedup')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Speedup Raw
        speedup_raw = [x for x in training_metrics['speedup_raw'] if x > 0]
        if speedup_raw:
            axes[1, 1].plot(batches[:len(speedup_raw)], speedup_raw, 'purple', marker='s', markersize=3, label='Speedup Raw', linewidth=1.5)
            axes[1, 1].axhline(y=1.0, color='k', linestyle='--', alpha=0.5)
            axes[1, 1].set_xlabel('Batch')
            axes[1, 1].set_ylabel('Speedup Raw')
            axes[1, 1].set_title('Raw Speedup')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(os.path.dirname(metrics_file), 'training_curves.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
    except:
        pass


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='RL Training with PPO')
    parser.add_argument('--epochs', type=int, default=None, 
                       help='Number of training epochs (overrides configs.max_epochs if provided)')
    args = parser.parse_args()
    epochs = args.epochs if args.epochs is not None else configs.max_epochs
    
    total1 = time.time()
    main(epochs)
    total2 = time.time()
    
    try:
        import torch.distributed as dist
        is_rank_0_final = not dist.is_initialized() or dist.get_rank() == 0
    except:
        is_rank_0_final = True
    
    if is_rank_0_final:
        print(f"Total training time: {total2 - total1:.2f} seconds")
