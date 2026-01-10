import numpy as np
import torch
import torch.distributed
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import torch
import time
import os
import sys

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
    def __init__(self):
        self.data = []  # token trace log
        self.expert_node_fea = []  # expert node
        self.expert_link_fea = []  # expert link
        self.expert_selection = []  # expert act
        self.mask_expert = []
        self.expert_logprobs = []  # expert entropy
        
        self.gpu_node_fea = []  # gpu node
        self.gpu_link_fea = []  # gpu link
        self.gpu_selection = []  # gpu act
        self.mask_gpu = []
        self.gpu_logprobs = []  # gpu entropy
        
        self.exp_gpu_history = []  # replica map
        self.env_rewards = []  # rewards
        self.env_done = []
        self.values_expert = []  # expert critic value predictions
        self.values_gpu = []  # gpu critic value predictions
        self.update_nodes = []  # precomputed update_nodes (to avoid recomputation in update phase)
        self.update_links = []  # precomputed update_links (to avoid recomputation in update phase)
    
    def clear_memory(self):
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
        del self.values_expert[:]
        del self.values_gpu[:]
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
        self.mlp = MLPtanh(input_dim * 2, hidden_dim, output_dim, num_layers)
        if INIT:
            initialize_weights(self)

    def forward(self, h_node, h_global,old_policy):
        h_global_expanded = h_global.unsqueeze(1).expand(-1, h_node.size(1), -1)
        h_combined = torch.cat([h_node, h_global_expanded], dim=-1)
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
        
        # Incorporate expert selection confidence if available
        # 优化：简化处理，去掉double numpy conversion（减少CPU↔GPU转换开销）
        if expert_confidence is not None:
            # expert_confidence: [batch_size, 1] - confidence score for selected expert
            # 直接detach + clone，避免不必要的numpy转换
            expert_confidence = expert_confidence.detach().clone().requires_grad_(False)
            # Process expert confidence
            expert_conf_embedding = self.expert_confidence_processor(expert_confidence)  # [batch_size, hidden_dim // 2]
            # Expand to match GPU node dimension: [batch_size, n_g, hidden_dim // 2]
            n_g = h_gp_node.shape[1]
            batch_size = expert_conf_embedding.shape[0]
            expert_conf_embedding_expanded = expert_conf_embedding.unsqueeze(1).repeat(1, n_g, 1)  # [batch_size, n_g, hidden_dim // 2]
            # Concatenate GPU embeddings with expert confidence
            h_gp_node_with_conf = torch.cat([h_gp_node, expert_conf_embedding_expanded], dim=-1)  # [batch_size, n_g, gpu_output_dim + hidden_dim // 2]
            # Add to global embedding: use original embedding (before expansion) to compute global mean
            # expert_conf_embedding is [batch_size, hidden_dim // 2], mean(dim=0) gives [hidden_dim // 2]
            expert_conf_global = expert_conf_embedding.mean(dim=0).unsqueeze(0).repeat(batch_size, 1)  # [batch_size, hidden_dim // 2]
            h_gp_global_with_conf = torch.cat([h_gp_global, expert_conf_global], dim=-1)  # [batch_size, gpu_output_dim + hidden_dim // 2]
        else:
            h_gp_node_with_conf = h_gp_node
            h_gp_global_with_conf = h_gp_global
        
        gp_probs = self.gp_decoder(h_gp_node_with_conf, h_gp_global_with_conf, old_policy)
        distribution = torch.distributions.Categorical(gp_probs)
        # 使用torch.rand替代random.random，避免import开销，且自动在正确device上
        if configs.epsilon > 0 and torch.rand(1, device=gp_probs.device).item() <= configs.epsilon:
            gp_index = distribution.sample()
        else:
            gp_index = torch.argmax(gp_probs, dim=1)
        return distribution.log_prob(gp_index), gp_index, gp_probs

        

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
        
        self.gpu_optimizer = torch.optim.Adam(
            list(self.gpu_policy.parameters()) + list(self.gpu_critic.parameters()),
            lr=lr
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
        self.max_grad_norm = 0.5
        
        # GAE parameters
        self.gae_lambda = 0.95  # GAE lambda parameter
        
        # Running statistics for advantage monitoring (optional, for logging/debugging only)
        self.advantage_mean = 0.0
        self.advantage_std = 1.0
        self.advantage_count = 0
        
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
            
            # Normalize advantages across all trajectories in current batch
            expert_batch_mean = expert_advantages_all.mean()
            expert_batch_std = expert_advantages_all.std() + 1e-8
            expert_advantages_all = ((expert_advantages_all - expert_batch_mean) / expert_batch_std).clone()
            
            gpu_batch_mean = gpu_advantages_all.mean()
            gpu_batch_std = gpu_advantages_all.std() + 1e-8
            gpu_advantages_all = ((gpu_advantages_all - gpu_batch_mean) / gpu_batch_std).clone()
            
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
                gpu_prob, gpu_index, gp_prob = self.gpu_policy(
                    gp_nodes=gpu_update_nodes, 
                    gp_links=gpu_update_links, 
                    old_policy=False,
                    expert_confidence=expert_confidence  # [batch_size, 1]
                )
                # Clone outputs immediately to break view connections
                gpu_index = gpu_index.clone().detach()  # [seq_len] - break view connection
                gp_prob = gp_prob.clone()  # [seq_len, n_g*2] - independent copy
                gpu_prob = gpu_prob.clone()  # [seq_len] - independent copy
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
            
            # Sum critic losses (non-inplace)
            expert_critic_loss = sum(expert_critic_loss_list)
            gpu_critic_loss = sum(gpu_critic_loss_list)
            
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
            expert_policy_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.expert_policy.parameters(), max_norm=self.max_grad_norm
            )
            expert_critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.expert_critic.parameters(), max_norm=self.max_grad_norm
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
            gpu_policy_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.gpu_policy.parameters(), max_norm=self.max_grad_norm
            )
            gpu_critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.gpu_critic.parameters(), max_norm=self.max_grad_norm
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
    """Main training function"""
    # CRITICAL: Set device FIRST, before any other operations
    # This ensures all subsequent operations use the correct GPU
    if configs.device.startswith("cuda:"):
        device_id = int(configs.device.split(":")[1])
        if torch.cuda.is_available() and device_id < torch.cuda.device_count():
            torch.cuda.set_device(device_id)
            print(f"[INIT] Set CUDA device to {device_id} before any operations")
    
    # Check if running on rank 0 (for distributed training)
    try:
        import torch.distributed as dist
        is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
    except:
        # If distributed is not available, assume rank 0
        is_rank_0 = True
    
    try:
        from .uniform_instance import Regular_Dataset
        from .Simulate_Env import Simulate_Env
        from .validation import validate
        from .agent_utils import update_gpu_nodes, update_gpu_links, calculate_average_except_one
    except ImportError:
        # 直接导入模块文件，避免触发 __init__.py
        current_dir = os.path.dirname(os.path.abspath(__file__))
        import importlib.util
        
        # 确保 Params 模块已加载（其他模块可能需要它）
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
        
        spec_val = importlib.util.spec_from_file_location("fmoe.validation", os.path.join(current_dir, "validation.py"))
        validation = importlib.util.module_from_spec(spec_val)
        validation.__package__ = 'fmoe'
        validation.__name__ = 'fmoe.validation'
        sys.modules['fmoe.validation'] = validation
        spec_val.loader.exec_module(validation)
        validate = validation.validate
        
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
    from copy import deepcopy
    from tqdm import tqdm
    
    log = []
    # CRITICAL: Handle CUDA_VISIBLE_DEVICES environment variable
    # If CUDA_VISIBLE_DEVICES is set, PyTorch will remap GPU indices
    # For example, if CUDA_VISIBLE_DEVICES=5, then GPU 5 becomes cuda:0 in PyTorch
    # Note: os is already imported at the top of the file
    cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    if cuda_visible_devices is not None and is_rank_0:
        print(f"[DEVICE] CUDA_VISIBLE_DEVICES={cuda_visible_devices} is set. GPU indices will be remapped.")
    
    # Auto-detect available device or use config device
    # Check if the configured device is available
    if configs.device.startswith("cuda:"):
        device_id = int(configs.device.split(":")[1])
        if torch.cuda.is_available():
            # CRITICAL: If CUDA_VISIBLE_DEVICES is set, the actual device index may be remapped
            # For example, if CUDA_VISIBLE_DEVICES=5, then device_id=5 should use cuda:0
            # But if we want to use GPU 5 and CUDA_VISIBLE_DEVICES is not set, use cuda:5
            # If CUDA_VISIBLE_DEVICES is set, we need to check if device_id matches
            actual_device_count = torch.cuda.device_count()
            
            if cuda_visible_devices is not None:
                # CUDA_VISIBLE_DEVICES is set, GPU indices are remapped
                # Parse the visible devices
                visible_list = [int(x.strip()) for x in cuda_visible_devices.split(',') if x.strip()]
                if device_id in visible_list:
                    # Find the index in the visible list (this becomes cuda:0, cuda:1, etc.)
                    remapped_index = visible_list.index(device_id)
                    device = torch.device(f"cuda:{remapped_index}")
                    torch.cuda.set_device(remapped_index)
                    if is_rank_0:
                        print(f"[DEVICE] GPU {device_id} is remapped to {device} (CUDA_VISIBLE_DEVICES={cuda_visible_devices})")
                else:
                    # Requested GPU is not in visible list, use first available
                    device = torch.device("cuda:0")
                    torch.cuda.set_device(0)
                    if is_rank_0:
                        print(f"[DEVICE] Warning: GPU {device_id} not in CUDA_VISIBLE_DEVICES={cuda_visible_devices}. Using {device} instead.")
            else:
                # CUDA_VISIBLE_DEVICES is not set, use device_id directly
                if device_id < actual_device_count:
                    device = torch.device(configs.device)
                    torch.cuda.set_device(device_id)
                    if is_rank_0:
                        print(f"[DEVICE] Using GPU {device_id} directly (CUDA_VISIBLE_DEVICES not set)")
                else:
                    device = torch.device("cuda:0")
                    torch.cuda.set_device(0)
                    if is_rank_0:
                        print(f"[DEVICE] Warning: GPU {device_id} not available (only {actual_device_count} GPUs). Using cuda:0 instead.")
            
            # Clear any existing cache on this device
            torch.cuda.empty_cache()
        else:
            # Fallback to CPU
            device = torch.device("cpu")
            if is_rank_0:
                print(f"[DEVICE] Warning: CUDA is not available. Using CPU instead.")
    elif configs.device == "cpu":
        device = torch.device("cpu")
    else:
        # Default to cuda:0 if available, else CPU
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")
    
    # CRITICAL: Verify device is set correctly and show current device
    if device.type == "cuda":
        # Double-check: ensure we're on the correct device
        torch.cuda.set_device(device.index)  # Force set device
        current_device = torch.cuda.current_device()
        if is_rank_0:
            print(f"[DEVICE] Requested GPU: {device.index}, Current CUDA device: {current_device}")
            print(f"[DEVICE] GPU {device.index} name: {torch.cuda.get_device_name(device.index)}")
            print(f"[DEVICE] GPU {device.index} memory: {torch.cuda.get_device_properties(device.index).total_memory / 1e9:.2f} GB")
            if current_device != device.index:
                print(f"[DEVICE] WARNING: Device mismatch! Current: {current_device}, Target: {device.index}")
                print(f"[DEVICE] Attempting to fix by setting device to {device.index}...")
                torch.cuda.set_device(device.index)
                current_device = torch.cuda.current_device()
                if current_device != device.index:
                    raise RuntimeError(f"Failed to set device to {device.index}, current device is {current_device}")
                else:
                    print(f"[DEVICE] ✓ Successfully set device to {device.index}")
    
    if is_rank_0:
        print(f"Using device: {device}")
        if device.type == "cuda":
            current_device = torch.cuda.current_device()
            print(f"Final verification - Current CUDA device: {current_device}, Target: {device.index}")
    
    # Update configs.device to the detected device for consistent usage throughout training
    # This ensures all models and tensors use the correct device
    configs.device = str(device)
    
    # init ppo
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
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
         hidden_dim_critic=configs.hidden_dim_critic)
    
    # Move all models to the specified device
    # CRITICAL: Ensure device is set before moving models
    if device.type == "cuda":
        torch.cuda.set_device(device.index)
    
    ppo.expert_policy = ppo.expert_policy.to(device)
    ppo.gpu_policy = ppo.gpu_policy.to(device)
    ppo.old_expert_policy = ppo.old_expert_policy.to(device)
    ppo.old_gpu_policy = ppo.old_gpu_policy.to(device)
    ppo.expert_critic = ppo.expert_critic.to(device)
    ppo.gpu_critic = ppo.gpu_critic.to(device)
    
    # Verify all models are on the correct device
    if is_rank_0 and device.type == "cuda":
        try:
            expert_device = next(ppo.expert_policy.parameters()).device
            gpu_device = next(ppo.gpu_policy.parameters()).device
            if expert_device.index == device.index and gpu_device.index == device.index:
                print(f"✓ All models successfully moved to GPU {device.index}")
            else:
                print(f"⚠ Warning: Models on {expert_device} and {gpu_device}, expected {device}")
        except:
            pass
    
    # 自动加载预训练LSTM权重（如果启用）
    if getattr(configs, 'use_pretrained_predictor', False):
        # 使用与agent_utils相同的导入方式
        try:
            from .utils.weight_transfer import load_and_transfer_weights
        except ImportError:
            # 如果相对导入失败，使用动态导入（与agent_utils一致）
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
                print(f"加载预训练LSTM权重从: {predictor_path}")
                print(f"{'='*60}")
            try:
                transfer_stats = load_and_transfer_weights(predictor_path, ppo.expert_policy, device=str(device))
                # 同步到old_expert_policy（PPO算法需要）
                ppo.old_expert_policy.load_state_dict(ppo.expert_policy.state_dict())
                if is_rank_0:
                    print(f"✓ 预训练权重加载完成")
                    print(f"  - 匹配的权重: {transfer_stats['matched']}")
                    print(f"  - 适配的权重: {transfer_stats['adapted']}")
                    print(f"  - 跳过的权重: {transfer_stats['skipped']}")
                    if transfer_stats['errors']:
                        print(f"  - 错误数量: {len(transfer_stats['errors'])}")
                        for error in transfer_stats['errors'][:3]:  # 只显示前3个错误
                            print(f"    * {error}")
            except Exception as e:
                if is_rank_0:
                    print(f"⚠ 预训练权重加载失败: {e}，继续从头训练")
                    import traceback
                    traceback.print_exc()
        else:
            if is_rank_0:
                print(f"⚠ 预训练权重文件不存在: {predictor_path}，继续从头训练")
    
    # 加载RL训练checkpoint（如果提供）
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
    else:
        if not getattr(configs, 'use_pretrained_predictor', False) and is_rank_0:
            print("Training from scratch (no checkpoint or pretrained weights provided)")
    
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if is_rank_0:
        print(f"Total trainable parameters: Expert={count_parameters(ppo.expert_policy)}, GPU={count_parameters(ppo.gpu_policy)}")
    
    # Load data
    if not configs.use_data:
        if is_rank_0:
            print("Error: use_data must be True. Please set configs.use_data=True and provide data_path")
        return
    
    if is_rank_0:
        print(f"Loading data from: {configs.data_path}")
    data = np.load(configs.data_path)
    if is_rank_0:
        print(f"Data shape: {data.shape}")
        print(f"Target train_step: {configs.train_step}")
        # 检查数据格式：应该是 [num_samples, data_train_step, n_e, n_g]
        if len(data.shape) == 4:
            data_train_step = data.shape[1]
            if data_train_step > configs.train_step:
                if is_rank_0:
                    print(f"[数据适配] 数据序列长度 ({data_train_step}) > 目标长度 ({configs.train_step})，将自动分割数据以充分利用")
            elif data_train_step < configs.train_step:
                if is_rank_0:
                    print(f"[警告] 数据序列长度 ({data_train_step}) < 目标长度 ({configs.train_step})，训练时只会使用 {data_train_step} 步")
    # 传递 target_train_step 参数，让数据集自动适配
    train_dataset = Regular_Dataset(data, target_train_step=configs.train_step)
    train_dataset, validat_dataset = torch.utils.data.random_split(train_dataset, [train_dataset.train_size, train_dataset.val_size])
    
    # dataloader
    data_loader = DataLoader(train_dataset, batch_size=configs.batch_size, shuffle=True)
    valid_loader = DataLoader(validat_dataset, batch_size=configs.batch_size, shuffle=False)
    
    record = 1000000
    
    # PPO execute: data collection & parameter updates
    # init
    memory = Memory()
    
    ppo.old_expert_policy.train()
    ppo.old_gpu_policy.train()
    
    times, losses, rewards2, critic_rewards = [], [], [], []
    start = time.time()
    
    costs = []
    expert_losses, gpu_losses, rewards, critic_loss = [], [], [], []
    
    # ALL episode
    if is_rank_0:
        print(f"Starting training for {epochs} epochs, {len(data_loader)} batches per epoch")
    for batch_idx, batch in enumerate(data_loader):
        env = Simulate_Env(configs.n_e * configs.n_g, configs.n_g)  # 注意：n_e是全局expert数量
        data_batch = batch.numpy()
        # reset for state
        expert_nodes, gpu_links, gpu_nodes, replica_map = env.reset(
            data_batch[:,0,:,:], configs.simu_tokens, configs.expert_size,
            configs.token_size, configs.rnn_hidden_dim
        )
        
        # record action and rewards
        expert_log_prob = []
        gpu_log_prob = []
        env_rewards = []
        env_done = []
        values_expert_list = []  # Store values for each timestep
        values_gpu_list = []  # Store values for each timestep
        hidden_state = None
        
        # Save baseline state from env.reset (ori_history is initialized in reset)
        # We'll use this to calculate baseline latency
        # Use .copy() for numpy arrays instead of deepcopy (more efficient)
        baseline_replica_map_init = env.ori_history.copy() if isinstance(env.ori_history, np.ndarray) else env.ori_history
        
        for state in tqdm(range(0, configs.train_step - 1), desc=f"Batch {batch_idx}"):
            data_s = data_batch[:, state, :, :]  # [batch_size, num_expert, num_gpu]
            data_new = data_batch[:, state + 1, :, :]
            # CRITICAL: Ensure device is set before creating tensors
            if device.type == "cuda":
                torch.cuda.set_device(device.index)
            # Use direct tensor conversion (no need for deepcopy)
            # CRITICAL: Use torch.from_numpy to avoid default device issues, then explicitly move to device
            env_expert_nodes = torch.from_numpy(expert_nodes).to(device=device, dtype=torch.float32).requires_grad_(False)
            t1 = time.time()
            
            # Extract GPU load summary for expert selection
            # GPU load summary: [compute_load, comm_load, replica_count, queue_length] per GPU
            # Aggregate to [batch_size, 4] by taking mean across GPUs
            # gpu_nodes shape: [batch_size, n_g, feature_dim + embedding_dim]
            gpu_nodes_tensor = torch.from_numpy(gpu_nodes).to(device=device, dtype=torch.float32)
            if gpu_nodes_tensor.shape[2] >= 9:  # Check if queue_length (index 8) exists
                gpu_load_summary = gpu_nodes_tensor[:, :, [0, 1, 2, 8]].mean(dim=1)  # [batch_size, 4]
            else:
                # Fallback: use only first 3 features if queue_length not available
                gpu_load_summary = gpu_nodes_tensor[:, :, [0, 1, 2]].mean(dim=1)  # [batch_size, 3]
                # Pad to 4 dimensions if needed
                if gpu_load_summary.shape[1] < 4:
                    padding = torch.zeros(gpu_load_summary.shape[0], 4 - gpu_load_summary.shape[1], 
                                         device=gpu_load_summary.device)
                    gpu_load_summary = torch.cat([gpu_load_summary, padding], dim=1)
            
            # CRITICAL: Ensure hidden_state is on correct device before forward
            if hidden_state is not None:
                if isinstance(hidden_state, tuple):
                    hidden_state = (hidden_state[0].to(device=device), hidden_state[1].to(device=device))
                else:
                    hidden_state = hidden_state.to(device=device)
            else:
                # Ensure device is set if hidden_state is None
                if device.type == "cuda":
                    torch.cuda.set_device(device.index)
            
            expert_prob, expert_index, ep_prob, hidden_state, rnn_output = ppo.old_expert_policy(
                ep_nodes=env_expert_nodes,
                gpu_load_summary=gpu_load_summary,
                hidden_state=hidden_state,
                old_policy=True
            )
            
            # Extract expert selection confidence (probability of selected expert)
            # ep_prob: [batch_size, num_experts] - probability distribution
            # expert_index: [batch_size] - selected expert indices
            expert_confidence = torch.gather(ep_prob, 1, expert_index.unsqueeze(1))  # [batch_size, 1] - confidence for selected expert
            hidden_one = rnn_output.clone().detach().to(device=device).requires_grad_(False)
            del rnn_output
            
            # Fix: Use global expert count (n_e * n_g) instead of local expert count (n_e)
            # The data has shape (batch_size, global_num_experts, num_gpus)
            global_n_e = configs.n_e * configs.n_g
            
            # Get actual batch size from hidden_one (it should match the input batch size)
            actual_bb_size = hidden_one.shape[0] if len(hidden_one.shape) >= 1 else 1
            
            # Ensure hidden_one has the correct shape (batch_size, global_num_expert, rnn_hidden_dim)
            # rnn_output from EXPERT_ACTOR.forward should already be (batch_size, global_num_expert, rnn_hidden_dim)
            # But we need to handle cases where the shape might not match exactly
            if len(hidden_one.shape) != 3:
                # If not 3D, try to reshape based on total elements
                total_elements = hidden_one.numel()
                # Try to infer the shape: (batch_size, num_experts, hidden_dim)
                if total_elements % (global_n_e * configs.rnn_hidden_dim) == 0:
                    inferred_batch_size = total_elements // (global_n_e * configs.rnn_hidden_dim)
                    hidden_one = hidden_one.view(inferred_batch_size, global_n_e, configs.rnn_hidden_dim)
                else:
                    raise RuntimeError(
                        f"Cannot reshape hidden_one from shape {hidden_one.shape} to 3D tensor. "
                        f"Total elements: {total_elements}, Expected to be divisible by {global_n_e * configs.rnn_hidden_dim}."
                    )
            else:
                # Shape is 3D, check if dimensions match
                actual_batch_size, actual_num_experts, actual_hidden_dim = hidden_one.shape
                
                # Check if num_experts matches (this is critical)
                if actual_num_experts != global_n_e:
                    raise RuntimeError(
                        f"hidden_one has wrong number of experts: got {actual_num_experts}, expected {global_n_e}. "
                        f"Shape: {hidden_one.shape}"
                    )
                
                # Adjust hidden_dim if needed (pad or truncate)
                if actual_hidden_dim != configs.rnn_hidden_dim:
                    if actual_hidden_dim < configs.rnn_hidden_dim:
                        # Pad with zeros if actual dimension is smaller
                        padding = torch.zeros(actual_batch_size, global_n_e, configs.rnn_hidden_dim - actual_hidden_dim, 
                                             device=hidden_one.device, dtype=hidden_one.dtype)
                        hidden_one = torch.cat([hidden_one, padding], dim=2)
                    else:
                        # Truncate if actual dimension is larger
                        hidden_one = hidden_one[:, :, :configs.rnn_hidden_dim]
                # If all dimensions match, use hidden_one as-is (no reshape needed)
            # Compute update_nodes and update_links (store for later use in update phase)
            update_nodes = update_gpu_nodes(
                gpu_nodes, expert_index.cpu().numpy(), global_n_e, configs.n_g, 
                replica_map, data_s, hidden_one.cpu().numpy()
            )
            update_links = update_gpu_links(
                gpu_links, expert_index.cpu().numpy(), global_n_e, configs.n_g, 
                replica_map, data_s, configs.token_size, configs.data_size, configs.expert_size
            )
            
            # Store update_nodes and update_links to avoid recomputation in update phase
            # Use numpy array copy (more efficient than deepcopy for numpy arrays)
            memory.update_nodes.append(update_nodes.copy())
            memory.update_links.append(update_links.copy())
            
            # Convert to tensor (use clone instead of deepcopy for efficiency)
            gpu_update_nodes = torch.from_numpy(update_nodes).to(device).requires_grad_(False)
            gpu_update_links = torch.from_numpy(update_links).to(device).requires_grad_(False)
            
            # Pass expert selection confidence to GPU policy
            # expert_confidence was computed earlier when expert was selected
            gpu_prob, gpu_index, gp_prob = ppo.old_gpu_policy(
                gp_nodes=gpu_update_nodes,
                gp_links=gpu_update_links,
                old_policy=True,
                expert_confidence=expert_confidence  # [batch_size, 1]
            )
            
            # Compute value predictions for GAE (before deleting variables, no gradient during collection)
            # Note: Since Simulate_Env has batch_size=1, values are computed for env_idx only
            # but we store one value per data_batch_size for consistency with rewards
            with torch.no_grad():
                # Convert numpy arrays to torch for critic (env state has batch_size=1)
                gpu_nodes_tensor = torch.Tensor(gpu_nodes).to(device)  # [1, n_g, gpu_feature_dim] for env
                
                # Expert value: use mean pooling over experts
                # CRITICAL: mean(dim=1) may create view, so we clone to ensure new tensor
                expert_features_mean = env_expert_nodes.mean(dim=1).clone()  # [1, expert_feature_dim]
                # CRITICAL FIX: Clone first, then reshape to completely break view operations
                # This is the most reliable: clone() creates new tensor, then reshape() operates on the new tensor
                # IMPORTANT: Immediately delete raw outputs to prevent any reference to original [1, 1] tensors
                expert_val_env_raw = ppo.expert_critic(expert_features_mean)  # [1, 1]
                # Clone first to ensure new tensor, then reshape (reshape on cloned tensor is always safe)
                expert_val_env = expert_val_env_raw.clone().reshape(-1)  # [1] - completely new tensor
                del expert_val_env_raw  # CRITICAL: Delete raw tensor immediately to break any potential references
                
                # GPU value: use mean pooling over GPUs (only base features, not embedding)
                # CRITICAL: mean(dim=1) may create view, so we clone the result
                gpu_features_base = gpu_nodes_tensor[:, :, :configs.gpu_feature_dim].mean(dim=1).clone()  # [1, gpu_feature_dim]
                # CRITICAL FIX: Clone first, then reshape to completely break view operations
                # This is the most reliable: clone() creates new tensor, then reshape() operates on the new tensor
                # IMPORTANT: Immediately delete raw outputs to prevent any reference to original [1, 1] tensors
                gpu_val_env_raw = ppo.gpu_critic(gpu_features_base)  # [1, 1]
                # Clone first to ensure new tensor, then reshape (reshape on cloned tensor is always safe)
                gpu_val_env = gpu_val_env_raw.clone().reshape(-1)  # [1] - completely new tensor
                del gpu_val_env_raw  # CRITICAL: Delete raw tensor immediately to break any potential references
                
                # Store values: replicate env value for each sample in data_batch for consistency
                # Since rewards are computed per data_batch sample, we replicate the env value
                actual_data_batch_size = data_new.shape[0]
                expert_val_replicated = expert_val_env.cpu().expand(actual_data_batch_size).clone()  # [actual_data_batch_size]
                gpu_val_replicated = gpu_val_env.cpu().expand(actual_data_batch_size).clone()  # [actual_data_batch_size]
                
                values_expert_list.append(expert_val_replicated)
                values_gpu_list.append(gpu_val_replicated)
            
            del env_expert_nodes
            del gpu_update_links
            del gpu_update_nodes
            t2 = time.time()
            
            # memory record: use .copy() for numpy arrays instead of deepcopy (more efficient)
            if isinstance(expert_index, torch.Tensor):
                memory.expert_selection.append(expert_index.cpu().clone().numpy())
            else:
                memory.expert_selection.append(expert_index.copy() if hasattr(expert_index, 'copy') else expert_index)
            
            if isinstance(gpu_index, torch.Tensor):
                memory.gpu_selection.append(gpu_index.cpu().clone().numpy())
            else:
                memory.gpu_selection.append(gpu_index.copy() if hasattr(gpu_index, 'copy') else gpu_index)
            
            memory.expert_node_fea.append(expert_nodes.copy() if isinstance(expert_nodes, np.ndarray) else expert_nodes)
            expert_log_prob.append(expert_prob)
            memory.gpu_node_fea.append(gpu_nodes.copy() if isinstance(gpu_nodes, np.ndarray) else gpu_nodes)
            memory.gpu_link_fea.append(gpu_links.copy() if isinstance(gpu_links, np.ndarray) else gpu_links)
            gpu_log_prob.append(gpu_prob)
            memory.data.append(data_s.copy() if isinstance(data_s, np.ndarray) else data_s)
            memory.exp_gpu_history.append(replica_map.copy() if isinstance(replica_map, np.ndarray) else replica_map)
            
            # submit and receive rewards
            expert_nodes, gpu_nodes, gpu_links, replica_map = env.step(
                expert_index.cpu().numpy(),
                gpu_index.cpu().numpy(),
                data_new, state, faster=True
            )
            # Calculate reward after step (similar to MoE-RLFramework)
            try:
                from .agent_utils import calculate_reward, calcu_loadbalance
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
                calculate_reward = agent_utils.calculate_reward
                calcu_loadbalance = agent_utils.calcu_loadbalance
            # numpy already imported at top of file
            reward_list = []
            # Track metrics for monitoring
            metrics = {
                'latency_rl': [],
                'latency_baseline': [],
                'speedup': [],
                'load_balance': [],
                'total_replicas': [],
                'reward': [],
                # Reward components for detailed analysis
                'speedup_reward': [],
                'load_balance_reward': [],
                'communication_reduction_reward': [],
                'communication_reduction_ratio': [],
                'baseline_comm_total': [],
                'rl_comm_total': [],
                'replica_penalty': []
            }
            # Fix: exp_per_gpu应该是每个GPU上的专家数，对于全局专家数n_e * n_g，每个GPU有n_e个专家
            exp_per_gpu = configs.n_e  # 每个GPU的专家数（全局专家数n_e * n_g，分配到n_g个GPU，每个GPU有n_e个）
            
            # Fix: Simulate_Env has batch_size=1, so we should use k=0 for all env-related arrays
            # data_new may have larger batch_size from DataLoader, but env state is always batch_size=1
            env_batch_size = replica_map.shape[0]  # Should be 1 for Simulate_Env
            data_batch_size = data_new.shape[0]  # From DataLoader, may be larger
            
            # Process each sample in data_batch, but use env state (k=0) for all
            # This assumes env is reset for each sample or that batch_size=1 training
            for k in range(data_batch_size):
                # Use env state (index 0) since Simulate_Env has batch_size=1
                env_idx = min(k, env_batch_size - 1)  # Use 0 if env_batch_size=1
                
                # Calculate RL policy latency (current replica map)
                latency_rl = calculate_reward(
                    replica_map[env_idx, :, :],  # replica_p: [n_e, n_g]
                    configs.n_g,  # n_g: number of GPUs
                    configs.n_e * configs.n_g,  # n_e: global expert count
                    configs.expert_size,  # expert_gradsize
                    configs.token_size,  # token_size
                    gpu_links[env_idx, :, :, :],  # gpu_links: [n_g, n_g, 4]
                    gpu_nodes[env_idx, :, :],  # expert_load: [n_g, feature_dim]
                    configs.simu_tokens  # token_num
                )
                
                # Calculate baseline latency using simplified method
                # Baseline: no replicas, each expert only on original GPU
                # This is more efficient and less error-prone than manually reconstructing baseline state
                try:
                    from .agent_utils import calculate_baseline_latency
                except ImportError:
                    calculate_baseline_latency = agent_utils.calculate_baseline_latency
                
                # Extract base bandwidth from gpu_links (first dimension)
                gpu_links_base = gpu_links[env_idx, :, :, 0]  # [n_g, n_g] bandwidth matrix
                
                # Calculate baseline latency using simplified method
                # Note: baseline assumes no replicas, so all tokens need to be transferred to original GPU
                latency_baseline = calculate_baseline_latency(
                    data_new[k:k+1, :, :],  # [1, n_e, n_g] - single sample
                    configs.n_g,
                    configs.n_e * configs.n_g,
                    exp_per_gpu,
                    configs.token_size,
                    configs.expert_size,
                    gpu_links_base
                )
                
                # Ensure latency_baseline is a scalar
                if isinstance(latency_baseline, np.ndarray):
                    latency_baseline = latency_baseline.item() if latency_baseline.size == 1 else latency_baseline[0]
                
                # ===== Improved Reward Function: Simplified Multi-Objective Weighting =====
                # Calculate speedup (baseline latency / RL latency, larger is better)
                if latency_rl > 1e-6:  # Avoid division by zero
                    speedup = latency_baseline / latency_rl
                else:
                    speedup = 1.0
                
                # Speedup reward: center at 1.0 (speedup=1.0 means no improvement)
                # Linear mapping: speedup=1.0 -> reward=0, speedup=2.0 -> reward=1, speedup=0.5 -> reward=-0.5
                speedup_reward = speedup - 1.0
                
                # Calculate load balance metric (1.0 means perfectly balanced, larger means worse)
                load_balance_raw = calcu_loadbalance(gpu_nodes[env_idx, :, :], configs.n_e * configs.n_g, configs.n_g)
                # Load balance reward: inverse of imbalance (ideal=1.0 -> reward=0, worse -> negative reward)
                # Normalize: (1.0 / load_balance) - 1.0, so 1.0 -> 0, 2.0 -> -0.5, 0.5 -> 1.0
                load_balance_reward = (1.0 / (load_balance_raw + 1e-6)) - 1.0
                
                # Calculate communication reduction reward (奖励减少通信开销)
                # Baseline通信量：每个GPU需要从其他GPU接收的令牌数（在baseline场景下，所有远程令牌都需要传输）
                baseline_comm_total = 0.0
                for gp in range(configs.n_g):
                    gp_expert_range = slice(gp * exp_per_gpu, (gp + 1) * exp_per_gpu)
                    local_tokens = np.sum(data_new[k, gp_expert_range, gp])  # Local tokens
                    remote_tokens = np.sum(data_new[k, gp_expert_range, :]) - local_tokens  # Remote tokens (need transfer in baseline)
                    baseline_comm_total += remote_tokens
                
                # RL策略通信量：从gpu_nodes中获取（索引1是通信比率comm_ratio）
                rl_comm_total = np.sum(gpu_nodes[env_idx, :, 1])  # Sum of communication ratios across all GPUs
                
                # 计算通信减少比例：范围[0, 1]，1表示完全消除通信，0表示无改善
                if baseline_comm_total > 1e-6:
                    comm_reduction_ratio = (baseline_comm_total - rl_comm_total) / baseline_comm_total
                    # 中心化：将范围从[0, 1]映射到[-1, 1]，然后归一化到合理范围
                    # comm_reduction_ratio=0.5 (50%减少) -> reward=0, 完全消除(1.0) -> reward=1.0, 无改善(0.0) -> reward=-1.0
                    communication_reduction_reward = 2.0 * comm_reduction_ratio - 1.0  # Range: [-1, 1]
                else:
                    # 如果baseline通信量很小（接近0），说明通信不是瓶颈，奖励设为0
                    communication_reduction_reward = 0.0
                    comm_reduction_ratio = 0.0
                
                # Calculate replica penalty (linear penalty for excessive replicas)
                total_replicas = np.sum(replica_map[env_idx, :, :])
                ideal_replicas = configs.n_e * configs.n_g  # Each expert on its original GPU
                # Penalty: normalized excess replicas as negative reward
                replica_excess_ratio = max(0.0, (total_replicas - ideal_replicas) / (ideal_replicas + 1e-6))
                replica_penalty = -replica_excess_ratio  # Range: [0, -inf), 0 when no excess
                
                # Combined reward: simple weighted sum (no multiplicative scaling)
                reward = (
                    configs.beta_speedup * speedup_reward +
                    configs.beta_balance * load_balance_reward +
                    configs.beta_reducecom * communication_reduction_reward +
                    configs.beta_replicas * replica_penalty
                )
                
                # Clip reward to reasonable range to prevent extreme values
                reward = np.clip(reward, -10.0, 10.0)
                
                # Record metrics for monitoring and analysis
                metrics['latency_rl'].append(latency_rl)
                metrics['latency_baseline'].append(latency_baseline)
                metrics['speedup'].append(speedup)
                metrics['load_balance'].append(load_balance_raw)
                metrics['total_replicas'].append(total_replicas)
                metrics['reward'].append(reward)
                # Record reward components for better analysis
                metrics['speedup_reward'].append(speedup_reward)
                metrics['load_balance_reward'].append(load_balance_reward)
                metrics['communication_reduction_reward'].append(communication_reduction_reward)
                metrics['communication_reduction_ratio'].append(comm_reduction_ratio)
                metrics['baseline_comm_total'].append(baseline_comm_total)
                metrics['rl_comm_total'].append(rl_comm_total)
                metrics['replica_penalty'].append(replica_penalty)
                
                reward_list.append(reward)
            # reward_list contains scalar rewards for each data sample in the batch
            # Convert to numpy array: [actual_data_batch_size] (one reward per data sample)
            reward = np.array(reward_list)  # Shape: [actual_data_batch_size]
            
            # Log metrics every 10 steps for monitoring (during data collection)
            # Only output on rank 0 (node 0, rank 0) to avoid duplicate output
            if state % 10 == 0 and batch_idx == 0:
                try:
                    import torch.distributed as dist
                    is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
                except:
                    is_rank_0 = True
                
                if is_rank_0:
                    print(f"\n[Step {state}] Environment & Reward Metrics:")
                    print(f"  === Performance ===")
                    print(f"    Latency - RL: {np.mean(metrics['latency_rl']):.4f}, Baseline: {np.mean(metrics['latency_baseline']):.4f}")
                    print(f"    Speedup: {np.mean(metrics['speedup']):.4f} (mean), {np.max(metrics['speedup']):.4f} (max), {np.min(metrics['speedup']):.4f} (min)")
                    print(f"    Load Balance: {np.mean(metrics['load_balance']):.4f} (lower is better, 1.0 = perfect)")
                    print(f"    Total Replicas: {np.mean(metrics['total_replicas']):.2f} (ideal: {ideal_replicas})")
                    print(f"  === Communication ===")
                    print(f"    Baseline Comm Total: {np.mean(metrics['baseline_comm_total']):.2f}, RL Comm Total: {np.mean(metrics['rl_comm_total']):.2f}")
                    print(f"    Comm Reduction Ratio: {np.mean(metrics['communication_reduction_ratio']):.4f} (0=no reduction, 1=complete elimination)")
                    print(f"  === Reward Components ===")
                    print(f"    Speedup Reward: {np.mean(metrics['speedup_reward']):.4f} (weight: {configs.beta_speedup})")
                    print(f"    Load Balance Reward: {np.mean(metrics['load_balance_reward']):.4f} (weight: {configs.beta_balance})")
                    print(f"    Communication Reduction Reward: {np.mean(metrics['communication_reduction_reward']):.4f} (weight: {configs.beta_reducecom})")
                    print(f"    Replica Penalty: {np.mean(metrics['replica_penalty']):.4f} (weight: {configs.beta_replicas})")
                    print(f"    Total Reward: {np.mean(metrics['reward']):.4f} (mean), {np.std(metrics['reward']):.4f} (std)")
            # Done when reaching end of trajectory
            # data_batch_size is from DataLoader (configs.batch_size), but env state is batch_size=1
            actual_data_batch_size = data_new.shape[0]
            done = np.array([1 if state >= configs.train_step - 2 else 0 for _ in range(actual_data_batch_size)])
            # append rewards and done
            # reward shape: [actual_data_batch_size] (one reward per data sample at this timestep)
            # done shape: [actual_data_batch_size] (one done flag per data sample at this timestep)
            # env_rewards will be a list of arrays, each array is [actual_data_batch_size]
            # After stacking: [seq_len, actual_data_batch_size], then permute to [actual_data_batch_size, seq_len]
            env_rewards.append(reward.copy() if isinstance(reward, np.ndarray) else reward)
            env_done.append(done.copy() if isinstance(done, np.ndarray) else done)
            # check status
            # done is a numpy array, use np.all() or .all() to check if all elements are 1
            if np.all(done == 1):
                break
        
        memory.expert_logprobs.append(expert_log_prob)
        memory.gpu_logprobs.append(gpu_log_prob)
        
        # CRITICAL: Ensure device is set before creating tensors
        if device.type == "cuda":
            torch.cuda.set_device(device.index)
        # Convert numpy arrays to tensors and move to device
        env_rewards_tensor = torch.from_numpy(np.array(env_rewards)).float().to(device=device)
        env_rewards_tensor = env_rewards_tensor.permute(1, 0)
        memory.env_rewards.append(env_rewards_tensor)
        
        env_done_tensor = torch.from_numpy(np.array(env_done)).float().to(device=device)
        env_done_tensor = env_done_tensor.permute(1, 0)
        memory.env_done.append(env_done_tensor)
        # Stack values: each value is [data_batch_size], stack to [data_batch_size, seq_len]
        # Format should match env_rewards: [data_batch_size, seq_len]
        if len(values_expert_list) > 0:
            # values_expert_list is list of [data_batch_size] tensors, stack to [data_batch_size, seq_len]
            memory.values_expert.append(torch.stack(values_expert_list, dim=1))  # [data_batch_size, seq_len]
            memory.values_gpu.append(torch.stack(values_gpu_list, dim=1))  # [data_batch_size, seq_len]
        else:
            # Empty trajectory
            memory.values_expert.append(torch.tensor([], dtype=torch.float))
            memory.values_gpu.append(torch.tensor([], dtype=torch.float))
        
        # ppo.update
        expert_loss, gpu_loss, monitoring_metrics = ppo.update(memory, batch_idx)
        
        # Clear GPU cache after each batch update to prevent OOM
        if device.type == "cuda":
            torch.cuda.empty_cache()
        
        # Print comprehensive monitoring metrics (only on rank 0)
        if monitoring_metrics is not None:
            try:
                import torch.distributed as dist
                is_rank_0_here = not dist.is_initialized() or dist.get_rank() == 0
            except:
                is_rank_0_here = True
            
            if is_rank_0_here:
                print(f"\n[Batch {batch_idx}] Training Metrics:")
                print(f"  === Advantage Statistics (GAE) ===")
                print(f"    Mean: {monitoring_metrics['advantage_mean']:.6f}, Std: {monitoring_metrics['advantage_std']:.6f}")
                print(f"  === Policy Ratio Distribution ===")
                print(f"    Expert - Mean: {monitoring_metrics['expert_ratio_mean']:.4f}, Std: {monitoring_metrics['expert_ratio_std']:.4f}")
                print(f"    GPU - Mean: {monitoring_metrics['gpu_ratio_mean']:.4f}, Std: {monitoring_metrics['gpu_ratio_std']:.4f}")
                print(f"  === Value Prediction (Critic) ===")
                print(f"    Predicted - Mean: {monitoring_metrics['value_pred_mean']:.6f}, Std: {monitoring_metrics['value_pred_std']:.6f}")
                print(f"    Returns - Mean: {monitoring_metrics['returns_mean']:.6f}, Std: {monitoring_metrics['returns_std']:.6f}")
                print(f"  === Critic Loss ===")
                print(f"    Expert Critic: {monitoring_metrics['expert_critic_loss']:.6f}")
                print(f"    GPU Critic: {monitoring_metrics['gpu_critic_loss']:.6f}")
                print(f"  === Gradient Norms ===")
                print(f"    Expert Policy: {monitoring_metrics['expert_policy_grad_norm']:.4f}")
                print(f"    Expert Critic: {monitoring_metrics['expert_critic_grad_norm']:.4f}")
                print(f"    GPU Policy: {monitoring_metrics['gpu_policy_grad_norm']:.4f}")
                print(f"    GPU Critic: {monitoring_metrics['gpu_critic_grad_norm']:.4f}")
        
        memory.clear_memory()
        mean_time = calculate_average_except_one(env_rewards)
        # Skip mean_time print (not critical for monitoring)
        log.append([batch_idx, mean_time])
        
        rewards.append(mean_time)
        expert_losses.append(expert_loss)
        gpu_losses.append(gpu_loss)
        
        cost = time.time() - start
        costs.append(cost)
        step = 7
        
        filepath = 'saved_network'
        # model saved
        if (batch_idx + 1) % step == 0:
            end = time.time()
            times.append(end - start)
            start = end
            expert_mean_loss = np.mean(expert_losses[-step:])
            gpu_mean_loss = np.mean(gpu_losses[-step:])
            mean_time_cost = np.mean(costs[-step:])
            
            filename = "saved_network/" + (configs.result_path if configs.result_path else "default")
            if not os.path.isdir(filename):
                os.makedirs(filename)
            filepath = filename
            epoch_dir = os.path.join(filepath, '%s_%s' % (100, batch_idx))
            if not os.path.exists(epoch_dir):
                os.makedirs(epoch_dir)
            expert_savePath = os.path.join(epoch_dir, '{}.pth'.format('policy_expert'))
            gpu_savePath = os.path.join(epoch_dir, '{}.pth'.format('policy_gpu'))
            
            torch.save({
                'model_state_dict': ppo.expert_policy.state_dict(),
                "optimizer_state_dict": ppo.expert_optimizer.state_dict()
            }, expert_savePath)
            torch.save({
                'model_state_dict': ppo.gpu_policy.state_dict(),
                "optimizer_state_dict": ppo.gpu_optimizer.state_dict()
            }, gpu_savePath)
            
            # Only print on rank 0
            try:
                import torch.distributed as dist
                is_rank_0_here = not dist.is_initialized() or dist.get_rank() == 0
            except:
                is_rank_0_here = True
            
            if is_rank_0_here:
                print('  Batch %d/%d, mean_time: %2.3f, expert_loss: %2.4f, gpu_loss: %2.4f, took: %2.4fs' %
                      (batch_idx, len(data_loader), mean_time_cost, expert_mean_loss, gpu_mean_loss, times[-1]))
            
            # performance validation
            t4 = time.time()
            couple = validate(valid_loader, configs.batch_size, ppo.old_expert_policy, ppo.old_gpu_policy)
            reward_ori = sum([t[0] for t in couple])
            reward_ori = reward_ori / len(couple)
            
            reward_fast = sum([t[1] for t in couple])
            reward_fast = reward_fast / len(couple)
            validation_log = reward_ori.item() if torch.is_tensor(reward_ori) else reward_ori
            if validation_log < record:
                epoch_dir = os.path.join(filepath, 'best_value100')
                if not os.path.exists(epoch_dir):
                    os.makedirs(epoch_dir)
                expert_savePath = os.path.join(epoch_dir, '{}.pth'.format('policy_expert'))
                gpu_savePath = os.path.join(epoch_dir, '{}.pth'.format('policy_gpu'))
                torch.save({
                    'model_state_dict': ppo.expert_policy.state_dict(),
                    "optimizer_state_dict": ppo.expert_optimizer.state_dict()
                }, expert_savePath)
                torch.save({
                    'model_state_dict': ppo.gpu_policy.state_dict(),
                    "optimizer_state_dict": ppo.gpu_optimizer.state_dict()
                }, gpu_savePath)
                record = validation_log
            
            if is_rank_0_here:
                print('The validation quality is:', validation_log)
                print('The validation faster is:', reward_fast.item() if torch.is_tensor(reward_fast) else reward_fast)


if __name__ == '__main__':
    total1 = time.time()
    main(10)
    total2 = time.time()
    # Only print on rank 0
    try:
        import torch.distributed as dist
        is_rank_0_final = not dist.is_initialized() or dist.get_rank() == 0
    except:
        is_rank_0_final = True
    
    if is_rank_0_final:
        print(f"Training clock time: {total2 - total1} seconds")