import numpy as np
import torch
import torch.distributed
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import torch
from ..Params import configs
from ..agent_utils import greedy_select_action, select_gpus
INIT = configs.Init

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
                 use_normalization=True):
        """
        GNN层
        
        Args:
            feature_dim: 输入特征维度
            eps: 残差连接权重
            hidden_dim: 隐藏层维度
            output_dim: 输出维度
            num_mlp_layers: MLP层数
            k: Top-K邻居数
            mask_value: 掩码值（用于masked_fill，默认-1e6）
            use_normalization: 是否使用归一化（默认True）
        """
        super(GNNLayer, self).__init__()
        
        self.feature_dim = feature_dim
        self.eps = eps
        self.k = k
        self.output_dim = output_dim
        self.mask_value = mask_value
        self.use_normalization = use_normalization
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
        # 1. 采样 Top-K 邻居
        # adj 形状: (batch_size, num_nodes, num_nodes)
        topk_values, topk_indices = torch.topk(adj, k=int(self.k), dim=-1)
        # 2. 收集邻居特征
        # 扩展 h 以便索引: (batch_size, num_nodes, num_nodes, feature_dim)
        h_expanded = h.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        
        # 使用 gather 收集特征: (batch_size, num_nodes, k, feature_dim)
        neighbor_features = torch.gather(
            h_expanded, 
            dim=2,
            index=topk_indices.unsqueeze(-1).expand(-1, -1, -1, self.feature_dim))
        # 使用可配置的mask值替代硬编码的-1000
        masked_weights = topk_values.float().masked_fill(topk_values == 0, self.mask_value)
        weights = F.softmax(masked_weights.float(), dim=-1)  # (batch_size, num_nodes, k)
        weighted_features = neighbor_features * weights.unsqueeze(-1)
        mean_neighbors = weighted_features.sum(dim=2)  # (batch_size, num_nodes, feature_dim)
        
        # 4. 组合自身特征和邻居特征
        combined = (1 + self.eps) * h + mean_neighbors
        # 可选的归一化
        if self.use_normalization:
            combined = F.normalize(combined, p=2, dim=1)
        # 5. 通过 MLP 变换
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
                 use_normalization=True):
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
                                   num_mlp_layers, k, mask_value, use_normalization))
        for i in range(1, num_layers - 1):
            self.layers.append(GNNLayer(hidden_dim, eps_values[i], hidden_dim, hidden_dim, 
                                      num_mlp_layers, k, mask_value, use_normalization))
        if num_layers > 1:
            self.layers.append(GNNLayer(hidden_dim, eps_values[-1], hidden_dim, output_dim, 
                                      num_mlp_layers, k, mask_value, use_normalization))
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
    """ Encoder for GPUs using GNN """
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
                 **kwargs):
        """
        GPU编码器
        
        Args:
            gpu_feature_dim: GPU特征维度
            hidden_dim: 隐藏层维度
            output_dim: 输出维度
            num_layers: GNN层数
            num_mlp_layers: MLP层数
            k: Top-K邻居数
            adj_scale: 邻接矩阵缩放因子（None则使用configs默认值）
            eps_min: eps最小值（None则使用configs默认值）
            eps_max: eps最大值（None则使用configs默认值）
            use_residual: 是否使用残差连接（None则使用configs默认值）
            residual_connection: 残差连接方式（None则使用configs默认值）
            mask_value: 掩码值（None则使用configs默认值）
            use_normalization: 是否使用归一化（None则使用configs默认值）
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
        
        self.gnn = GNN(
            gpu_feature_dim, 
            num_layers, 
            hidden_dim, 
            output_dim, 
            num_mlp_layers, 
            k,
            adj_scale=adj_scale,
            eps_min=eps_min,
            eps_max=eps_max,
            use_residual=use_residual,
            residual_connection=residual_connection,
            mask_value=mask_value,
            use_normalization=use_normalization
        )
        if INIT:
            initialize_weights(self)

    def forward(self, gpu_nodes, gpu_links):
        node_embeddings = self.gnn(gpu_nodes, gpu_links[: , : , :, 0])
        global_embedding = node_embeddings.mean(dim=1)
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
                 rnn_num_layers = 5,
                 *args,
                 **kwargs):
        '''
        One of the RL agent to select actions to choose experts.
        '''
        super(EXPERT_ACTOR,self).__init__()

        self.old_policy = old_policy
        input_dim = expert_feature_dim
        self.output_dim = 1
        self.rnn_hidden_dim = rnn_hidden_dim
        self.rnn_num_layers = rnn_num_layers
        self.rnn = nn.LSTM(input_size=expert_feature_dim, 
                          hidden_size=rnn_hidden_dim, 
                          num_layers=rnn_num_layers, 
                          batch_first=True)
        self.proj = nn.Linear(rnn_hidden_dim, expert_feature_dim)
        nn.init.xavier_uniform_(self.proj.weight)
        self.mlp = MLPbm(expert_feature_dim, hidden_dim, 1, num_layers)
        for param in self.rnn.parameters():
            param.data = param.data.contiguous()
        self.rnn.flatten_parameters()
        
    def forward(self, ep_nodes, hidden_state=None,old_policy=True,LSTM=True):
        
        # ep_nodes =  F.normalize(ep_nodes, p=2, dim=1)
        # print(ep_nodes)
        scales = torch.tensor([1e3,1,1e2,1e6,1e3,1,1e13,1e10],device=configs.device)
        ep_nodes = ep_nodes / scales
        # print(ep_nodes[0])
        batch_size, num_expert, feature_dim = ep_nodes.shape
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
        rnn_output = rnn_output.view(batch_size, num_expert, self.rnn_hidden_dim)
        output = self.proj(rnn_output)
        if LSTM:
            output = output + ep_nodes.view(batch_size, num_expert, feature_dim)
        else:
            output = ep_nodes.view(batch_size, num_expert, feature_dim)
        output = F.normalize(output, p=2, dim=2)
        action_scores = self.mlp(output).squeeze(-1)
        action_probs = F.softmax(action_scores,dim=1)
        dist = torch.distributions.Categorical(action_probs)
        import random
        random_number = random.random()
        if random_number <= configs.epsilon:
            expert_chosen = dist.sample()
        else:
            expert_chosen = torch.argmax(action_probs,dim = 1)
        return dist.log_prob(expert_chosen),expert_chosen,action_probs,hidden_state,rnn_output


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
                 *args,
                 **kwargs):
        super(GPU_ACTOR,self).__init__()

        self.old_policy = old_policy

        # gpu encoder
        
        self.gp_encoder = GPU_Encoder( gpu_feature_dim = gpu_feature_dim, hidden_dim = hidden_dim,
                                       output_dim = gpu_output_dim, num_layers = num_layers,
                                         num_mlp_layers = num_encoder_layers,k = k)
        # gpu selection decoder
        self.gp_decoder = GPU_Decoder(input_dim=gpu_output_dim,hidden_dim=hidden_dim,
                                    output_dim=1,num_layers = num_decoder_layers)
        
        
    def forward(self, gp_nodes,  gp_links, old_policy):
        scales = torch.tensor([1e3,1e2,1,1e13,1e10,1e6,1e3,1],device=configs.device)
        num_cols = gp_nodes.shape[-1]
        scales = torch.cat([scales,scales[-1].repeat(num_cols - len(scales))])
        gp_nodes = gp_nodes / scales
        # print(gp_nodes[0])
        h_gp_node, h_gp_global = self.gp_encoder(gp_nodes, gp_links)
        gp_probs = self.gp_decoder(h_gp_node, h_gp_global, old_policy)
        distribution = torch.distributions.Categorical(gp_probs)
        import random
        number = random.random()
        if number <= configs.epsilon:
            gp_index = distribution.sample()
        else:
            gp_index = torch.argmax(gp_probs, dim=1)
        return  distribution.log_prob(gp_index) , gp_index, gp_probs

        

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