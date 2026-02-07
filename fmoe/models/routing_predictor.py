"""
路由预测器模型：使用LSTM预测未来N步的路由分布

该模型用于预训练阶段，学习从历史路由数据预测未来路由模式。
预训练完成后，可以将LSTM权重迁移到EXPERT_ACTOR中。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RoutingPredictor(nn.Module):
    """
    LSTM路由预测器
    
    输入：历史路由序列 [batch, seq_len, input_dim]
    输出：未来N步的路由分布 [batch, pred_len, output_dim]
    
    其中：
    - input_dim: 输入特征维度（可以是展平的路由矩阵 n_e * n_g，或专家特征维度）
    - output_dim: 输出维度（通常与input_dim相同）
    - pred_len: 预测未来多少步
    """
    
    def __init__(
        self,
        input_size=96,  # n_e * n_g 或 expert_feature_dim
        hidden_size=64,  # 比EXPERT_ACTOR的48稍大，提升表达能力
        num_layers=3,  # 比EXPERT_ACTOR的5层少，提高训练效率
        pred_len=5,  # 预测未来5步
        dropout=0.1,  # Dropout防止过拟合
        use_bidirectional=False,  # 是否使用双向LSTM
        output_dim=None  # 输出维度，None则等于input_size
    ):
        super(RoutingPredictor, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pred_len = pred_len
        self.output_dim = output_dim if output_dim is not None else input_size
        self.use_bidirectional = use_bidirectional
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=use_bidirectional
        )
        
        # 计算LSTM输出维度（考虑双向）
        lstm_output_dim = hidden_size * (2 if use_bidirectional else 1)
        
        # 投影层：将LSTM输出映射到预测维度
        # 可以预测未来pred_len步，每步output_dim维
        self.fc = nn.Linear(lstm_output_dim, self.output_dim * pred_len)
        
        # LayerNorm和残差连接（与EXPERT_ACTOR对齐）
        self.layer_norm = nn.LayerNorm(lstm_output_dim)
        
        # 可选的注意力机制（用于关注重要的历史时间步）
        self.use_attention = False
        if self.use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=lstm_output_dim,
                num_heads=4,
                batch_first=True
            )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化模型权重"""
        # LSTM权重由PyTorch自动初始化，这里只初始化全连接层
        nn.init.xavier_uniform_(self.fc.weight)
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)
    
    def forward(self, x, hidden_state=None):
        """
        前向传播
        
        Args:
            x: 输入序列 [batch, seq_len, input_size]
            hidden_state: 初始隐藏状态 (h_0, c_0)，可选
        
        Returns:
            output: 预测结果 [batch, pred_len, output_dim]
            hidden_state: 最终隐藏状态，用于迁移到EXPERT_ACTOR
        """
        batch_size = x.size(0)
        
        # 通过LSTM
        lstm_out, hidden_state = self.lstm(x, hidden_state)
        # lstm_out: [batch, seq_len, lstm_output_dim]
        
        # 如果使用注意力机制
        if self.use_attention:
            # 使用最后一个时间步作为query
            query = lstm_out[:, -1:, :]  # [batch, 1, lstm_output_dim]
            attn_out, _ = self.attention(query, lstm_out, lstm_out)
            # attn_out: [batch, 1, lstm_output_dim]
            final_hidden = attn_out.squeeze(1)  # [batch, lstm_output_dim]
        else:
            # 取最后一个时间步的输出
            final_hidden = lstm_out[:, -1, :]  # [batch, lstm_output_dim]
        
        # LayerNorm（稳定训练）
        final_hidden = self.layer_norm(final_hidden)
        
        # 通过全连接层预测未来pred_len步
        pred_flat = self.fc(final_hidden)  # [batch, output_dim * pred_len]
        
        # Reshape为 [batch, pred_len, output_dim]
        output = pred_flat.view(batch_size, self.pred_len, self.output_dim)
        
        return output, hidden_state
    
    def get_lstm_state_dict(self):
        """
        获取LSTM层的state_dict，用于迁移到EXPERT_ACTOR
        
        Returns:
            dict: LSTM层的state_dict
        """
        return self.lstm.state_dict()


class RoutingPredictorMultiStep(nn.Module):
    """
    多步预测器：使用递归方式预测未来N步
    
    与RoutingPredictor的区别：
    - RoutingPredictor: 一次性预测所有未来步
    - RoutingPredictorMultiStep: 递归预测，每一步的预测作为下一步的输入
    """
    
    def __init__(
        self,
        input_size=96,
        hidden_size=64,
        num_layers=3,
        pred_len=5,
        dropout=0.1,
        use_bidirectional=False
    ):
        super(RoutingPredictorMultiStep, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pred_len = pred_len
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=use_bidirectional
        )
        
        lstm_output_dim = hidden_size * (2 if use_bidirectional else 1)
        
        # 输出投影层（每步一个）
        self.fc = nn.Linear(lstm_output_dim, input_size)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)
    
    def forward(self, x, hidden_state=None):
        """
        递归预测未来pred_len步
        
        Args:
            x: 输入序列 [batch, seq_len, input_size]
            hidden_state: 初始隐藏状态
        
        Returns:
            predictions: [batch, pred_len, input_size]
            hidden_state: 最终隐藏状态
        """
        batch_size = x.size(0)
        
        # 处理历史序列
        lstm_out, hidden_state = self.lstm(x, hidden_state)
        # 取最后一个时间步作为初始状态
        current_input = lstm_out[:, -1:, :]  # [batch, 1, lstm_output_dim]
        
        predictions = []
        
        # 递归预测未来pred_len步
        for _ in range(self.pred_len):
            # 预测下一步
            pred = self.fc(current_input.squeeze(1))  # [batch, input_size]
            predictions.append(pred)
            
            # 将预测结果作为下一步的输入（需要reshape为LSTM输入格式）
            # 注意：这里需要将pred投影回LSTM的输入空间
            # 简化处理：直接将pred作为输入（假设input_size == lstm_output_dim）
            if self.input_size == self.hidden_size:
                current_input = pred.unsqueeze(1)  # [batch, 1, input_size]
            else:
                # 如果维度不匹配，需要通过一个投影层
                # 这里简化处理，实际使用时需要添加投影层
                raise ValueError("input_size must equal hidden_size for recursive prediction")
        
        predictions = torch.stack(predictions, dim=1)  # [batch, pred_len, input_size]
        
        return predictions, hidden_state

