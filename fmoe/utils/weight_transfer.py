"""
权重迁移工具：将预训练的LSTM权重迁移到EXPERT_ACTOR中
"""

import torch
import torch.nn as nn
from typing import Dict, Optional
import warnings


def transfer_lstm_weights(
    predictor_lstm_state_dict: Dict,
    expert_actor_rnn: nn.LSTM,
    strict: bool = False,
    allow_size_mismatch: bool = True
) -> Dict[str, int]:
    """
    将预测器的LSTM权重迁移到EXPERT_ACTOR的RNN中
    
    Args:
        predictor_lstm_state_dict: 预测器LSTM的state_dict
        expert_actor_rnn: EXPERT_ACTOR的RNN（LSTM）模块
        strict: 是否严格匹配（False则允许部分匹配）
        allow_size_mismatch: 是否允许维度不匹配（会进行适配）
    
    Returns:
        transfer_stats: 迁移统计信息 {'matched': N, 'skipped': M, 'adapted': K}
    """
    transfer_stats = {'matched': 0, 'skipped': 0, 'adapted': 0, 'errors': []}
    
    target_state_dict = expert_actor_rnn.state_dict()
    
    # 检查维度匹配
    pred_hidden_size = predictor_lstm_state_dict['weight_ih_l0'].shape[0] // 4
    pred_input_size = predictor_lstm_state_dict['weight_ih_l0'].shape[1]
    pred_num_layers = len([k for k in predictor_lstm_state_dict.keys() if 'weight_ih_l' in k])
    
    target_hidden_size = target_state_dict['weight_ih_l0'].shape[0] // 4
    target_input_size = target_state_dict['weight_ih_l0'].shape[1]
    target_num_layers = len([k for k in target_state_dict.keys() if 'weight_ih_l' in k])
    
    print(f"预测器LSTM: input_size={pred_input_size}, hidden_size={pred_hidden_size}, num_layers={pred_num_layers}")
    print(f"EXPERT_ACTOR LSTM: input_size={target_input_size}, hidden_size={target_hidden_size}, num_layers={target_num_layers}")
    
    # 如果维度完全匹配，直接加载
    if (pred_input_size == target_input_size and 
        pred_hidden_size == target_hidden_size and 
        pred_num_layers == target_num_layers):
        print("✓ 维度完全匹配，直接加载权重")
        expert_actor_rnn.load_state_dict(predictor_lstm_state_dict, strict=strict)
        transfer_stats['matched'] = len(predictor_lstm_state_dict)
        return transfer_stats
    
    # 如果允许维度不匹配，进行适配
    if allow_size_mismatch:
        print("⚠ 维度不匹配，尝试适配权重...")
        adapted_state_dict = {}
        
        for key in target_state_dict.keys():
            if key in predictor_lstm_state_dict:
                pred_weight = predictor_lstm_state_dict[key]
                target_weight = target_state_dict[key]
                
                if pred_weight.shape == target_weight.shape:
                    # 形状匹配，直接复制
                    adapted_state_dict[key] = pred_weight
                    transfer_stats['matched'] += 1
                else:
                    # 形状不匹配，尝试适配
                    try:
                        adapted_weight = _adapt_weight_shape(pred_weight, target_weight, key)
                        adapted_state_dict[key] = adapted_weight
                        transfer_stats['adapted'] += 1
                        print(f"  ✓ 适配权重: {key} {pred_weight.shape} -> {target_weight.shape}")
                    except Exception as e:
                        # 适配失败，使用目标权重（保持原值）
                        adapted_state_dict[key] = target_weight
                        transfer_stats['skipped'] += 1
                        transfer_stats['errors'].append(f"{key}: {str(e)}")
                        print(f"  ✗ 适配失败: {key} - {e}")
            else:
                # 预测器中没有该键，使用目标权重
                adapted_state_dict[key] = target_state_dict[key]
                transfer_stats['skipped'] += 1
        
        # 加载适配后的权重
        expert_actor_rnn.load_state_dict(adapted_state_dict, strict=False)
        print(f"✓ 权重适配完成: 匹配={transfer_stats['matched']}, 适配={transfer_stats['adapted']}, 跳过={transfer_stats['skipped']}")
    else:
        raise ValueError(
            f"维度不匹配且不允许适配: "
            f"预测器({pred_input_size}, {pred_hidden_size}, {pred_num_layers}) vs "
            f"目标({target_input_size}, {target_hidden_size}, {target_num_layers})"
        )
    
    return transfer_stats


def _adapt_weight_shape(source_weight: torch.Tensor, target_weight: torch.Tensor, key: str) -> torch.Tensor:
    """
    适配权重形状
    
    策略：
    1. 如果source更大，截取或平均池化
    2. 如果source更小，填充零或重复
    3. 对于LSTM权重，需要保持4个门的结构
    """
    source_shape = source_weight.shape
    target_shape = target_weight.shape
    
    # 如果形状相同，直接返回
    if source_shape == target_shape:
        return source_weight.clone()
    
    # LSTM权重适配
    # LSTM权重格式: [4*hidden_size, input_size] 或 [4*hidden_size, hidden_size]
    if 'weight_ih' in key or 'weight_hh' in key:
        # 输入到隐藏层或隐藏到隐藏层
        source_hidden = source_shape[0] // 4
        source_input = source_shape[1]
        target_hidden = target_shape[0] // 4
        target_input = target_shape[1]
        
        # 分离4个门
        source_gates = source_weight.view(4, source_hidden, source_input)
        target_gates = torch.zeros(4, target_hidden, target_input, dtype=source_weight.dtype, device=source_weight.device)
        
        # 适配每个门
        for gate_idx in range(4):
            gate_source = source_gates[gate_idx]  # [source_hidden, source_input]
            gate_target = target_gates[gate_idx]  # [target_hidden, target_input]
            
            # 取较小的维度进行复制
            min_hidden = min(source_hidden, target_hidden)
            min_input = min(source_input, target_input)
            
            gate_target[:min_hidden, :min_input] = gate_source[:min_hidden, :min_input]
            
            # 如果target更大，使用Xavier初始化填充
            if target_hidden > source_hidden or target_input > source_input:
                if target_hidden > source_hidden:
                    nn.init.xavier_uniform_(gate_target[source_hidden:, :])
                if target_input > source_input:
                    nn.init.xavier_uniform_(gate_target[:, source_input:])
        
        return target_gates.view(4 * target_hidden, target_input)
    
    elif 'bias_ih' in key or 'bias_hh' in key:
        # 偏置项
        source_hidden = source_shape[0] // 4
        target_hidden = target_shape[0] // 4
        
        source_bias = source_weight.view(4, source_hidden)
        target_bias = torch.zeros(4, target_hidden, dtype=source_weight.dtype, device=source_weight.device)
        
        min_hidden = min(source_hidden, target_hidden)
        target_bias[:, :min_hidden] = source_bias[:, :min_hidden]
        
        return target_bias.view(4 * target_hidden)
    
    else:
        # 其他权重，使用简单的截取或填充
        if source_weight.numel() <= target_weight.numel():
            # source更小，填充
            target = torch.zeros_like(target_weight)
            target[:source_weight.shape[0], :source_weight.shape[1]] = source_weight
            return target
        else:
            # source更大，截取
            return source_weight[:target_weight.shape[0], :target_weight.shape[1]].clone()


def load_and_transfer_weights(
    predictor_checkpoint_path: str,
    expert_actor,
    device: str = 'cuda:0'
) -> Dict:
    """
    从checkpoint加载预测器权重并迁移到EXPERT_ACTOR
    
    Args:
        predictor_checkpoint_path: 预测器checkpoint路径
        expert_actor: EXPERT_ACTOR模型实例
        device: 设备
    
    Returns:
        transfer_stats: 迁移统计信息
    """
    print(f"加载预测器权重从: {predictor_checkpoint_path}")
    
    checkpoint = torch.load(predictor_checkpoint_path, map_location=device)
    
    # 获取模型state_dict
    if 'model_state_dict' in checkpoint:
        model_state_dict = checkpoint['model_state_dict']
    else:
        model_state_dict = checkpoint
    
    # 提取LSTM权重
    lstm_state_dict = {}
    for key, value in model_state_dict.items():
        if key.startswith('lstm.'):
            # 移除'lstm.'前缀
            new_key = key[5:]
            lstm_state_dict[new_key] = value
    
    if not lstm_state_dict:
        raise ValueError(f"在checkpoint中未找到LSTM权重")
    
    print(f"找到 {len(lstm_state_dict)} 个LSTM权重参数")
    
    # 迁移权重
    transfer_stats = transfer_lstm_weights(
        lstm_state_dict,
        expert_actor.rnn,
        strict=False,
        allow_size_mismatch=True
    )
    
    return transfer_stats

