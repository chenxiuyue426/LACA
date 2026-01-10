from torch.distributions.categorical import Categorical
import numpy as np
import torch
from .Params import configs

def select_gpus(p, prob_high, prob_low):
    gpu_selection = torch.full_like(p, -1, dtype=torch.int)  # -1 表示不确定
    gpu_selection[p > prob_high] = 1
    gpu_selection[p < prob_low] = 0
    return gpu_selection

# evaluate the actions
def eval_actions(p, actions):
    softmax_dist = Categorical(p)
    ret = softmax_dist.log_prob(actions).reshape(-1)
    entropy = softmax_dist.entropy().mean()
    return ret, entropy


# select expert_select method for test
def greedy_select_action(p, candidate, expert_nodes, expert_links):

    _, index = p.squeeze(-1).max(1)
    expert_select = []
    expert_node = []
    expert_adj = []
    for i in range(index.size(0)):
        a = candidate[i][index[i]]
        expert_select.append(a)

        b = expert_nodes[i][index[i]] # historical popularity、current token load
        expert_node.append(b)

        c = expert_links[i][index[i],:]['affinity'] # expert affinity
        expert_adj.append(c)
    expert_select = torch.stack(expert_select, 0)
    expert_node = torch.stack(expert_node, 0)
    return expert_select, expert_node, expert_adj

# select expert_select method for test
def sample_select_action(p, candidate):
    dist = Categorical(p.squeeze())
    s = dist.sample()
    return candidate[s]


def aggregate_expert_embeddings(embedding, replica_map, data, k, g, n_e, aggregation_method='weighted_by_load', min_weight=1e-6):
    """
    聚合expert embeddings到GPU节点
    
    Args:
        embedding: [batch_size, n_e, rnn_hidden_dim] expert embeddings
        replica_map: [batch_size, n_e, n_g] 副本映射
        data: [batch_size, n_e, n_g] 负载数据
        k: batch索引
        g: GPU索引
        n_e: expert数量
        aggregation_method: 聚合方式 'weighted_by_load' 或 'simple_average'
        min_weight: 最小权重（防止除零）
    
    Returns:
        aggregated_embedding: [rnn_hidden_dim] 聚合后的embedding
    """
    replica_count = sum(replica_map[k, :, g])
    if replica_count == 0:
        return np.zeros(embedding.shape[2], dtype=np.float32)
    
    if aggregation_method == 'weighted_by_load':
        # 方案1：根据负载加权平均（推荐）
        # 计算每个expert在该GPU上的负载作为权重
        weights = np.array([data[k, e, g] if replica_map[k, e, g] == 1 else 0.0 
                          for e in range(n_e)], dtype=np.float32)
        # 归一化权重（添加min_weight防止除零）
        weight_sum = weights.sum()
        if weight_sum > min_weight:
            weights = weights / weight_sum
        else:
            # 如果总权重太小，使用均匀权重
            weights = np.ones(n_e, dtype=np.float32) / replica_count
            # 只对在该GPU上的expert分配权重
            for e in range(n_e):
                if replica_map[k, e, g] != 1:
                    weights[e] = 0.0
            weights = weights / (weights.sum() + min_weight)
        
        # 加权聚合embedding
        aggregated_embedding = np.zeros(embedding.shape[2], dtype=np.float32)
        for e in range(n_e):
            if replica_map[k, e, g] == 1:
                aggregated_embedding += embedding[k, e, :] * weights[e]
        
        return aggregated_embedding
    else:
        # 方案2：简单平均（向后兼容）
        weighted_embedding = sum([embedding[k, e, :] if replica_map[k, e, g] == 1 else np.zeros(embedding.shape[2]) 
                                 for e in range(n_e)])
        return weighted_embedding / replica_count


# Most important !!!!

# calculate update nodes
def update_gpu_nodes(gpu_node, exp_index, n_e, n_g, replica_map, data, embedding):
    # exp_index = np.array(exp_index)
    # embedding = np.array(embedding)
    # print(type(gpu_node), type(exp_index), type(n_e), type(n_g), type(replica_map), type(data), type(embedding))
    batch_size = gpu_node.shape[0]
    # Determine the actual feature dimension from gpu_node shape
    # gpu_node shape is (batch_size, n_g, feature_dim + embedding_dim)
    actual_feature_dim = gpu_node.shape[2] - configs.rnn_hidden_dim
    # Improved design: Add node type marker instead of duplicating nodes
    # Shape: (batch_size, n_g * 2, actual_feature_dim + configs.rnn_hidden_dim + 1)
    # The last dimension is node_type: 0 for current state, 1 for potential state
    update_nodes = np.zeros((batch_size, n_g * 2 , actual_feature_dim + configs.rnn_hidden_dim + 1),dtype=float)
    for k in range(batch_size):
        for g in range(n_g):
            # Embedding dimension starts after feature_dim
            # embedding shape is (batch_size, n_e, rnn_hidden_dim)
            embedding_start_idx = actual_feature_dim
            # Improved embedding aggregation: weighted average based on expert load
            # 根据expert的负载进行加权，高负载expert的embedding权重更大
            aggregation_method = getattr(configs, 'embedding_aggregation_method', 'weighted_by_load')
            min_weight = getattr(configs, 'embedding_aggregation_min_weight', 1e-6)
            aggregated_embedding = aggregate_expert_embeddings(
                embedding, replica_map, data, k, g, n_e, 
                aggregation_method=aggregation_method, 
                min_weight=min_weight
            )
            gpu_node[k, g, embedding_start_idx:] = aggregated_embedding
    # Copy current state nodes (first n_g nodes) and mark as current (type=0)
    update_nodes[: , :n_g , :-1] = gpu_node[: , :n_g , : ]  # Copy features
    update_nodes[: , :n_g , -1] = 0.0  # Mark as current state nodes
    
    for k in range(batch_size):
        # Copy current state to potential state (second n_g nodes) and mark as potential (type=1)
        update_nodes[k, n_g : n_g * 2, :-1] = update_nodes[k , : n_g, :-1]  # Copy features (excluding type marker)
        update_nodes[k, n_g : n_g * 2, -1] = 1.0  # Mark as potential state nodes
        # Fix: gpu_ind should be calculated based on experts per GPU
        # Each GPU has (n_e // n_g) experts if n_e >= n_g, otherwise each expert maps to a GPU
        if n_e >= n_g:
            experts_per_gpu = n_e // n_g
            if experts_per_gpu > 0:
                gpu_ind = exp_index[k] // experts_per_gpu
            else:
                # Fallback: if n_e < n_g, map expert index directly (shouldn't happen in normal cases)
                gpu_ind = exp_index[k] % n_g
        else:
            # If n_e < n_g, each expert maps to one GPU (round-robin)
            gpu_ind = exp_index[k] % n_g
        # Ensure gpu_ind is within valid range
        gpu_ind = max(0, min(gpu_ind, n_g - 1))
        for gp in range(n_g) :
            if gp == gpu_ind:
                continue
            sum_replica = sum(replica_map[k , : , gp])
            embedding_start_idx = actual_feature_dim
            # Update potential state nodes (indices n_g to n_g*2)
            # Note: Last dimension is node_type marker, so feature indices are shifted
            if replica_map[k, exp_index[k], gp] == 1:
                # Removing expert from this GPU in potential state
                update_nodes[k , gp + n_g , 0] -= data[k, exp_index[k] , gp] 
                update_nodes[k , gp + n_g , 1] += data[k, exp_index[k] , gp] 
                update_nodes[k , gp + n_g , 2] -= 1 
                
                # Update embedding using weighted average (consistent with main aggregation)
                # 创建临时replica_map（移除当前expert）来重新计算embedding
                temp_replica_map = replica_map[k, :, gp].copy()
                temp_replica_map[exp_index[k]] = 0  # 移除当前expert
                # 重新计算聚合embedding（使用临时replica_map）
                aggregation_method = getattr(configs, 'embedding_aggregation_method', 'weighted_by_load')
                min_weight = getattr(configs, 'embedding_aggregation_min_weight', 1e-6)
                # 创建临时replica_map数组用于函数调用（使用正确的batch索引k）
                temp_replica_map_full = np.zeros((1, n_e, n_g), dtype=np.int32)
                temp_replica_map_full[0, :, gp] = temp_replica_map
                # 创建临时data数组（使用batch k）
                temp_data = data[k:k+1, :, :]  # 保持batch维度
                temp_embedding = embedding[k:k+1, :, :]  # 保持batch维度
                aggregated_embedding = aggregate_expert_embeddings(
                    temp_embedding, temp_replica_map_full, temp_data, 0, gp, n_e,
                    aggregation_method=aggregation_method,
                    min_weight=min_weight
                )
                update_nodes[k , gp + n_g , embedding_start_idx:-1] = aggregated_embedding
            else:
                # Adding expert to this GPU in potential state
                update_nodes[k , gp + n_g , 0] += data[k , exp_index[k], gp] 
                update_nodes[k , gp + n_g , 1] -= data[k , exp_index[k], gp] 
                update_nodes[k , gp + n_g , 2] += 1
                
                # Update embedding using weighted average (consistent with main aggregation)
                # 创建临时replica_map（添加当前expert）来重新计算embedding
                temp_replica_map = replica_map[k, :, gp].copy()
                temp_replica_map[exp_index[k]] = 1  # 添加当前expert
                # 重新计算聚合embedding（使用临时replica_map）
                aggregation_method = getattr(configs, 'embedding_aggregation_method', 'weighted_by_load')
                min_weight = getattr(configs, 'embedding_aggregation_min_weight', 1e-6)
                # 创建临时replica_map数组用于函数调用（使用正确的batch索引k）
                temp_replica_map_full = np.zeros((1, n_e, n_g), dtype=np.int32)
                temp_replica_map_full[0, :, gp] = temp_replica_map
                # 创建临时data数组（使用batch k）
                temp_data = data[k:k+1, :, :]  # 保持batch维度
                temp_embedding = embedding[k:k+1, :, :]  # 保持batch维度
                aggregated_embedding = aggregate_expert_embeddings(
                    temp_embedding, temp_replica_map_full, temp_data, 0, gp, n_e,
                    aggregation_method=aggregation_method,
                    min_weight=min_weight
                )
                update_nodes[k , gp + n_g , embedding_start_idx:-1] = aggregated_embedding

    return update_nodes
        

# calculate update links
def update_gpu_links(gpu_link, exp_index, n_e, n_g, replica_map, data,token_size,data_size,expert_size):
    batch_size = gpu_link.shape[0]
    update_links = np.zeros((batch_size, n_g * 2, n_g * 2, 1),dtype=float)
    for k in range(batch_size):
        update_links[k , :n_g , :n_g, 0] = gpu_link[k , :n_g, :n_g, 3]
        # Fix: gpu_ind should be calculated based on experts per GPU
        # Each GPU has (n_e // n_g) experts if n_e >= n_g, otherwise each expert maps to a GPU
        if n_e >= n_g:
            experts_per_gpu = n_e // n_g
            if experts_per_gpu > 0:
                gpu_ind = exp_index[k] // experts_per_gpu
            else:
                # Fallback: if n_e < n_g, map expert index directly (shouldn't happen in normal cases)
                gpu_ind = exp_index[k] % n_g
        else:
            # If n_e < n_g, each expert maps to one GPU (round-robin)
            gpu_ind = exp_index[k] % n_g
        # Ensure gpu_ind is within valid range
        gpu_ind = max(0, min(gpu_ind, n_g - 1))
        for from_gp in range(n_g):
            for to_gp in range(n_g):
                if from_gp == to_gp:
                    continue
                bandwith =  gpu_link[k , from_gp , to_gp , 0]
                if replica_map[k , exp_index[k], from_gp] == 1 and to_gp == gpu_ind:
                    update_links[k , from_gp + n_g , to_gp , 0] = update_links[k , from_gp , to_gp , 0] + 4 * data[k , exp_index[k], from_gp] * token_size *data_size / (bandwith) 
                    update_links[k , to_gp, from_gp + n_g , 0] = update_links[k , to_gp , from_gp , 0] - 2 * expert_size * data_size / (bandwith)
                    update_links[k , from_gp + n_g , to_gp + n_g , 0] = update_links[k , from_gp + n_g , to_gp , 0] 
                    update_links[k , to_gp + n_g, from_gp + n_g , 0] = update_links[k , to_gp, from_gp + n_g , 0]
                elif replica_map[k , exp_index[k], from_gp] == 0 and to_gp == gpu_ind:
                    update_links[k , from_gp + n_g , to_gp , 0] = update_links[k , from_gp , to_gp , 0] - 4 * data[k , exp_index[k], from_gp] * token_size *data_size / (bandwith) 
                    update_links[k , to_gp, from_gp + n_g , 0] = update_links[k , to_gp , from_gp , 0] + 2 * expert_size * data_size / (bandwith)
                    update_links[k , from_gp + n_g , to_gp + n_g , 0] = update_links[k , from_gp + n_g , to_gp , 0] 
                    update_links[k , to_gp + n_g, from_gp + n_g , 0] = update_links[k , to_gp, from_gp + n_g , 0]
                else:
                    update_links[k , from_gp + n_g , to_gp , 0] = update_links[k , from_gp , to_gp , 0]
                    update_links[k , from_gp , to_gp + n_g , 0] = update_links[k , from_gp , to_gp , 0]
                    update_links[k , from_gp + n_g , to_gp + n_g, 0] = update_links[k , from_gp , to_gp , 0]
    return update_links

# reward calculation
# build baseline model
def calculate_reward(replica_p,n_g,n_e,expert_gradsize,token_size,gpu_links,expert_load,token_num):
    '''
    Calculate training iteration latency based on replica placement and GPU load.
    
    Args:
        replica_p: [n_e, n_g] replica placement map
        n_g: number of GPUs
        n_e: number of experts (global)
        expert_gradsize: expert parameter size
        token_size: token size
        gpu_links: [n_g, n_g, 4] GPU communication links [bandwidth, comm_time, replica_time, total_time]
        expert_load: [n_g, feature_dim] GPU load features [compute_ratio, comm_ratio, replica_count, ...]
        token_num: number of tokens
    
    Returns:
        T_latency: maximum latency across all GPUs
    '''
    # Latency = max over all GPUs of:
    #   - Communication time (sum of incoming comm links)
    #   - Computation time (compute_ratio * token_size^2 * ops / FLOPS)
    #   - Replica transfer time (considering parallel transfer and bandwidth contention)
    # Note: Replica transfer is bidirectional (send and receive), so we multiply by 2
    T_latency = max([
        sum(gpu_links[:, g, 1]) +  # Sum of incoming communication times
        expert_load[g, 0] * (token_size ** 2) * 2 * 4 * 3 / configs.FLOPS +  # Computation time
        _calculate_replica_transfer_time_with_bandwidth_contention(g, gpu_links, expert_gradsize, n_g) * 2  # Replica transfer time (unidirectional) * 2 for bidirectional
        for g in range(n_g)
    ])
    return T_latency


def _calculate_replica_transfer_time_with_bandwidth_contention(target_gpu, gpu_links, expert_size, n_g):
    '''
    Calculate replica transfer time considering parallel transfer and bandwidth contention.
    
    When multiple GPUs simultaneously transfer replicas to target_gpu, they compete for
    the receiving bandwidth of target_gpu. We use two models:
    1. If transfers are truly parallel (different physical links): take max
    2. If transfers share bandwidth (same physical link): sum total data and divide by bandwidth
    
    Note: In premoe implementation (batch_isend_irecv), multiple experts are transferred in parallel
    using the same bandwidth, so we need to consider bandwidth contention.
    
    Args:
        target_gpu: target GPU index
        gpu_links: [n_g, n_g, 4] GPU communication links [bandwidth, comm_time, replica_time, total_time]
                  gpu_links[i, j, 0]: bandwidth from GPU i to GPU j
                  gpu_links[i, j, 2]: replica transfer time from GPU i to GPU j
        expert_size: expert parameter size (used for backward calculation)
        n_g: number of GPUs
    
    Returns:
        replica_transfer_time: total replica transfer time considering bandwidth contention (unidirectional)
    '''
    # Get all incoming replica transfer times and bandwidths
    incoming_replica_times = []
    incoming_bandwidths = []
    total_replica_data_size = 0.0
    
    for source_gpu in range(n_g):
        if source_gpu != target_gpu:
            # gpu_links[source_gpu, target_gpu, 2] is the replica transfer time from source_gpu to target_gpu
            replica_time = gpu_links[source_gpu, target_gpu, 2]
            bandwidth = gpu_links[source_gpu, target_gpu, 0]
            
            if replica_time > 1e-9 and bandwidth > 1e-9:  # Only consider non-zero transfers
                incoming_replica_times.append(replica_time)
                incoming_bandwidths.append(bandwidth)
                # Reverse calculate data size from replica_time
                # Formula: replica_time = replica_count * (2 * expert_size * data_size) / bandwidth
                # So: replica_count * 2 * expert_size * data_size = replica_time * bandwidth
                # We use this to estimate total data size for bandwidth contention calculation
                estimated_data_size = replica_time * bandwidth
                total_replica_data_size += estimated_data_size
    
    if len(incoming_replica_times) == 0:
        return 0.0
    elif len(incoming_replica_times) == 1:
        # Single transfer, no contention
        return incoming_replica_times[0]
    else:
        # Multiple transfers: consider bandwidth contention
        # Model 1: Parallel transfers on different links (optimistic) - take max
        # Model 2: Shared bandwidth (pessimistic) - sum total data and divide by min bandwidth
        # We use a hybrid approach based on bandwidth similarity
        
        min_bandwidth = min(incoming_bandwidths)
        max_bandwidth = max(incoming_bandwidths)
        if max_bandwidth > 1e-9:
            bandwidth_variance = (max_bandwidth - min_bandwidth) / max_bandwidth
        else:
            bandwidth_variance = 0.0
        
        # If bandwidths differ significantly (>30%), assume parallel (different physical links)
        # This accounts for intra-node vs inter-node bandwidth differences
        if bandwidth_variance > 0.3:
            # Parallel transfers: take maximum (each uses its own physical link)
            # This is optimistic but realistic when bandwidths differ significantly
            max_transfer_time = max(incoming_replica_times)
            return max_transfer_time
        else:
            # Shared bandwidth: transfers compete for the same physical link
            # Calculate total data size and divide by effective bandwidth
            # Use minimum bandwidth as conservative estimate (worst-case contention)
            effective_bandwidth = min_bandwidth  # Conservative: use minimum available bandwidth
            
            # Recalculate transfer time with bandwidth contention
            # replica_time = (total_data_size) / effective_bandwidth
            # But we need to account for the coefficient: 2 * expert_size * data_size
            # Actually, since total_replica_data_size already includes the coefficient effect,
            # we can directly use: replica_time = total_replica_data_size / effective_bandwidth
            # However, this might double-count the coefficient, so we use a more conservative approach:
            # Sum of replica_times weighted by bandwidth ratio
            if effective_bandwidth > 1e-9:
                # Conservative model: sum all data sizes and divide by min bandwidth
                # This assumes worst-case contention where all transfers compete
                replica_transfer_time = total_replica_data_size / effective_bandwidth
            else:
                # Fallback: use maximum transfer time
                replica_transfer_time = max(incoming_replica_times)
            
            return replica_transfer_time

def calculate_baseline_latency(data, n_g, n_e, exp_per_gpu, token_size, expert_size, gpu_links_base):
    '''
    Simplified baseline latency calculation: assumes no replicas (each expert only on original GPU).
    This is more efficient and less error-prone than manually reconstructing baseline state.
    
    Args:
        data: [batch_size, n_e, n_g] or [n_e, n_g] token distribution
        n_g: number of GPUs
        n_e: global number of experts
        exp_per_gpu: experts per GPU (n_e // n_g)
        token_size: token size
        expert_size: expert parameter size
        gpu_links_base: [n_g, n_g] or [n_g, n_g, ...] base bandwidth matrix
    
    Returns:
        baseline_latency: baseline latency (no replicas scenario), scalar or array
    '''
    # Handle input shape
    if len(data.shape) == 2:
        data = data[np.newaxis, :, :]  # [1, n_e, n_g]
    batch_size = data.shape[0]
    
    # Extract bandwidth matrix (handle different shapes)
    if len(gpu_links_base.shape) >= 2:
        bandwidth_matrix = gpu_links_base[:, :] if gpu_links_base.shape[0] == n_g else gpu_links_base[0, :, :]
    else:
        # Fallback: use a default bandwidth if shape doesn't match
        bandwidth_matrix = np.ones((n_g, n_g)) * configs.inter_nodebd
    
    baseline_latencies = []
    for k in range(batch_size):
        # In baseline: no replicas, each expert only on original GPU
        # So all tokens need to be transferred to original GPU
        comm_coeff = 4 * token_size * 4  # data_size = 4
        
        # Compute communication links for baseline (all tokens need transfer)
        baseline_comm = np.zeros((n_g, n_g))
        for i in range(n_g):
            for j in range(n_g):
                if i != j:
                    bandwidth = bandwidth_matrix[i, j] if bandwidth_matrix.shape[0] > i and bandwidth_matrix.shape[1] > j else configs.inter_nodebd
                    if bandwidth < 1e-6:  # Avoid division by zero
                        bandwidth = configs.inter_nodebd
                    # Tokens from GPU j's experts to GPU i (all need transfer in baseline)
                    j_expert_range = slice(j * exp_per_gpu, (j + 1) * exp_per_gpu)
                    token_count_ij = np.sum(data[k, j_expert_range, i])
                    baseline_comm[i, j] = comm_coeff * token_count_ij / bandwidth
        
        # Compute GPU load for baseline
        baseline_load = np.zeros((n_g, 2))  # [compute_ratio, comm_ratio]
        for gp in range(n_g):
            # Each GPU processes its own experts + receives tokens from other GPUs
            gp_expert_range = slice(gp * exp_per_gpu, (gp + 1) * exp_per_gpu)
            local_tokens = np.sum(data[k, gp_expert_range, gp])  # Local tokens
            remote_tokens = np.sum(data[k, gp_expert_range, :]) - local_tokens  # Remote tokens (need transfer)
            
            baseline_load[gp, 1] = remote_tokens  # Communication ratio
            baseline_load[gp, 0] = local_tokens + remote_tokens  # Computation ratio (all tokens processed)
        
        # Calculate latency: max over GPUs
        # Note: baseline has no replica transfer (replica_time = 0)
        # Formula matches calculate_reward: comm_time + comp_time + replica_time (0 for baseline)
        # calculate_reward uses: sum(gpu_links[:, g, 1]) + expert_load[g, 0] * (token_size^2) * 2 * 4 * 3 / FLOPS + sum(gpu_links[:, g, 2]) * 2
        # For baseline: replica_time = 0, so we omit the last term
        latency = max([
            sum(baseline_comm[:, g]) +  # Communication time (sum of incoming comm links, matches gpu_links[:, g, 1])
            baseline_load[g, 0] * (token_size ** 2) * 2 * 4 * 3 / configs.FLOPS  # Computation time (matches expert_load[g, 0] * ...)
            # No replica transfer time in baseline (replica_time = 0, so sum(gpu_links[:, g, 2]) * 2 = 0)
            for g in range(n_g)
        ])
        baseline_latencies.append(latency)
    
    # Return scalar for single sample, array for batch
    if len(baseline_latencies) == 1:
        return baseline_latencies[0]
    else:
        return np.array(baseline_latencies)

def calculate_average_except_one(matrix):
    total = 0  # 用于存储非1元素的总和
    count = 0  # 用于统计非1元素的数量

    # 遍历二维列表
    for row in matrix:
        for element in row:
            total += element
            count += 1

    # 计算平均值（避免除以0的情况）
    if count == 0:
        return 0  # 如果没有非1元素，返回0
    else:
        return total / count

def calcu_loadbalance(expert_load, n_e, n_g):
    total_tk =  np.sum(expert_load[:, 0])
    return max([(expert_load[gp, 0] * n_g / total_tk ) for gp in range(n_g)])

def caclu_r(H, history,bandwidth,throughput):
    H = [k[0] for k in H]
    # print("H = ", H)
    A2A = max(H) * configs.token_size / bandwidth
    Comp = max(H) * throughput
    Send = max(np.sum(history,axis = 1)) * configs.expert_size * 2 * configs.data_size/ bandwidth
    return 4*A2A + 3*Comp + 2*Send
    
    