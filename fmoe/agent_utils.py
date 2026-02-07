from torch.distributions.categorical import Categorical
import numpy as np
import torch
from .Params import configs

def select_gpus(p, prob_high, prob_low):
    gpu_selection = torch.full_like(p, -1, dtype=torch.int)
    gpu_selection[p > prob_high] = 1
    gpu_selection[p < prob_low] = 0
    return gpu_selection

def eval_actions(p, actions):
    softmax_dist = Categorical(p)
    ret = softmax_dist.log_prob(actions).reshape(-1)
    entropy = softmax_dist.entropy().mean()
    return ret, entropy

def greedy_select_action(p, candidate, expert_nodes, expert_links):
    _, index = p.squeeze(-1).max(1)
    expert_select = []
    expert_node = []
    expert_adj = []
    for i in range(index.size(0)):
        a = candidate[i][index[i]]
        expert_select.append(a)
        b = expert_nodes[i][index[i]]
        expert_node.append(b)
        c = expert_links[i][index[i],:]['affinity']
        expert_adj.append(c)
    expert_select = torch.stack(expert_select, 0)
    expert_node = torch.stack(expert_node, 0)
    return expert_select, expert_node, expert_adj

def sample_select_action(p, candidate):
    dist = Categorical(p.squeeze())
    s = dist.sample()
    return candidate[s]


def aggregate_expert_embeddings(embedding, replica_map, data, k, g, n_e, aggregation_method='weighted_by_load', min_weight=1e-6):
    """Aggregate expert embeddings to GPU node."""
    replica_count = sum(replica_map[k, :, g])
    if replica_count == 0:
        return np.zeros(embedding.shape[2], dtype=np.float32)
    
    if aggregation_method == 'weighted_by_load':
        weights = np.array([data[k, e, g] if replica_map[k, e, g] == 1 else 0.0 
                          for e in range(n_e)], dtype=np.float32)
        weight_sum = weights.sum()
        if weight_sum > min_weight:
            weights = weights / weight_sum
        else:
            weights = np.ones(n_e, dtype=np.float32) / replica_count
            for e in range(n_e):
                if replica_map[k, e, g] != 1:
                    weights[e] = 0.0
            weights = weights / (weights.sum() + min_weight)
        
        aggregated_embedding = np.zeros(embedding.shape[2], dtype=np.float32)
        for e in range(n_e):
            if replica_map[k, e, g] == 1:
                aggregated_embedding += embedding[k, e, :] * weights[e]
        return aggregated_embedding
    else:
        weighted_embedding = sum([embedding[k, e, :] if replica_map[k, e, g] == 1 else np.zeros(embedding.shape[2]) 
                                 for e in range(n_e)])
        return weighted_embedding / replica_count


def update_gpu_nodes(gpu_node, exp_index, n_e, n_g, replica_map, data, embedding):
    """Update GPU nodes: create 2*n_g nodes (current + potential states)."""
    batch_size = gpu_node.shape[0]
    actual_feature_dim = gpu_node.shape[2] - configs.rnn_hidden_dim
    update_nodes = np.zeros((batch_size, n_g * 2, actual_feature_dim + configs.rnn_hidden_dim + 1), dtype=float)
    
    for k in range(batch_size):
        for g in range(n_g):
            embedding_start_idx = actual_feature_dim
            aggregation_method = getattr(configs, 'embedding_aggregation_method', 'weighted_by_load')
            min_weight = getattr(configs, 'embedding_aggregation_min_weight', 1e-6)
            aggregated_embedding = aggregate_expert_embeddings(
                embedding, replica_map, data, k, g, n_e, 
                aggregation_method=aggregation_method, 
                min_weight=min_weight
            )
            gpu_node[k, g, embedding_start_idx:] = aggregated_embedding
    
    # Current state nodes (first n_g nodes, type=0)
    update_nodes[:, :n_g, :-1] = gpu_node[:, :n_g, :]
    update_nodes[:, :n_g, -1] = 0.0
    
    for k in range(batch_size):
        # Potential state nodes (second n_g nodes, type=1)
        update_nodes[k, n_g:n_g * 2, :-1] = update_nodes[k, :n_g, :-1]
        update_nodes[k, n_g:n_g * 2, -1] = 1.0
        
        if n_e >= n_g:
            experts_per_gpu = n_e // n_g
            gpu_ind = exp_index[k] // experts_per_gpu if experts_per_gpu > 0 else exp_index[k] % n_g
        else:
            gpu_ind = exp_index[k] % n_g
        gpu_ind = max(0, min(gpu_ind, n_g - 1))
        
        for gp in range(n_g):
            if gp == gpu_ind:
                continue
            embedding_start_idx = actual_feature_dim
            
            if replica_map[k, exp_index[k], gp] == 1:
                # Removing expert in potential state
                update_nodes[k, gp + n_g, 0] -= data[k, exp_index[k], gp]
                update_nodes[k, gp + n_g, 1] += data[k, exp_index[k], gp]
                update_nodes[k, gp + n_g, 2] -= 1
                
                temp_replica_map = replica_map[k, :, gp].copy()
                temp_replica_map[exp_index[k]] = 0
                temp_replica_map_full = np.zeros((1, n_e, n_g), dtype=np.int32)
                temp_replica_map_full[0, :, gp] = temp_replica_map
                temp_data = data[k:k+1, :, :]
                temp_embedding = embedding[k:k+1, :, :]
                aggregated_embedding = aggregate_expert_embeddings(
                    temp_embedding, temp_replica_map_full, temp_data, 0, gp, n_e,
                    aggregation_method=aggregation_method,
                    min_weight=min_weight
                )
                update_nodes[k, gp + n_g, embedding_start_idx:-1] = aggregated_embedding
            else:
                # Adding expert in potential state
                update_nodes[k, gp + n_g, 0] += data[k, exp_index[k], gp]
                update_nodes[k, gp + n_g, 1] -= data[k, exp_index[k], gp]
                update_nodes[k, gp + n_g, 2] += 1
                
                temp_replica_map = replica_map[k, :, gp].copy()
                temp_replica_map[exp_index[k]] = 1
                temp_replica_map_full = np.zeros((1, n_e, n_g), dtype=np.int32)
                temp_replica_map_full[0, :, gp] = temp_replica_map
                temp_data = data[k:k+1, :, :]
                temp_embedding = embedding[k:k+1, :, :]
                aggregated_embedding = aggregate_expert_embeddings(
                    temp_embedding, temp_replica_map_full, temp_data, 0, gp, n_e,
                    aggregation_method=aggregation_method,
                    min_weight=min_weight
                )
                update_nodes[k, gp + n_g, embedding_start_idx:-1] = aggregated_embedding

    return update_nodes
        

def update_gpu_links(gpu_link, exp_index, n_e, n_g, replica_map, data, token_size, data_size, expert_size):
    """Update GPU links for potential state nodes."""
    batch_size = gpu_link.shape[0]
    update_links = np.zeros((batch_size, n_g * 2, n_g * 2, 1), dtype=float)
    for k in range(batch_size):
        update_links[k, :n_g, :n_g, 0] = gpu_link[k, :n_g, :n_g, 3]
        
        if n_e >= n_g:
            experts_per_gpu = n_e // n_g
            gpu_ind = exp_index[k] // experts_per_gpu if experts_per_gpu > 0 else exp_index[k] % n_g
        else:
            gpu_ind = exp_index[k] % n_g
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

def calculate_reward(replica_p, n_g, n_e, expert_gradsize, token_size, gpu_links, expert_load, token_num,
                     latency_baseline=None, load_balance_baseline=None, return_components=False):
    """
    Calculate reward: r_t = alpha*(Lat_original-Lat)/Lat_original + beta*(sigma_original-sigma)/sigma_original
                      - gamma*(R_t/R_max)^2 - delta*C_comm/(C_comm+C_comp)
    """
    rl_comm_scale = getattr(configs, "rl_comm_scale", 1.0)
    rl_compute_scale = getattr(configs, "rl_compute_scale", 1.0)
    rl_replica_penalty_scale = getattr(configs, "rl_replica_penalty_scale", 1.0)

    T_latency = max([
        rl_comm_scale * sum(gpu_links[:, g, 1]) +
        rl_compute_scale * expert_load[g, 0] * (token_size ** 2) * 2 * 4 * 3 / configs.FLOPS +
        rl_replica_penalty_scale * _calculate_replica_transfer_time_with_bandwidth_contention(
            g, gpu_links, expert_gradsize, n_g
        ) * 2
        for g in range(n_g)
    ])
    
    alpha = getattr(configs, "reward_alpha", 8.0)
    beta = getattr(configs, "reward_beta", 2.0)
    gamma = getattr(configs, "reward_gamma", 3.0)
    delta = getattr(configs, "reward_delta", 1.0)
    
    if latency_baseline is not None and latency_baseline > 1e-6:
        r_perf = alpha * (latency_baseline - T_latency) / latency_baseline
    else:
        r_perf = -alpha * T_latency / (T_latency + 1.0)
    
    sigma_current = calculate_load_balance_std(expert_load, n_g)
    if load_balance_baseline is not None and load_balance_baseline > 1e-6:
        r_balance = beta * (load_balance_baseline - sigma_current) / load_balance_baseline
    else:
        r_balance = -beta * sigma_current / (sigma_current + 1.0)
    
    R_t = float(np.sum(replica_p))
    R_max = float(n_e * n_g)
    r_replica = -gamma * ((R_t / R_max) ** 2) if R_max > 1e-6 else 0.0
    
    C_comm = sum([sum(gpu_links[:, g, 1]) for g in range(n_g)])
    C_comp = sum([expert_load[g, 0] * (token_size ** 2) * 2 * 4 * 3 / configs.FLOPS for g in range(n_g)])
    r_comm = -delta * (C_comm / (C_comm + C_comp)) if (C_comm + C_comp) > 1e-6 else 0.0
    
    reward = r_perf + r_balance + r_replica + r_comm
    
    if return_components:
        components = {
            'latency': T_latency,
            'latency_baseline': latency_baseline,
            'load_balance': sigma_current,
            'load_balance_baseline': load_balance_baseline,
            'replica_cost': R_t / R_max if R_max > 1e-6 else 0.0,
            'comm_efficiency': C_comm / (C_comm + C_comp) if (C_comm + C_comp) > 1e-6 else 0.0,
            'r_perf': r_perf,
            'r_balance': r_balance,
            'r_replica': r_replica,
            'r_comm': r_comm,
            'reward': reward
        }
        return reward, components
    else:
        return reward


def _calculate_replica_transfer_time_with_bandwidth_contention(target_gpu, gpu_links, expert_size, n_g):
    """Calculate replica transfer time considering bandwidth contention."""
    incoming_replica_times = []
    incoming_bandwidths = []
    total_replica_data_size = 0.0
    
    for source_gpu in range(n_g):
        if source_gpu != target_gpu:
            replica_time = gpu_links[source_gpu, target_gpu, 2]
            bandwidth = gpu_links[source_gpu, target_gpu, 0]
            if replica_time > 1e-9 and bandwidth > 1e-9:
                incoming_replica_times.append(replica_time)
                incoming_bandwidths.append(bandwidth)
                total_replica_data_size += replica_time * bandwidth
    
    if len(incoming_replica_times) == 0:
        return 0.0
    elif len(incoming_replica_times) == 1:
        return incoming_replica_times[0]
    else:
        min_bandwidth = min(incoming_bandwidths)
        max_bandwidth = max(incoming_bandwidths)
        bandwidth_variance = (max_bandwidth - min_bandwidth) / max_bandwidth if max_bandwidth > 1e-9 else 0.0
        
        if bandwidth_variance > 0.3:
            return max(incoming_replica_times)
        else:
            effective_bandwidth = min_bandwidth
            return total_replica_data_size / effective_bandwidth if effective_bandwidth > 1e-9 else max(incoming_replica_times)

def calculate_baseline_latency(data, n_g, n_e, exp_per_gpu, token_size, expert_size, gpu_links_base):
    """Calculate baseline latency (no replicas)."""
    if len(data.shape) == 2:
        data = data[np.newaxis, :, :]
    batch_size = data.shape[0]
    
    if len(gpu_links_base.shape) >= 2:
        bandwidth_matrix = gpu_links_base[:, :] if gpu_links_base.shape[0] == n_g else gpu_links_base[0, :, :]
    else:
        bandwidth_matrix = np.ones((n_g, n_g)) * configs.inter_nodebd
    
    baseline_latencies = []
    baseline_comm_scale = getattr(configs, "baseline_comm_scale", 1.0)
    baseline_compute_scale = getattr(configs, "baseline_compute_scale", 1.0)
    
    for k in range(batch_size):
        comm_coeff = 4 * token_size * 4
        baseline_comm = np.zeros((n_g, n_g))
        for i in range(n_g):
            for j in range(n_g):
                if i != j:
                    bandwidth = bandwidth_matrix[i, j] if bandwidth_matrix.shape[0] > i and bandwidth_matrix.shape[1] > j else configs.inter_nodebd
                    if bandwidth < 1e-6:
                        bandwidth = configs.inter_nodebd
                    j_expert_range = slice(j * exp_per_gpu, (j + 1) * exp_per_gpu)
                    token_count_ij = np.sum(data[k, j_expert_range, i])
                    baseline_comm[i, j] = comm_coeff * token_count_ij / bandwidth
        
        baseline_load = np.zeros((n_g, 2))
        for gp in range(n_g):
            gp_expert_range = slice(gp * exp_per_gpu, (gp + 1) * exp_per_gpu)
            local_tokens = np.sum(data[k, gp_expert_range, gp])
            remote_tokens = np.sum(data[k, gp_expert_range, :]) - local_tokens
            baseline_load[gp, 1] = remote_tokens
            baseline_load[gp, 0] = local_tokens + remote_tokens
        
        latency = max([
            baseline_comm_scale * sum(baseline_comm[:, g]) +
            baseline_compute_scale * baseline_load[g, 0] * (token_size ** 2) * 2 * 4 * 3 / configs.FLOPS
            for g in range(n_g)
        ])
        baseline_latencies.append(latency)
    
    return baseline_latencies[0] if len(baseline_latencies) == 1 else np.array(baseline_latencies)

def calculate_average_except_one(matrix):
    total = 0
    count = 0
    for row in matrix:
        for element in row:
            total += element
            count += 1
    return 0 if count == 0 else total / count

def calcu_loadbalance(expert_load, n_e, n_g):
    total_tk = np.sum(expert_load[:, 0])
    return max([(expert_load[gp, 0] * n_g / total_tk) for gp in range(n_g)])

def calculate_load_balance_std(expert_load, n_g):
    """Calculate load balance standard deviation."""
    if expert_load is None or n_g == 0:
        return 0.0
    compute_ratios = expert_load[:, 0] if expert_load.shape[0] == n_g else expert_load[:n_g, 0]
    if len(compute_ratios) == 0:
        return 0.0
    mean_load = np.mean(compute_ratios)
    variance = np.mean((compute_ratios - mean_load) ** 2)
    return float(np.sqrt(variance + 1e-9))

def caclu_r(H, history, bandwidth, throughput):
    H = [k[0] for k in H]
    A2A = max(H) * configs.token_size / bandwidth
    Comp = max(H) * throughput
    Send = max(np.sum(history, axis=1)) * configs.expert_size * 2 * configs.data_size / bandwidth
    return 4 * A2A + 3 * Comp + 2 * Send
    
    