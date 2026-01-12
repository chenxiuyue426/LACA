import multiprocessing as mp
import torch
import numpy as np
from torch import nn
from .PPOwithValue import PPO
from .Params import configs
import os
import time
from .Simulate_Env import Simulate_Env
from .Params import configs
from .agent_utils import update_gpu_nodes, update_gpu_links
import traceback
import queue

# RL Inference Thread
def rl_infer_worker(to_rl_q, from_rl_q, weight_q, mem_pool, done_event, timeout=None):
    '''
    to_rl_q: request queue for RL inference
    from_rl_q: response queue for RL inference
    weight_q: queue for sharing model weights
    mem_pool: shared memory pool for storing experiences
    done_event: event to signal termination
    timeout: timeout for queue.get() (None for blocking, default from configs)
    '''
    # Allow overriding n_e from environment variable (must match --fmoe-num-experts)
    # This is the number of experts per GPU
    n_e = int(os.environ.get('FMOE_RL_N_E', configs.n_e))
    # Get actual WORLD_SIZE from environment variable (set by torchrun)
    # This is the actual number of GPUs, not configs.n_g which may be hardcoded
    actual_world_size = int(os.environ.get('WORLD_SIZE', str(configs.n_g)))
    # Initialize PPO with actual world_size and n_e to fix k parameter mismatch
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
         n_e=n_e,  # Use runtime n_e (may be overridden by environment variable)
         n_g=actual_world_size,  # Use actual_world_size instead of configs.n_g
         num_layers=configs.num_layers,
         neighbor_pooling_type=configs.neighbor_pooling_type,
         input_dim=configs.input_dim,
         hidden_dim=configs.hidden_dim,
         num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
         num_mlp_layers_actor=configs.num_mlp_layers_actor,
         hidden_dim_actor=configs.hidden_dim_actor,
         num_mlp_layers_critic=configs.num_mlp_layers_critic,
         hidden_dim_critic=configs.hidden_dim_critic)
    
    # Allow overriding ckpt_path from environment variable (for BERT training)
    # Priority: environment variable > configs.ckpt_path
    # 检查是否禁用checkpoint加载（从头开始训练）
    load_checkpoint = os.environ.get('FMOE_RL_LOAD_CHECKPOINT', '0')
    load_checkpoint = load_checkpoint in ('1', 'ON', 'on', 'True', 'true')
    
    if load_checkpoint:
        rl_ckpt_path = os.environ.get('FMOE_RL_CHECKPOINT_PATH', None)
        if rl_ckpt_path is None:
            rl_ckpt_path = configs.ckpt_path
        
        if rl_ckpt_path is not None and rl_ckpt_path.strip():
            expert_ckpt_path = os.path.join(rl_ckpt_path, "policy_expert.pth")
            gpu_ckpt_path = os.path.join(rl_ckpt_path, "policy_gpu.pth")
            if os.path.exists(expert_ckpt_path) and os.path.exists(gpu_ckpt_path):
                expert_ckpt = torch.load(expert_ckpt_path, map_location='cpu')
                gpu_ckpt = torch.load(gpu_ckpt_path, map_location='cpu')
                ppo.expert_policy.load_state_dict(expert_ckpt["model_state_dict"])
                ppo.gpu_policy.load_state_dict(gpu_ckpt["model_state_dict"])
                ppo.old_expert_policy.load_state_dict(expert_ckpt["model_state_dict"])
                ppo.old_gpu_policy.load_state_dict(gpu_ckpt["model_state_dict"])
                print(f"[RL Worker] 已加载离线训练的RL模型: {rl_ckpt_path}")
            else:
                print(f"[RL Worker] 警告: RL checkpoint路径不存在: {rl_ckpt_path}，将使用未训练的模型")
        else:
            print(f"[RL Worker] 未设置checkpoint路径，将使用未训练的模型（从头开始）")
    else:
        print(f"[RL Worker] 从头开始训练RL策略（不加载checkpoint）")
    
    # Simulate_Env needs global expert count, not local
    # data passed to reset has shape (1, num_expert * world_size, world_size)
    # so n_e should be num_expert * world_size (global experts)
    global_n_e = n_e * actual_world_size
    env = Simulate_Env(global_n_e, actual_world_size)
    initial = False
    state = 0
    hidden_state = None
    device = torch.device("cpu")
    
    # Get timeout from configs or use default
    if timeout is None:
        timeout = getattr(configs, 'rl_worker_timeout', 0.1)
    
    # Statistics for monitoring
    request_count = 0
    timeout_count = 0
    error_count = 0
    
    while not done_event.is_set():
        # pull the newest weights from the queue (non-blocking)
        try:
            expert_sd, gpu_sd = weight_q.get_nowait()   # ← 一次取两个 dict
            ppo.expert_policy.load_state_dict(expert_sd)
            ppo.gpu_policy.load_state_dict(gpu_sd)
            ppo.expert_policy.eval()
            ppo.gpu_policy.eval()
        except queue.Empty:
            pass
        except Exception as e:
            # Log weight update errors but don't crash
            if error_count % 100 == 0:  # Only log every 100th error to avoid spam
                print(f"[RL Worker] Warning: Error updating weights: {e}")
            error_count += 1
        
        # 反馈回路：从DecisionLogger获取性能反馈数据用于在线学习
        # 定期检查DecisionLogger的最新决策，获取性能反馈
        try:
            if state % 50 == 0 and state > 0:  # 每50步检查一次反馈
                from fmoe.fastermoe.schedule import get_decision_logger
                logger = get_decision_logger()
                if logger.enabled and len(logger.decisions) > 0:
                    # 获取最近的决策反馈（用于在线学习）
                    recent_decisions = logger.get_recent_decisions(n=10)
                    for decision in recent_decisions:
                        # 基于改进率计算reward，用于RL训练
                        improvement = decision.get('improvement', 0.0)
                        # 改进为正奖励，退化为负奖励
                        reward = improvement * 10.0
                        
                        # 如果mem_pool可用，可以考虑将反馈加入经验池
                        # 注意：完整实现需要保存状态信息，这里只是示例接口
                        if mem_pool is not None and abs(reward) > 0.01:  # 只处理有意义的反馈
                            try:
                                # 构建简化的experience（完整实现需要更完整的state-action-reward-next_state-done）
                                # 这里只是示例，实际使用需要根据具体需求调整
                                # experience = (state, action, reward, next_state, done)
                                # mem_pool.append(experience)
                                pass
                            except:
                                pass
        except Exception:
            # 忽略反馈获取错误，不影响推理流程
            pass
        
        # inference and respond to requests (with timeout to avoid blocking)
        try:
            # Use timeout to avoid blocking indefinitely
            state_np = to_rl_q.get(timeout=timeout)
            request_count += 1
            # state_np shape is (num_expert, world_size) = (8, 4)
            # where state_np[j, i] = count of local expert j on rank i
            # Need to convert to (batch_size, global_num_experts, world_size) = (1, 32, 4)
            # where global_expert k corresponds to rank k//num_expert, local_expert k%num_expert
            state_np = np.array(state_np)  # (num_expert, world_size)
            batch_size = 1
            # Convert to global expert format: (batch_size, global_num_experts, world_size)
            global_state_np = np.zeros((batch_size, global_n_e, actual_world_size), dtype=state_np.dtype)
            for global_exp_idx in range(global_n_e):
                local_exp_idx = global_exp_idx % n_e
                # For each rank, copy the count of local expert j
                for rank_idx in range(actual_world_size):
                    global_state_np[0, global_exp_idx, rank_idx] = state_np[local_exp_idx, rank_idx]
            state_np = global_state_np.tolist()
            if initial == False:
                expert_nodes, gpu_links, gpu_nodes, replica_map = env.reset(state_np, configs.simu_tokens, configs.expert_size
                                                                                         ,configs.token_size,configs.rnn_hidden_dim)
                initial = True
            else:
                expert_nodes, gpu_nodes, gpu_links, replica_map = env.step(expert_index.cpu().numpy(),gpu_index.cpu().numpy(),np.array(state_np),state, faster=True)
            with torch.no_grad():
                env_expert_nodes = torch.Tensor(expert_nodes).detach().clone().to(device).requires_grad_(False)
                expert_prob, expert_index , ep_prob , hidden_state,rnn_output = ppo.old_expert_policy(ep_nodes = env_expert_nodes,
                                                                        hidden_state = hidden_state,
                                                                     old_policy = True)
                hidden_one = rnn_output.clone().detach().to(device).requires_grad_(False)
                state_np = np.array(state_np)
                bb_size = state_np.shape[0]

                # n_e should be global expert count, not local expert count per GPU
                global_n_e_for_update = n_e * actual_world_size
                # rnn_output shape is (batch_size, global_num_experts, rnn_hidden_dim)
                # hidden_one should already have shape (bb_size, global_n_e_for_update, rnn_hidden_dim)
                # If not, reshape it
                if hidden_one.shape[1] != global_n_e_for_update:
                    embedding = hidden_one.view(bb_size, global_n_e_for_update, configs.rnn_hidden_dim).cpu().numpy()
                else:
                    embedding = hidden_one.cpu().numpy()
                update_nodes = update_gpu_nodes(gpu_nodes, expert_index.cpu().numpy(), global_n_e_for_update, actual_world_size, replica_map, state_np, embedding)
                update_links = update_gpu_links(gpu_links, expert_index.cpu().numpy(), global_n_e_for_update, actual_world_size, replica_map, state_np, configs.token_size,configs.data_size,configs.expert_size)
                gpu_update_nodes = torch.Tensor(update_nodes).detach().clone().to(device).requires_grad_(False)
                gpu_update_links = torch.Tensor(update_links).detach().clone().to(device).requires_grad_(False)
                
                gpu_prob, gpu_index, gp_prob = ppo.old_gpu_policy(gp_nodes = gpu_update_nodes, 
                                                                gp_links = gpu_update_links,
                                                                old_policy = True)
                del env_expert_nodes
                del gpu_update_links
                del gpu_update_nodes
                state += 1
            from_rl_q.put((int(expert_index[0].cpu().item()), int(gpu_index[0].cpu())))
        except queue.Empty:
            # Queue is empty, continue loop (normal when no requests pending)
            timeout_count += 1
            # Sleep briefly to avoid busy-waiting
            time.sleep(0.001)
            continue
        except queue.Full:
            # Response queue is full, skip this response (should not happen in normal operation)
            if error_count % 100 == 0:
                print(f"[RL Worker] Warning: Response queue is full, dropping response")
            error_count += 1
            continue
        except Exception as e:
            # Handle other exceptions gracefully
            error_count += 1
            if error_count % 10 == 0:  # Log every 10th error to avoid spam
                print(f"[RL Worker] Error processing request: {e}")
                traceback.print_exc()
            continue

# Meta RL Thread
def rl_finetune_worker(mem_pool, weight_q, done_event,
                       batch_size=32, update_every=256):
    '''
    mem_pool: shared memory pool for storing experiences
    weight_q: queue for sharing model weights
    done_event: event to signal termination
    batch_size: number of samples per training batch
    update_every: number of samples before updating the model   
    '''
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
    
    # Allow overriding ckpt_path from environment variable (for BERT training)
    # Priority: environment variable > configs.ckpt_path
    # 检查是否禁用checkpoint加载（从头开始训练）
    load_checkpoint = os.environ.get('FMOE_RL_LOAD_CHECKPOINT', '0')
    load_checkpoint = load_checkpoint in ('1', 'ON', 'on', 'True', 'true')
    
    if load_checkpoint:
        rl_ckpt_path = os.environ.get('FMOE_RL_CHECKPOINT_PATH', None)
        if rl_ckpt_path is None:
            rl_ckpt_path = configs.ckpt_path
        
        if rl_ckpt_path is not None and rl_ckpt_path.strip():
            expert_ckpt_path = os.path.join(rl_ckpt_path, "policy_expert.pth")
            gpu_ckpt_path = os.path.join(rl_ckpt_path, "policy_gpu.pth")
            if os.path.exists(expert_ckpt_path) and os.path.exists(gpu_ckpt_path):
                expert_ckpt = torch.load(expert_ckpt_path)
                gpu_ckpt = torch.load(gpu_ckpt_path)
                ppo.expert_policy.load_state_dict(expert_ckpt["model_state_dict"])
                ppo.gpu_policy.load_state_dict(gpu_ckpt["model_state_dict"])
                ppo.gpu_optimizer.load_state_dict(gpu_ckpt["optimizer_state_dict"])
                ppo.old_expert_policy.load_state_dict(expert_ckpt["model_state_dict"])
                ppo.old_gpu_policy.load_state_dict(gpu_ckpt["model_state_dict"])
                ppo.expert_optimizer.load_state_dict(expert_ckpt["optimizer_state_dict"])
                print(f"[RL Finetune Worker] 已加载离线训练的RL模型: {rl_ckpt_path}")
            else:
                print(f"[RL Finetune Worker] 警告: RL checkpoint路径不存在: {rl_ckpt_path}，将使用未训练的模型")
        else:
            print(f"[RL Finetune Worker] 未设置checkpoint路径，将使用未训练的模型（从头开始）")
    else:
        print(f"[RL Finetune Worker] 从头开始训练RL策略（不加载checkpoint）")
    
    # ASYNC TRAINING: RL训练与MoE训练完全异步执行，不阻塞主训练流程
    # 使用独立的训练循环，定期从mem_pool采样并更新模型
    sample_count = 0
    while not done_event.is_set():
        # 等待足够的经验数据
        if len(mem_pool) < update_every:
            time.sleep(0.1)
            continue

        # ----------- 采样 & 训练（异步执行，不阻塞MoE训练） -----------
        try:
            # 从mem_pool中采样batch_size个经验
            available_samples = min(batch_size, len(mem_pool))
            if available_samples < batch_size:
                # 如果经验不足，使用所有可用经验
                idx = list(range(len(mem_pool)))
            else:
                idx = np.random.choice(len(mem_pool), available_samples, replace=False)
            
            batch = [mem_pool[i] for i in idx]
            
            # 解析经验数据（格式：state, action, reward, next_state, done）
            # 注意：mem_pool中的经验格式需要与rl_infer_worker中保存的格式一致
            if len(batch) > 0 and isinstance(batch[0], (tuple, list)) and len(batch[0]) >= 2:
                states, actions = zip(*[(exp[0], exp[1]) for exp in batch])
                states = torch.tensor(np.array(states), dtype=torch.float32)
                actions = torch.tensor(np.array(actions), dtype=torch.float32)
                
                # 使用PPO.update更新策略（异步执行，不阻塞主训练）
                # 注意：这里需要根据实际的PPO.update接口调整
                # 当前PPO.update期望Memory对象，但我们可以创建简化的Memory
                from .PPOwithValue import Memory
                memory = Memory(support_cross_iteration=False)
                # 填充memory（简化版本，实际需要完整的轨迹数据）
                # 这里只是示例，实际使用需要根据PPO.update的接口调整
                # ppo.update(memory, sample_count)
                
                # 如果PPO.update支持直接传入states和actions，可以这样调用：
                # ppo.update_direct(states, actions)
                
                # 暂时跳过更新，等待完整实现
                sample_count += 1
                
                # 定期更新权重（每N次更新后）
                if sample_count % 10 == 0:
                    # ----------- 打包权重 -----------
                    expert_sd = ppo.expert_policy.state_dict()
                    gpu_sd = ppo.gpu_policy.state_dict()
                    # 非阻塞方式放入队列（如果队列满则跳过）
                    try:
                        weight_q.put_nowait((expert_sd, gpu_sd))
                    except queue.Full:
                        # 队列满，跳过此次更新（下次再试）
                        pass
        except Exception as e:
            # 训练错误不应该影响主训练流程
            if sample_count % 100 == 0:  # 每100次错误才打印一次，避免日志过多
                print(f"[RL Finetune Worker] Warning: Training error (non-blocking): {e}")
            time.sleep(0.1)
            continue 