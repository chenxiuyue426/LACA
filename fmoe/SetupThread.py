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
    import sys
    print(f"[RL Worker] 进程启动 (PID={os.getpid()})", flush=True)
    sys.stdout.flush()
    try:
        # Allow overriding n_e from environment variable (must match --fmoe-num-experts)
        # This is the number of experts per GPU
        print(f"[RL Worker] 开始读取配置参数...", flush=True)
        n_e = int(os.environ.get('FMOE_RL_N_E', configs.n_e))
        # Get actual WORLD_SIZE from environment variable (set by torchrun)
        # This is the actual number of GPUs, not configs.n_g which may be hardcoded
        actual_world_size = int(os.environ.get('WORLD_SIZE', str(configs.n_g)))
        print(f"[RL Worker] 配置参数: n_e={n_e}, world_size={actual_world_size}", flush=True)
        # Initialize PPO with actual world_size and n_e to fix k parameter mismatch
        print(f"[RL Worker] 开始初始化PPO模型...", flush=True)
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
        print(f"[RL Worker] PPO模型初始化完成", flush=True)
    except Exception as e:
        print(f"[RL Worker] 严重错误: 初始化PPO失败: {e}", flush=True)
        traceback.print_exc()
        # 进程无法继续，退出
        import sys
        sys.exit(1)  # 明确退出，避免进程处于错误状态
    
    # Allow overriding ckpt_path from environment variable (for BERT training)
    # Priority: environment variable > configs.ckpt_path
    # 检查是否禁用checkpoint加载（从头开始训练）
    load_checkpoint = os.environ.get('FMOE_RL_LOAD_CHECKPOINT', '0')
    load_checkpoint = load_checkpoint in ('1', 'ON', 'on', 'True', 'true')
    
    if load_checkpoint:
        rl_ckpt_path = os.environ.get('FMOE_RL_CHECKPOINT_PATH', None)
        if rl_ckpt_path is None:
            rl_ckpt_path = configs.ckpt_path
        print(f"[RL Worker] checkpoint路径: {rl_ckpt_path}", flush=True)
        
        if rl_ckpt_path is not None and rl_ckpt_path.strip():
            # 尝试查找checkpoint文件（支持多种路径格式）
            expert_ckpt_path = os.path.join(rl_ckpt_path, "policy_expert.pth")
            gpu_ckpt_path = os.path.join(rl_ckpt_path, "policy_gpu.pth")
            print(f"[RL Worker] 检查checkpoint文件: expert={expert_ckpt_path}, gpu={gpu_ckpt_path}", flush=True)
            
            # 如果直接路径不存在，尝试查找子目录
            if not (os.path.exists(expert_ckpt_path) and os.path.exists(gpu_ckpt_path)):
                print(f"[RL Worker] 直接路径不存在，查找子目录...", flush=True)
                # 查找best_value*目录
                if os.path.isdir(rl_ckpt_path):
                    for subdir in os.listdir(rl_ckpt_path):
                        if subdir.startswith("best_value"):
                            alt_path = os.path.join(rl_ckpt_path, subdir)
                            alt_expert = os.path.join(alt_path, "policy_expert.pth")
                            alt_gpu = os.path.join(alt_path, "policy_gpu.pth")
                            if os.path.exists(alt_expert) and os.path.exists(alt_gpu):
                                expert_ckpt_path = alt_expert
                                gpu_ckpt_path = alt_gpu
                                rl_ckpt_path = alt_path
                                print(f"[RL Worker] 找到checkpoint子目录: {rl_ckpt_path}", flush=True)
                                break
            
            if os.path.exists(expert_ckpt_path) and os.path.exists(gpu_ckpt_path):
                try:
                    print(f"[RL Worker] 开始加载checkpoint文件...", flush=True)
                    expert_ckpt = torch.load(expert_ckpt_path, map_location='cpu')
                    print(f"[RL Worker] expert checkpoint加载完成", flush=True)
                    gpu_ckpt = torch.load(gpu_ckpt_path, map_location='cpu')
                    print(f"[RL Worker] gpu checkpoint加载完成", flush=True)
                    ppo.expert_policy.load_state_dict(expert_ckpt["model_state_dict"])
                    print(f"[RL Worker] expert policy state_dict加载完成", flush=True)
                    ppo.gpu_policy.load_state_dict(gpu_ckpt["model_state_dict"])
                    print(f"[RL Worker] gpu policy state_dict加载完成", flush=True)
                    ppo.old_expert_policy.load_state_dict(expert_ckpt["model_state_dict"])
                    ppo.old_gpu_policy.load_state_dict(gpu_ckpt["model_state_dict"])
                    print(f"[RL Worker] 已加载离线训练的RL模型: {rl_ckpt_path}", flush=True)
                except Exception as e:
                    print(f"[RL Worker] 警告: 加载checkpoint失败: {e}，将使用未训练的模型", flush=True)
                    traceback.print_exc()
            else:
                print(f"[RL Worker] 警告: RL checkpoint文件不存在 (expert={expert_ckpt_path}, gpu={gpu_ckpt_path})，将使用未训练的模型", flush=True)
        else:
            print(f"[RL Worker] 未设置checkpoint路径，将使用未训练的模型（从头开始）", flush=True)
    else:
        print(f"[RL Worker] 从头开始训练RL策略（不加载checkpoint）", flush=True)
    
    # Simulate_Env needs global expert count, not local
    # data passed to reset has shape (1, num_expert * world_size, world_size)
    # so n_e should be num_expert * world_size (global experts)
    print(f"[RL Worker] 初始化Simulate_Env...", flush=True)
    global_n_e = n_e * actual_world_size
    env = Simulate_Env(global_n_e, actual_world_size)
    print(f"[RL Worker] Simulate_Env初始化完成", flush=True)
    initial = False
    state = 0
    hidden_state = None
    device = torch.device("cpu")
    
    # 打印初始化完成信息
    print(f"[RL Worker] 初始化完成，准备接收请求 (n_e={n_e}, world_size={actual_world_size}, global_n_e={global_n_e})", flush=True)
    
    # Initialize expert_index and gpu_index for first call
    expert_index = None
    gpu_index = None
    
    # Get timeout from configs or use default
    if timeout is None:
        timeout = getattr(configs, 'rl_worker_timeout', 0.1)
    
    # Statistics for monitoring
    request_count = 0
    timeout_count = 0
    error_count = 0
    last_heartbeat_time = time.time()
    heartbeat_interval = 10.0  # 每10秒打印一次心跳，确认RL Worker正常运行
    
    while not done_event.is_set():
        # CRITICAL FIX: 添加心跳机制，确保RL Worker正常运行
        current_time = time.time()
        if current_time - last_heartbeat_time > heartbeat_interval:
            last_heartbeat_time = current_time
            # 每10秒打印一次心跳，确认RL Worker正常运行
            if request_count % 1000 == 0:  # 只在特定请求数时打印，避免日志过多
                print(f"[RL Worker] 心跳: PID={os.getpid()}, 已处理请求={request_count}, 队列等待次数={timeout_count}, 错误次数={error_count}", flush=True)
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
            # CRITICAL FIX: 根据官方文档，multiprocessing.Queue的qsize()在多进程环境下不可靠
            # 直接使用带超时的get()，避免依赖不准确的qsize()和get_nowait()
            # 使用1ms超时，既能及时获取请求，又能避免长时间阻塞
            try:
                state_np = to_rl_q.get(timeout=0.001)  # 1ms超时，平衡响应速度和可靠性
            except queue.Empty:
                # 队列为空，继续循环（正常情况）
                timeout_count += 1
                # CRITICAL FIX: 减少日志频率，避免日志过多
                # 每10000次空队列打印一次，但不使用qsize()（因为不可靠）
                if timeout_count % 10000 == 0:  # 每10000次空队列打印一次
                    # 不使用qsize()，因为它在多进程环境下不可靠
                    print(f"[RL Worker] 队列为空，继续等待 (timeout_count={timeout_count})...", flush=True)
                # CRITICAL FIX: 不sleep，让get(timeout=0.001)自己处理超时
                # 这样可以避免额外的延迟，提高响应速度
                continue
            except Exception as queue_e:
                # 队列操作异常（可能队列已损坏）
                error_count += 1
                if error_count % 100 == 0:
                    print(f"[RL Worker] 错误: 队列操作异常: {queue_e}", flush=True)
                    traceback.print_exc()
                time.sleep(0.001)
                continue
            
            # CRITICAL FIX: 添加请求处理超时检测，避免env.step或PPO推理阻塞
            # 先分配请求ID，确保每个请求都有唯一标识
            request_count += 1
            current_request_id = request_count
            request_start_time = time.time()
            max_request_time = 5.0  # 最大处理时间5秒，超时则跳过该请求
            
            # DEBUG: 添加日志确认收到请求
            if current_request_id % 100 == 0:  # 每100个请求打印一次，避免日志过多
                print(f"[RL Worker] 收到请求 #{current_request_id}，开始处理...", flush=True)
            
            try:
                # CRITICAL FIX: 处理新的请求格式，包含layer_id、iteration和current_placement
                # 支持旧格式（向后兼容）和新格式
                layer_id = -1
                iteration = 0
                current_placement = None
                
                # CRITICAL FIX: 添加队列状态诊断，确认收到请求
                qsize_at_receive = to_rl_q.qsize() if hasattr(to_rl_q, 'qsize') else 'N/A'
                queue_id_at_receive = id(to_rl_q)
                
                if isinstance(state_np, dict):
                    # 新格式：包含layer_id、iteration、current_placement和request_uid
                    routing_data = state_np.get('routing_data', None)
                    layer_id = state_np.get('layer_id', -1)
                    iteration = state_np.get('iteration', 0)
                    current_placement = state_np.get('current_placement', None)
                    # CRITICAL FIX: 在替换state_np之前提取request_uid，避免丢失
                    request_uid = state_np.get('request_uid', -1)
                    
                    if current_request_id % 100 == 0 or request_uid >= 1450:  # 每100个请求打印一次，或者request_uid>=1450时打印（用于诊断）
                        print(f"[RL Worker] 请求 #{current_request_id}: request_uid={request_uid}, layer_id={layer_id}, iteration={iteration}, has_placement={current_placement is not None}, queue_size={qsize_at_receive}, queue_id={queue_id_at_receive}", flush=True)
                    
                    # 使用routing_data作为state_np
                    if routing_data is not None:
                        state_np = routing_data
                    else:
                        # 如果没有routing_data，尝试使用整个dict（向后兼容）
                        state_np = state_np
                else:
                    # 旧格式：只有路由数据（向后兼容）
                    request_uid = -1
                    if current_request_id % 100 == 0:
                        print(f"[RL Worker] 请求 #{current_request_id}: 旧格式请求, queue_size={qsize_at_receive}, queue_id={queue_id_at_receive}", flush=True)
                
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
                
                # 检查超时
                if time.time() - request_start_time > max_request_time:
                    print(f"[RL Worker] 警告: 请求 #{current_request_id} 数据转换超时，跳过该请求", flush=True)
                    error_count += 1
                    continue
                
                # CRITICAL FIX: 根据算法思想，使用上一次迭代的放置方案作为初始状态
                # 期望流程：
                # 1. Layer i: 读取pi(t-1)（上一次迭代的放置方案）→ 做出调度策略pi(t) → 更新为pi(t)
                # 2. 如果提供了current_placement，使用它作为初始状态；否则使用env.reset或env.step
                env_start_time = time.time()
                try:
                    # CRITICAL FIX: 验证iteration和layer_id
                    if iteration < 0:
                        if current_request_id % 100 == 0:
                            print(f"[RL Worker] 警告: 请求 #{current_request_id} 的iteration={iteration} < 0，使用0", flush=True)
                        iteration = 0
                    
                    if layer_id < 0:
                        if current_request_id % 100 == 0:
                            print(f"[RL Worker] 警告: 请求 #{current_request_id} 的layer_id={layer_id} < 0，可能无法区分不同layer", flush=True)
                    
                    # 如果提供了current_placement（上一次迭代的放置方案），使用它初始化env
                    if current_placement is not None:
                        # 使用上一次迭代的放置方案初始化env
                        # current_placement shape: [world_size * num_expert, world_size]
                        if current_request_id % 100 == 0:
                            print(f"[RL Worker] 请求 #{current_request_id}: 使用上一次迭代的放置方案初始化env (layer_id={layer_id}, iteration={iteration})...", flush=True)
                        
                        # CRITICAL FIX: 将current_placement转换为env需要的格式
                        # env.history_expert_gpu shape: [batch_size, number_of_experts, number_of_gpus]
                        # 其中number_of_experts是全局expert数量（global_n_e = n_e * actual_world_size）
                        # current_placement shape: [world_size * num_expert, world_size] = [global_n_e, actual_world_size]
                        # 需要转换为: [batch_size, global_n_e, actual_world_size]
                        batch_size = 1
                        global_n_e = n_e * actual_world_size
                        
                        # 验证current_placement的shape
                        if current_placement.shape == (global_n_e, actual_world_size):
                            # 正确的格式，直接reshape
                            history_expert_gpu = current_placement.reshape(batch_size, global_n_e, actual_world_size)
                        elif len(current_placement.shape) == 2:
                            # 尝试reshape（如果shape不匹配，可能是转置或其他格式）
                            try:
                                # 尝试直接reshape
                                if current_placement.size == global_n_e * actual_world_size:
                                    history_expert_gpu = current_placement.reshape(batch_size, global_n_e, actual_world_size)
                                else:
                                    # shape不匹配，使用默认值并警告
                                    if current_request_id % 100 == 0:
                                        print(f"[RL Worker] 警告: current_placement shape不匹配! 期望({global_n_e}, {actual_world_size}), 实际{current_placement.shape}", flush=True)
                                    history_expert_gpu = np.zeros((batch_size, global_n_e, actual_world_size), dtype=int)
                            except Exception as reshape_e:
                                # reshape失败，使用默认值
                                if current_request_id % 100 == 0:
                                    print(f"[RL Worker] 警告: current_placement reshape失败: {reshape_e}, 使用默认值", flush=True)
                                history_expert_gpu = np.zeros((batch_size, global_n_e, actual_world_size), dtype=int)
                        else:
                            # 不支持的格式，使用默认值
                            if current_request_id % 100 == 0:
                                print(f"[RL Worker] 警告: current_placement格式不支持! shape={current_placement.shape}, 使用默认值", flush=True)
                            history_expert_gpu = np.zeros((batch_size, global_n_e, actual_world_size), dtype=int)
                        
                        # CRITICAL FIX: 使用reset初始化env，然后设置history_expert_gpu
                        # 注意：即使提供了current_placement，也需要先reset env以确保状态一致
                        if initial == False:
                            expert_nodes, gpu_links, gpu_nodes, replica_map = env.reset(state_np, configs.simu_tokens, configs.expert_size
                                                                                                 ,configs.token_size,configs.rnn_hidden_dim)
                            initial = True
                        
                        # 设置上一次迭代的放置方案
                        # CRITICAL: 确保history_expert_gpu的shape与env的shape一致
                        if history_expert_gpu.shape != env.history_expert_gpu.shape:
                            if current_request_id % 100 == 0:
                                print(f"[RL Worker] 警告: history_expert_gpu shape不匹配! 期望{env.history_expert_gpu.shape}, 实际{history_expert_gpu.shape}，尝试调整", flush=True)
                            # 尝试调整shape
                            try:
                                # 如果batch_size或维度不匹配，尝试reshape或slice
                                if history_expert_gpu.size == env.history_expert_gpu.size:
                                    history_expert_gpu = history_expert_gpu.reshape(env.history_expert_gpu.shape)
                                else:
                                    # 如果size不匹配，使用默认值
                                    if current_request_id % 100 == 0:
                                        print(f"[RL Worker] 警告: history_expert_gpu size不匹配! 期望{env.history_expert_gpu.size}, 实际{history_expert_gpu.size}，使用默认值", flush=True)
                                    history_expert_gpu = np.zeros_like(env.history_expert_gpu, dtype=int)
                            except Exception as reshape_e:
                                if current_request_id % 100 == 0:
                                    print(f"[RL Worker] 警告: history_expert_gpu reshape失败: {reshape_e}，使用默认值", flush=True)
                                history_expert_gpu = np.zeros_like(env.history_expert_gpu, dtype=int)
                        
                        env.history_expert_gpu = history_expert_gpu.astype(int)
                        
                        # 确保expert_index和gpu_index已初始化
                        if expert_index is None or gpu_index is None:
                            expert_index = torch.tensor([0], dtype=torch.long)
                            gpu_index = torch.tensor([0], dtype=torch.long)
                        
                        # 使用step进行决策（基于上一次迭代的放置方案）
                        expert_nodes, gpu_nodes, gpu_links, replica_map = env.step(expert_index.cpu().numpy(),gpu_index.cpu().numpy(),np.array(state_np),state, faster=True)
                        
                        if current_request_id % 100 == 0:
                            print(f"[RL Worker] 请求 #{current_request_id}: 基于上一次迭代的放置方案完成决策", flush=True)
                    else:
                        # 没有提供current_placement，使用原来的逻辑（向后兼容）
                        if initial == False:
                            if current_request_id % 100 == 0:
                                print(f"[RL Worker] 请求 #{current_request_id}: 调用env.reset...", flush=True)
                            expert_nodes, gpu_links, gpu_nodes, replica_map = env.reset(state_np, configs.simu_tokens, configs.expert_size
                                                                                                 ,configs.token_size,configs.rnn_hidden_dim)
                            initial = True
                            if current_request_id % 100 == 0:
                                print(f"[RL Worker] 请求 #{current_request_id}: env.reset完成", flush=True)
                        else:
                            # 确保expert_index和gpu_index已初始化
                            if expert_index is None or gpu_index is None:
                                # 如果未初始化，使用默认值（no-op）
                                expert_index = torch.tensor([0], dtype=torch.long)
                                gpu_index = torch.tensor([0], dtype=torch.long)
                            if current_request_id % 100 == 0:
                                print(f"[RL Worker] 请求 #{current_request_id}: 调用env.step...", flush=True)
                            expert_nodes, gpu_nodes, gpu_links, replica_map = env.step(expert_index.cpu().numpy(),gpu_index.cpu().numpy(),np.array(state_np),state, faster=True)
                            if current_request_id % 100 == 0:
                                print(f"[RL Worker] 请求 #{current_request_id}: env.step完成", flush=True)
                except Exception as env_e:
                    print(f"[RL Worker] 错误: 请求 #{current_request_id} env操作失败: {env_e}", flush=True)
                    traceback.print_exc()
                    error_count += 1
                    # 跳过该请求，继续处理下一个
                    continue
                
                # 检查超时
                env_time = time.time() - env_start_time
                if env_time > 1.0:  # env操作超过1秒就警告
                    print(f"[RL Worker] 警告: 请求 #{current_request_id} env操作耗时 {env_time:.3f}秒", flush=True)
                if time.time() - request_start_time > max_request_time:
                    print(f"[RL Worker] 警告: 请求 #{current_request_id} env操作超时，跳过该请求", flush=True)
                    error_count += 1
                    continue
                
                # PPO推理
                ppo_start_time = time.time()
                try:
                    with torch.no_grad():
                        env_expert_nodes = torch.Tensor(expert_nodes).detach().clone().to(device).requires_grad_(False)
                        if current_request_id % 100 == 0:
                            print(f"[RL Worker] 请求 #{current_request_id}: 调用expert_policy...", flush=True)
                        expert_prob, expert_index , ep_prob , hidden_state,rnn_output = ppo.old_expert_policy(ep_nodes = env_expert_nodes,
                                                                            hidden_state = hidden_state,
                                                                         old_policy = True)
                        if current_request_id % 100 == 0:
                            print(f"[RL Worker] 请求 #{current_request_id}: expert_policy完成", flush=True)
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
                        
                        if current_request_id % 100 == 0:
                            print(f"[RL Worker] 请求 #{current_request_id}: 调用gpu_policy...", flush=True)
                        # CRITICAL FIX: 支持多GPU选择模式（返回4个值）或单GPU模式（返回3个值）
                        gpu_result = ppo.old_gpu_policy(gp_nodes = gpu_update_nodes, 
                                                        gp_links = gpu_update_links,
                                                        old_policy = True)
                        if current_request_id % 100 == 0:
                            print(f"[RL Worker] 请求 #{current_request_id}: gpu_policy完成", flush=True)
                        # 检查返回值数量，兼容新旧版本
                        if len(gpu_result) == 4:
                            gpu_prob, gpu_index, gp_prob, gpu_mask = gpu_result
                        else:
                            gpu_prob, gpu_index, gp_prob = gpu_result
                            gpu_mask = None
                        
                        del env_expert_nodes
                        del gpu_update_links
                        del gpu_update_nodes
                        state += 1
                except Exception as ppo_e:
                    print(f"[RL Worker] 错误: 请求 #{current_request_id} PPO推理失败: {ppo_e}", flush=True)
                    traceback.print_exc()
                    error_count += 1
                    # 跳过该请求，继续处理下一个
                    continue
                
                # 检查超时
                ppo_time = time.time() - ppo_start_time
                if ppo_time > 1.0:  # PPO推理超过1秒就警告
                    print(f"[RL Worker] 警告: 请求 #{current_request_id} PPO推理耗时 {ppo_time:.3f}秒", flush=True)
                if time.time() - request_start_time > max_request_time:
                    print(f"[RL Worker] 警告: 请求 #{current_request_id} PPO推理超时，跳过该请求", flush=True)
                    error_count += 1
                    continue
                
                # CRITICAL FIX: 使用非阻塞put，避免队列满时阻塞RL worker
                # 如果队列满，跳过此次响应（主进程会使用fallback值），避免死锁
                # CRITICAL FIX: 响应格式改为包含layer_id，实现请求-响应匹配
                try:
                    expert_idx = int(expert_index[0].cpu().item())
                    gpu_idx = int(gpu_index[0].cpu())
                    # CRITICAL FIX: 响应格式改为包含request_uid，实现严格的请求-响应匹配
                    # 新响应格式: (request_uid, layer_id, expert_index, gpu_index)
                    # 这样可以彻底避免FIFO队列导致的响应错配（包括同layer并发）
                    # request_uid已在请求解析时提取并保存（第262行或第275行），这里直接使用
                    # 如果request_uid未定义（理论上不应该发生），则使用-1作为fallback
                    if 'request_uid' not in locals() or request_uid is None:
                        request_uid = -1
                    response = (request_uid, layer_id, expert_idx, gpu_idx)
                    # CRITICAL FIX: 不使用qsize()，因为它在多进程环境下不可靠
                    # 直接使用put_nowait()，如果队列满会抛出queue.Full异常
                    from_rl_q.put_nowait(response)
                    total_time = time.time() - request_start_time
                    # DEBUG: 添加日志确认发送响应（不依赖qsize()）
                    if current_request_id % 100 == 0:  # 每100个请求打印一次
                        print(f"[RL Worker] 请求 #{current_request_id} (request_uid={request_uid}, layer_id={layer_id}) 处理完成，已发送响应: {response} (总耗时: {total_time:.3f}秒)", flush=True)
                except queue.Full:
                    # 队列满，跳过此次响应（主进程会使用fallback值）
                    # 这避免了RL worker阻塞，防止分布式训练死锁
                    if error_count % 100 == 0:
                        print(f"[RL Worker] Warning: Response queue is full, dropping response (主进程将使用fallback值)", flush=True)
                    error_count += 1
                    # 继续循环，不阻塞
                    
            except Exception as inner_e:
                # 捕获请求处理过程中的任何异常
                print(f"[RL Worker] 错误: 请求 #{current_request_id} 处理过程中发生异常: {inner_e}", flush=True)
                traceback.print_exc()
                error_count += 1
                # 继续处理下一个请求，不阻塞
                continue
                
        except queue.Empty:
            # Queue is empty, continue loop (normal when no requests pending)
            timeout_count += 1
            # CRITICAL FIX: 添加诊断日志，确认队列状态
            # 每10000次超时打印一次，避免日志过多
            if timeout_count % 10000 == 0:
                queue_size = to_rl_q.qsize() if hasattr(to_rl_q, 'qsize') else 'N/A'
                queue_id = id(to_rl_q)
                print(f"[RL Worker] 队列为空，继续等待 (timeout_count={timeout_count}, queue_size={queue_size}, queue_id={queue_id})...", flush=True)
            # Sleep briefly to avoid busy-waiting
            time.sleep(0.001)
            continue
        except Exception as e:
            # Handle other exceptions gracefully
            error_count += 1
            if error_count % 10 == 0:  # Log every 10th error to avoid spam
                print(f"[RL Worker] Error processing request: {e}", flush=True)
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