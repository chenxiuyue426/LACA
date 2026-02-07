import os
import torch
import torch.distributed as dist
from pathlib import Path
import json
import hashlib
import time
import queue
import threading

import numpy as np
from .config import float_from_env, switch_from_env
from fmoe.functions import get_moe_group

batch = 0
all_gates = np.array([])
moe_layer = 0

# ===== 路由数据收集相关全局变量 =====
_routing_data_buffer = []  # 临时缓冲区，存储当前轨迹的数据
_routing_data_trajectory_ids = []  # 已完成的轨迹ID列表（流式保存后只保存ID）
_routing_data_step_count = 0  # 当前轨迹的步数计数
_routing_data_trajectory_id_counter = 0  # 轨迹ID计数器
_routing_data_save_interval = 100  # 每100个轨迹合并保存一次元数据
_routing_data_trajectory_length = 700  # 每个轨迹的长度（与RL框架的train_step一致）
_routing_data_max_trajectories = 3000  # 最大收集轨迹数（满足推荐数据量）
_routing_data_collection_enabled = False  # 是否启用数据收集（通过环境变量控制）
_routing_data_save_path = None  # 保存路径
_routing_data_metadata_path = None  # 元数据路径
_routing_data_num_experts = None  # Expert数量（用于验证）
_routing_data_world_size = None  # GPU数量（用于验证）
_routing_data_last_checkpoint_time = None  # 上次检查点时间
_routing_data_system_state_buffer = []  # 系统状态缓冲区（与路由数据对应）
# ===== 路由数据收集相关全局变量结束 =====

def _validate_routing_data(data, num_expert, world_size):
    """
    验证路由数据的有效性
    
    Args:
        data: 路由数据，shape应为 [num_experts, num_gpus]
        num_expert: Expert数量
        world_size: GPU数量
    
    Returns:
        bool: 验证是否通过
    """
    try:
        # 检查形状
        if data.shape != (num_expert, world_size):
            return False, f"数据形状错误: 期望 ({num_expert}, {world_size}), 实际 {data.shape}"
        
        # 检查数据类型
        if data.dtype != np.int32:
            return False, f"数据类型错误: 期望 int32, 实际 {data.dtype}"
        
        # 检查数值范围（不允许负值）
        if np.any(data < 0):
            return False, f"数据包含负值: min={data.min()}"
        
        # 检查无效值
        if not np.all(np.isfinite(data)):
            return False, "数据包含无效值 (inf 或 nan)"
        
        # 检查异常大的值（可能的溢出或错误）
        max_reasonable_value = 1e8  # 合理的最大值（可根据实际情况调整）
        if np.any(data > max_reasonable_value):
            return False, f"数据包含异常大的值: max={data.max()}"
        
        return True, "验证通过"
    except Exception as e:
        return False, f"验证过程出错: {e}"


def _compute_data_checksum(data):
    """计算数据的校验和，用于检测数据损坏"""
    data_bytes = data.tobytes()
    checksum = hashlib.md5(data_bytes).hexdigest()
    return checksum


def _collect_system_state(device, num_gpus):
    """
    收集系统运行状态信息
    
    Args:
        device: torch设备
        num_gpus: GPU数量
    
    Returns:
        dict: 系统状态字典
    """
    system_state = {
        'timestamp': time.time(),
        'gpu_states': []
    }
    
    try:
        if torch.cuda.is_available():
            # 收集所有GPU的状态（分布式训练中每个rank可能看到不同的GPU）
            current_device_idx = device.index if hasattr(device, 'index') else 0
            
            # 如果使用分布式，需要收集所有rank的GPU状态
            # 这里先收集当前设备的GPU状态
            try:
                gpu_state = {
                    'device_index': current_device_idx,
                    'memory_allocated': torch.cuda.memory_allocated(current_device_idx) / 1024**3,  # GB
                    'memory_reserved': torch.cuda.memory_reserved(current_device_idx) / 1024**3,  # GB
                }
                
                # 尝试获取GPU属性
                try:
                    props = torch.cuda.get_device_properties(current_device_idx)
                    gpu_state['memory_total'] = props.total_memory / 1024**3  # GB
                except:
                    gpu_state['memory_total'] = None
                
                system_state['gpu_states'].append(gpu_state)
            except Exception as e:
                # GPU状态收集失败，记录但不中断
                pass
        
        # 收集通信统计（如果有）
        try:
            import torch.distributed as dist
            if dist.is_initialized():
                system_state['distributed'] = {
                    'world_size': dist.get_world_size(),
                    'rank': dist.get_rank(),
                    'backend': dist.get_backend()
                }
        except:
            pass
            
    except Exception as e:
        # 系统状态收集失败不应影响训练
        pass
    
    return system_state


def _save_trajectory_streaming(trajectory, trajectory_id, num_experts, num_gpus, system_states=None):
    """
    流式保存单个轨迹到文件（立即释放内存）
    
    Args:
        trajectory: 轨迹数据，shape [train_step, n_e, n_g]
        trajectory_id: 轨迹ID
        num_experts: Expert数量
        num_gpus: GPU数量
        system_states: 系统状态列表（可选）
    
    Returns:
        bool: 保存是否成功
    """
    global _routing_data_save_path
    
    try:
        # 构建保存路径：routing_data.traj_{id:06d}.npz
        base_path = _routing_data_save_path.rsplit('.', 1)[0] if '.' in os.path.basename(_routing_data_save_path) else _routing_data_save_path
        traj_path = f"{base_path}.traj_{trajectory_id:06d}.npz"
        
        # 计算校验和
        checksum = _compute_data_checksum(trajectory)
        
        # 准备保存数据
        save_dict = {
            'trajectory': trajectory,
            'num_experts': num_experts,
            'num_gpus': num_gpus,
            'trajectory_id': trajectory_id,
            'checksum': checksum,
            'timestamp': time.time()
        }
        
        # 如果有系统状态，添加进去（转换为numpy兼容格式）
        if system_states is not None and len(system_states) > 0:
            # 提取关键指标为数组格式以便保存
            gpu_memory_allocated = []
            gpu_memory_reserved = []
            timestamps = []
            
            for state in system_states:
                timestamps.append(state.get('timestamp', 0))
                if 'gpu_states' in state and len(state['gpu_states']) > 0:
                    gpu_state = state['gpu_states'][0]
                    gpu_memory_allocated.append(gpu_state.get('memory_allocated', 0))
                    gpu_memory_reserved.append(gpu_state.get('memory_reserved', 0))
                else:
                    gpu_memory_allocated.append(0)
                    gpu_memory_reserved.append(0)
            
            save_dict['system_timestamps'] = np.array(timestamps, dtype=np.float64)
            save_dict['system_gpu_memory_allocated'] = np.array(gpu_memory_allocated, dtype=np.float32)
            save_dict['system_gpu_memory_reserved'] = np.array(gpu_memory_reserved, dtype=np.float32)
            # 完整的系统状态保存为pickle格式（可选，如果文件太大可以去掉）
            try:
                import pickle
                save_dict['system_states_full'] = pickle.dumps(system_states)
            except:
                pass
        
        # 使用压缩格式保存
        np.savez_compressed(traj_path, **save_dict)
        
        return True, traj_path
    except Exception as e:
        return False, str(e)


def _load_checkpoint_metadata():
    """从元数据文件恢复收集状态"""
    global _routing_data_metadata_path, _routing_data_trajectory_id_counter, _routing_data_trajectory_ids
    
    if _routing_data_metadata_path is None or not os.path.exists(_routing_data_metadata_path):
        return False
    
    try:
        with open(_routing_data_metadata_path, 'r') as f:
            metadata = json.load(f)
        
        _routing_data_trajectory_id_counter = metadata.get('next_trajectory_id', 0)
        _routing_data_trajectory_ids = metadata.get('trajectory_ids', [])
        
        return True
    except Exception as e:
        print(f"[路由数据收集] 警告: 加载检查点失败: {e}")
        return False


def _save_checkpoint_metadata():
    """保存收集状态到元数据文件（用于错误恢复）"""
    global _routing_data_metadata_path, _routing_data_trajectory_id_counter, _routing_data_trajectory_ids
    
    if _routing_data_metadata_path is None:
        return
    
    try:
        metadata = {
            'next_trajectory_id': _routing_data_trajectory_id_counter,
            'trajectory_ids': _routing_data_trajectory_ids,
            'last_update_time': time.time(),
            'num_trajectories': len(_routing_data_trajectory_ids)
        }
        
        # 原子写入：先写入临时文件，再重命名
        temp_path = _routing_data_metadata_path + '.tmp'
        with open(temp_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        os.rename(temp_path, _routing_data_metadata_path)
    except Exception as e:
        print(f"[路由数据收集] 警告: 保存检查点失败: {e}")


# CRITICAL FIX: 添加全局iteration计数器，跟踪训练iteration
# 每次所有layer完成forward后，iteration会递增
_global_iteration_counter = 0
_global_iteration_lock = None
_global_iteration_warning_printed = False
# CRITICAL FIX: 添加RL队列锁，确保同一时间只有一个layer在等待RL响应
# 这样可以避免多个layer并发请求导致死锁
_global_rl_queue_lock = None
_global_rl_request_uid = 0
_global_layer_forward_count = {}  # 跟踪每个layer的forward调用次数
_global_layer_forward_lock = None

# CRITICAL REFACTOR: 使用线程安全的响应缓存字典，彻底解决FIFO队列导致的响应错配和死锁
# 格式: {request_uid: (expert_index, gpu_index, timestamp)}
_global_rl_response_cache = {}
_global_rl_response_cache_lock = None
_global_rl_response_dispatcher_thread = None
_global_rl_response_cache_cleanup_interval = 60.0  # 清理超过60秒的过期响应

def set_iteration(iteration):
    """
    设置当前训练iteration（供Megatron训练循环调用）
    
    用法：
        from fmoe.fastermoe.shadow_policy import set_iteration
        set_iteration(iteration)
    """
    global _global_iteration_counter, _global_iteration_lock
    if _global_iteration_lock is None:
        _global_iteration_lock = threading.Lock()
    
    with _global_iteration_lock:
        if iteration > _global_iteration_counter:
            _global_iteration_counter = iteration
            # 同时设置环境变量（用于其他进程）
            import os
            os.environ['MEGATRON_CURR_ITERATION'] = str(iteration)

def _get_iteration():
    """获取当前训练iteration"""
    global _global_iteration_counter, _global_iteration_lock, _global_iteration_warning_printed
    if _global_iteration_lock is None:
        _global_iteration_lock = threading.Lock()
    
    # CRITICAL FIX: 优先从Megatron的args.curr_iteration获取（最准确）
    # 这样可以避免环境变量未设置的问题
    try:
        from megatron import get_args
        args = get_args()
        if hasattr(args, 'curr_iteration') and args.curr_iteration is not None:
            iteration = int(args.curr_iteration)
            # 同步更新全局计数器和环境变量（用于跨进程通信）
            with _global_iteration_lock:
                if iteration > _global_iteration_counter:
                    _global_iteration_counter = iteration
                    import os
                    os.environ['MEGATRON_CURR_ITERATION'] = str(iteration)
            return iteration
        elif hasattr(args, 'iteration') and args.iteration is not None:
            iteration = int(args.iteration)
            # 同步更新全局计数器和环境变量
            with _global_iteration_lock:
                if iteration > _global_iteration_counter:
                    _global_iteration_counter = iteration
                    import os
                    os.environ['MEGATRON_CURR_ITERATION'] = str(iteration)
            return iteration
    except (ImportError, AttributeError, ValueError, TypeError):
        # Megatron未导入或args不存在，继续使用环境变量或全局计数器
        pass
    
    # CRITICAL: 其次从环境变量获取iteration（用于跨进程通信）
    # 这是最准确的方法，因为iteration是在训练循环层面控制的
    try:
        import os
        megatron_iteration = os.environ.get('MEGATRON_CURR_ITERATION', None)
        if megatron_iteration is not None:
            iteration = int(megatron_iteration)
            # 同步更新全局计数器（用于fallback）
            with _global_iteration_lock:
                if iteration > _global_iteration_counter:
                    _global_iteration_counter = iteration
            return iteration
    except Exception as e:
        # 如果环境变量解析失败，继续使用全局计数器
        pass
    
    # CRITICAL FIX: 确保总是返回一个int值，避免返回None导致比较错误
    with _global_iteration_lock:
        # 如果全局计数器为0且从未设置过环境变量，打印警告（只打印一次）
        if _global_iteration_counter == 0 and not _global_iteration_warning_printed:
            import warnings
            warnings.warn(
                "[Shadow Policy] iteration计数器为0，建议在Megatron训练循环中设置环境变量MEGATRON_CURR_ITERATION，"
                "或调用fmoe.fastermoe.shadow_policy.set_iteration(iteration)。"
                "当前使用全局计数器（可能不准确）。",
                UserWarning
            )
            _global_iteration_warning_printed = True
        return _global_iteration_counter


def _get_rl_interval():
    """
    获取 RL 决策的 iteration 间隔 K。
    优先从 Megatron 的 args 中读取（例如 args.rl_interval），否则回退到环境变量 FMOE_RL_INTERVAL，
    最后使用一个经验默认值。
    """
    # 1) 优先从 Megatron args 读取（如果用户在配置/命令行中显式设置）
    try:
        from megatron import get_args
        args = get_args()
        if hasattr(args, "rl_interval") and args.rl_interval is not None:
            k = int(args.rl_interval)
            if k >= 1:
                return k
    except Exception:
        # get_args 不存在或属性缺失时，退回其他路径
        pass

    # 2) 其次从环境变量读取，便于不改 Megatron 配置时快速调参
    try:
        env_val = os.environ.get("FMOE_RL_INTERVAL", None)
        if env_val is not None:
            k = int(env_val)
            if k >= 1:
                return k
    except Exception:
        pass

    # 3) 经验默认值：每 4 个 iteration 做一次 RL 决策
    return 4

def _rl_response_dispatcher(from_rl_q):
    """
    CRITICAL REFACTOR: 响应分发线程
    从from_rl_q读取响应，根据request_uid放入缓存字典
    这样可以彻底解决FIFO队列导致的响应错配问题
    """
    global _global_rl_response_cache, _global_rl_response_cache_lock
    import queue
    import time
    
    if _global_rl_response_cache_lock is None:
        _global_rl_response_cache_lock = threading.Lock()
    
    if from_rl_q is None:
        return
    
    while True:
        try:
            # 使用短超时，避免阻塞
            response = from_rl_q.get(timeout=0.1)
            
            # 解析响应格式
            # 新格式: (request_uid, layer_id, expert_index, gpu_index)
            # 旧格式: (expert_index, gpu_index) - 向后兼容
            if isinstance(response, tuple):
                if len(response) == 4:
                    # 新格式
                    request_uid, layer_id, expert_idx, gpu_idx = response
                    result = (expert_idx, gpu_idx, time.time())
                    
                    # 放入缓存字典
                    with _global_rl_response_cache_lock:
                        _global_rl_response_cache[request_uid] = result
                elif len(response) == 2:
                    # 旧格式：无法匹配request_uid，丢弃（或使用特殊处理）
                    # 为了向后兼容，可以尝试使用最近的request_uid
                    # 但为了安全，这里直接丢弃旧格式响应
                    pass
        except queue.Empty:
            # 队列为空，继续循环
            continue
        except Exception:
            # 异常时短暂休眠，避免忙等待
            import time
            time.sleep(0.01)
            continue

def _start_rl_response_dispatcher(from_rl_q):
    """
    启动响应分发线程（如果尚未启动）
    """
    global _global_rl_response_dispatcher_thread
    
    if _global_rl_response_dispatcher_thread is None or not _global_rl_response_dispatcher_thread.is_alive():
        _global_rl_response_dispatcher_thread = threading.Thread(
            target=_rl_response_dispatcher,
            args=(from_rl_q,),
            daemon=True,
            name="RLResponseDispatcher"
        )
        _global_rl_response_dispatcher_thread.start()
    else:
        # 线程已存在且存活，保持静默
        pass

def _cleanup_expired_responses():
    """
    清理过期的响应缓存（超过cleanup_interval秒的响应）
    """
    global _global_rl_response_cache, _global_rl_response_cache_lock, _global_rl_response_cache_cleanup_interval
    import time
    
    if _global_rl_response_cache_lock is None:
        return
    
    current_time = time.time()
    expired_uids = []
    
    with _global_rl_response_cache_lock:
        for request_uid, (expert_idx, gpu_idx, timestamp) in _global_rl_response_cache.items():
            if current_time - timestamp > _global_rl_response_cache_cleanup_interval:
                expired_uids.append(request_uid)
        
        for uid in expired_uids:
            del _global_rl_response_cache[uid]
    
    if expired_uids:
        try:
            import torch.distributed as dist
            if dist.is_initialized() and dist.get_rank() == 0:
                import random
                if random.random() < 0.1:  # 10%概率打印
                    print(f"[RL Response Cache] 清理了 {len(expired_uids)} 个过期响应", flush=True)
        except:
            pass

def _increment_iteration():
    """递增训练iteration（在所有layer完成forward后调用）"""
    global _global_iteration_counter, _global_iteration_lock
    if _global_iteration_lock is None:
        _global_iteration_lock = threading.Lock()
    with _global_iteration_lock:
        _global_iteration_counter += 1

def global_policy(local_expert_count, global_expert_count, num_expert, world_size, device, to_rl_q=None, from_rl_q=None, all_gather_data=None, replica_map=None, layer_id=None):
    r"""
    This is the policy for two-layer MLPs, using the formula in the PPoPP paper.
    A few parameters are used in this policy.
    * `d_model`: feature length of the MLP input and output.
    * `alpha`: the ratio of the MLP's hidden size to `d_model`.
    * `bw_net`: bandwidth of the network (GBps)
    * `bw_mm`: computation throughput of performing GeMM (FLOPs)
    """
    global _routing_data_buffer, _routing_data_trajectory_ids, _routing_data_step_count
    global _routing_data_collection_enabled, _routing_data_save_path, _routing_data_max_trajectories
    global _routing_data_trajectory_id_counter, _routing_data_metadata_path
    global _routing_data_num_experts, _routing_data_world_size, _routing_data_last_checkpoint_time
    global _routing_data_system_state_buffer
    global _global_rl_response_cache, _global_rl_response_cache_lock, _global_rl_response_dispatcher_thread
    
    bw_net = float_from_env('FMOE_FASTER_GLBPLC_NETBW', 10.3769e9  / 4)
    bw_mm = float_from_env('FMOE_FASTER_GLBPLC_GPUTP', 46.98e12)
    alpha = float_from_env('FMOE_FASTER_GLBPLC_ALPHA', 2)
    d_model = float_from_env('FMOE_FASTER_GLBPLC_DMODEL', 1024)
    # moe_group不再需要，all_gather已在schedule.py中执行
    local_expert_count = local_expert_count.to(device)
    global_expert_count = global_expert_count.to(device)
    
    # CRITICAL FIX: all_gather已在schedule.py中由所有rank统一执行
    # 这里直接使用传入的all_gather_data，避免重复执行all_gather
    # 这样可以确保即使policy_fn内部出现异常，all_gather也已经完成
    if all_gather_data is not None:
        data = all_gather_data
    else:
        # 如果all_gather_data未提供（向后兼容），使用本地数据
        local_data = local_expert_count.cpu().numpy()
        data = np.zeros((local_expert_count.shape[0], world_size), dtype=local_data.dtype)
        if dist.is_initialized():
            my_rank = dist.get_rank()
            data[:, my_rank] = local_data
        else:
            data[:, 0] = local_data
    
    # ===== 路由数据收集逻辑 =====
    # 【已禁用】路由数据保存功能已暂时注释，需要时再开启
    # 注意：下面的注释只影响路由数据的文件保存，不影响RL决策过程
    # RL决策仍然会正常收到路由数据（通过第430行的 to_rl_q.put_nowait(data)）
    # 检查是否启用数据收集（通过环境变量 FMOE_COLLECT_ROUTING_DATA 控制）
    # if not _routing_data_collection_enabled:
    #     # 只在第一次调用时初始化
    #     _routing_data_collection_enabled = switch_from_env('FMOE_COLLECT_ROUTING_DATA', default=False)
    #     if _routing_data_collection_enabled:
    #         # 初始化保存路径
    #         # 默认路径：fastmoe/gates_data/{model_name}/routing_data.npy
    #         # 可以通过环境变量 FMOE_ROUTING_DATA_PATH 自定义
    #         default_path = os.path.join(
    #             os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    #             "gates_data", "bert_fastmoe_rlopt", "routing_data.npy"
    #         )
    #         _routing_data_save_path = os.environ.get('FMOE_ROUTING_DATA_PATH', default_path)
    #         _routing_data_metadata_path = _routing_data_save_path.rsplit('.', 1)[0] + '.metadata.json'
    #         if '.' not in os.path.basename(_routing_data_save_path):
    #             _routing_data_metadata_path = _routing_data_save_path + '.metadata.json'
    #         
    #         # 确保目录存在
    #         os.makedirs(os.path.dirname(_routing_data_save_path), exist_ok=True)
    #         
    #         # 保存配置参数用于验证
    #         # 注意：data的形状是 [num_expert * world_size, world_size]
    #         # 因为 local_expert_count 的形状是 [num_expert * world_size]（全局expert数量）
    #         # 所以这里应该使用全局expert数量，而不是每个GPU的expert数量
    #         _routing_data_num_experts = num_expert * world_size
    #         _routing_data_world_size = world_size
    #         
    #         # 尝试从检查点恢复
    #         try:
    #             if dist.get_rank() == 0:
    #                 if _load_checkpoint_metadata():
    #                     print(f"[路由数据收集] 从检查点恢复: 已有 {len(_routing_data_trajectory_ids)} 个轨迹")
    #                 else:
    #                     print(f"[路由数据收集] 开始新的数据收集会话")
    #         except:
    #             pass
    
    # 【已禁用】如果启用了数据收集，且未达到最大轨迹数，则收集数据
    # if _routing_data_collection_enabled and len(_routing_data_trajectory_ids) < _routing_data_max_trajectories:
    #     try:
    #         # 只在rank 0收集数据（避免重复）
    #         if dist.get_rank() == 0:
    #             # 验证数据有效性
    #             routing_step = data.astype(np.int32).copy()
    #             is_valid, msg = _validate_routing_data(routing_step, _routing_data_num_experts, _routing_data_world_size)
    #             
    #             if not is_valid:
    #                 print(f"[路由数据收集] 警告: 数据验证失败: {msg}，跳过此步")
    #             else:
    #                 # 数据验证通过，添加到缓冲区
    #                 _routing_data_buffer.append(routing_step)
    #                 
    #                 # 收集系统状态信息
    #                 system_state = _collect_system_state(device, _routing_data_world_size)
    #                 _routing_data_system_state_buffer.append(system_state)
    #                 
    #                 _routing_data_step_count += 1
    #                 
    #                 # 检查是否完成一个轨迹
    #                 if _routing_data_step_count >= _routing_data_trajectory_length:
    #                     try:
    #                         # 将缓冲区转换为轨迹数组: [train_step, n_e, n_g]
    #                         trajectory = np.stack(_routing_data_buffer, axis=0)  # Shape: [train_step, n_e, n_g]
    #                         
    #                         # 流式保存：立即保存到文件，释放内存（包含系统状态）
    #                         trajectory_id = _routing_data_trajectory_id_counter
    #                         success, result = _save_trajectory_streaming(
    #                             trajectory, trajectory_id, _routing_data_num_experts, _routing_data_world_size,
    #                             system_states=_routing_data_system_state_buffer
    #                         )
    #                         
    #                         if success:
    #                             _routing_data_trajectory_ids.append(trajectory_id)
    #                             _routing_data_trajectory_id_counter += 1
    #                             
    #                             # 清空缓冲区（释放内存）
    #                             _routing_data_buffer = []
    #                             _routing_data_system_state_buffer = []
    #                             _routing_data_step_count = 0
    #                             
    #                             # 定期保存元数据（用于错误恢复）
    #                             current_time = time.time()
    #                             if (_routing_data_last_checkpoint_time is None or 
    #                                 current_time - _routing_data_last_checkpoint_time > 60):  # 每60秒保存一次检查点
    #                                 _save_checkpoint_metadata()
    #                                 _routing_data_last_checkpoint_time = current_time
    #                             
    #                             # 批量更新元数据（每100个轨迹）
    #                             if len(_routing_data_trajectory_ids) % _routing_data_save_interval == 0:
    #                                 _save_checkpoint_metadata()
    #                                 print(f"[路由数据收集] 已保存 {len(_routing_data_trajectory_ids)} 个轨迹")
    #                             
    #                             # 如果达到最大轨迹数，停止收集
    #                             if len(_routing_data_trajectory_ids) >= _routing_data_max_trajectories:
    #                                 _save_checkpoint_metadata()
    #                                 print(f"[路由数据收集] 已完成 {len(_routing_data_trajectory_ids)} 个轨迹的收集，停止收集")
    #                         else:
    #                             print(f"[路由数据收集] 错误: 保存轨迹失败: {result}")
    #                             # 保存失败时不增加计数器，保留缓冲区以便重试
    #                     except Exception as e:
    #                         print(f"[路由数据收集] 错误: 处理轨迹时出错: {e}")
    #                         import traceback
    #                         traceback.print_exc()
    #                         # 清空缓冲区，避免损坏的数据累积
    #                         _routing_data_buffer = []
    #                         _routing_data_system_state_buffer = []
    #                         _routing_data_step_count = 0
    #     except Exception as e:
    #         # 数据收集失败不应影响训练，只打印警告
    #         try:
    #             if dist.get_rank() == 0:
    #                 print(f"[路由数据收集] 警告: 数据收集失败: {e}")
    #                 import traceback
    #                 traceback.print_exc()
    #         except:
    #             pass
    # ===== 路由数据收集逻辑结束 =====
    
    # CRITICAL: 单进程RL决策方案 - 只在rank 0执行RL策略
    # 设计原理：
    # 1. 所有rank都收集全局路由数据（通过all_gather，已在前面完成）
    # 2. 只在rank 0执行RL决策，避免多进程决策冲突
    # 3. 非rank 0直接返回fallback值，等待rank 0的决策通过broadcast同步
    # 注意：dist已在文件开头导入
    is_rank_0 = True
    try:
        if dist.is_initialized():
            is_rank_0 = (dist.get_rank() == 0)
    except (NameError, AttributeError):
        is_rank_0 = True  # 如果dist未定义，假设是单进程（rank 0）
    except Exception:
        pass  # 其他异常，假设是单进程（rank 0）
    
    # CRITICAL: 参考premoe的做法，直接修改replica_map tensor，不需要返回值
    # 如果replica_map为None，说明是旧代码调用，保持向后兼容
    
    # 检查是否应该使用RL决策（只在rank 0且RL队列可用时）
    use_rl_decision = (is_rank_0 and to_rl_q is not None and from_rl_q is not None)

    # 优化 1：按 iteration 采样减少 RL 请求频率
    # K 由参数/环境变量控制：优先使用 Megatron args.rl_interval，其次 FMOE_RL_INTERVAL，最后默认 4
    rl_interval = _get_rl_interval()
    if rl_interval > 1:
        current_iteration = _get_iteration()
        if isinstance(current_iteration, int) and current_iteration >= 0:
            if current_iteration % rl_interval != 0:
                use_rl_decision = False

    # 优化 2：按 layer 采样减少 RL 请求层数
    # 通过环境变量 FMOE_RL_LAYER_STRIDE 控制（默认 1，表示所有 layer 都请求）
    try:
        layer_stride = int(os.environ.get('FMOE_RL_LAYER_STRIDE', '1'))
    except Exception:
        layer_stride = 1
    if layer_id is not None and layer_stride > 1:
        try:
            lid = int(layer_id)
            if lid >= 0 and (lid % layer_stride) != 0:
                use_rl_decision = False
        except Exception:
            pass
    
    # 如果replica_map为None（旧代码路径），使用旧逻辑（直接return，不执行all_reduce）
    if replica_map is None:
        if not use_rl_decision:
            # 非rank 0或RL队列不可用：返回fallback值
            return 0, 0, 0
        # rank 0且RL队列可用：继续执行RL决策逻辑（旧代码路径）
        # ... 下面的代码会处理 ...
    else:
        # 新代码路径：直接修改replica_map tensor
        # 确保replica_map是tensor且在正确的设备上
        if not isinstance(replica_map, torch.Tensor):
            return  # 如果replica_map不是tensor，直接返回
        
        # CRITICAL FIX: 确保replica_map的shape在所有rank上一致
        # 问题：NCCL错误"message truncated"表明不同rank的tensor大小不一致
        # 修复：验证并修复replica_map的shape
        expected_shape = (world_size * num_expert, world_size)
        if replica_map.shape != expected_shape:
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[Shadow Policy] Warning: replica_map shape不一致! 期望{expected_shape}, 实际{replica_map.shape}，重新创建", flush=True)
            # 重新创建正确shape的tensor
            replica_map = torch.zeros(expected_shape, dtype=torch.bool, device=device)
        
        if replica_map.device != device:
            replica_map = replica_map.to(device)
        
        # 再次验证shape（在to(device)之后）
        if replica_map.shape != expected_shape:
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[Shadow Policy] Error: replica_map shape在to(device)后不一致! 期望{expected_shape}, 实际{replica_map.shape}，强制重新创建", flush=True)
            replica_map = torch.zeros(expected_shape, dtype=torch.bool, device=device)
        
        # CRITICAL REFACTOR: 参考premoe的实现，所有rank都执行相同的策略逻辑
        # premoe的策略函数内部有all_gather和all_reduce，确保所有rank都执行完策略计算后才继续
        # 当前实现：所有rank都执行策略函数，但只有rank 0发送RL请求，其他rank使用fallback策略
        # 然后通过all_reduce同步replica_map，确保所有rank都能到达all_reduce点
        
        # 如果非rank 0或RL队列不可用，使用fallback策略
        # 但不要直接return，而是继续执行到统一的all_reduce点
        if not use_rl_decision:
            # 非rank 0或RL队列不可用：使用faster shadow policy作为fallback
            # 使用fast_policy计算fallback策略（只在rank 0计算，非rank 0使用空replica_map）
            if is_rank_0:
                # rank 0但RL队列不可用：使用faster shadow policy
                shadow_expert_list = fast_policy(local_expert_count, global_expert_count, num_expert, world_size, device, all_gather_data)
                for global_exp_idx, should_shadow in enumerate(shadow_expert_list):
                    if should_shadow:
                        expert_rank = global_exp_idx // num_expert
                        rank_select = (expert_rank + 1) % world_size
                        # 直接修改replica_map（参考premoe第236行）
                        if 0 <= global_exp_idx < replica_map.shape[0] and 0 <= rank_select < replica_map.shape[1]:
                            replica_map[global_exp_idx, rank_select] = True
            # 非rank 0使用空的replica_map（会在all_reduce中被rank 0的结果覆盖）
            # 继续执行到统一的all_reduce点（不return）
    
    # CRITICAL REFACTOR: 参考premoe的实现，所有rank都执行相同的策略逻辑
    # premoe的策略函数内部有all_gather和all_reduce，确保所有rank都执行完策略计算后才继续
    # 当前实现：所有rank都执行策略函数，但只有rank 0发送RL请求，其他rank使用fallback策略
    # 然后通过all_reduce同步replica_map，确保所有rank都能到达all_reduce点
    
    # 如果replica_map为None（旧代码路径），使用旧逻辑
    if replica_map is None:
        # 旧代码路径：只在rank 0执行RL决策
        if not use_rl_decision:
            return 0, 0, 0
        # rank 0且RL队列可用：继续执行RL决策逻辑（旧代码路径）
        # Use put_nowait to avoid blocking if queue is full
        try:
            to_rl_q.put_nowait(data)
        except (queue.Full, BrokenPipeError, OSError, ConnectionError, AttributeError):
            # Queue不可用，使用faster shadow policy作为fallback
            # 旧代码路径：返回fallback值
            shadow_expert_list = fast_policy(local_expert_count, global_expert_count, num_expert, world_size, device, all_gather_data)
            for global_exp_idx, should_shadow in enumerate(shadow_expert_list):
                if should_shadow:
                    expert_select = global_exp_idx
                    expert_rank = global_exp_idx // num_expert
                    rank_select = (expert_rank + 1) % world_size
                    if_stored = 1
                    return expert_select, rank_select, if_stored
            return 0, 0, 0
        except Exception:
            # 其他异常，使用fallback策略
            return 0, 0, 0
    
    # CRITICAL REFACTOR: 参考premoe的实现，所有rank都执行相同的策略逻辑
    # 关键：只有rank 0发送RL请求并等待响应，其他rank使用fallback策略
    # 但所有rank都执行到同一个all_reduce点，确保同步
    result = None
    if use_rl_decision:
        # CRITICAL FIX: 使用线程锁，确保同一时间只有一个layer在等待RL响应
        # 这样可以避免多个layer并发请求导致死锁和响应混乱
        global _global_rl_queue_lock
        if _global_rl_queue_lock is None:
            _global_rl_queue_lock = threading.Lock()
        
        # CRITICAL FIX: 锁只保护发送请求的过程，等待响应在锁外进行
        # 这样可以避免rank 0在锁内长时间等待，导致无法到达all_reduce点，与非rank 0形成死锁
        request_sent = False
        expected_layer_id = None
        expected_request_uid = None
        with _global_rl_queue_lock:
            # rank 0且RL队列可用：执行RL决策
            # CRITICAL FIX: 必须先发送请求到RL worker，然后才能获取响应
            # 问题：之前代码直接尝试获取响应，但没有先发送请求，导致RL worker一直等待请求
            try:
                # 先发送请求到RL worker（使用非阻塞put，避免队列满时阻塞）
                # CRITICAL: 检查队列状态
                if to_rl_q is None:
                    if dist.is_initialized() and dist.get_rank() == 0:
                        print(f"[Shadow Policy] Error: to_rl_q is None，使用fallback策略", flush=True)
                    result = None
                    # CRITICAL FIX: 明确重置request_sent和expected_request_uid，确保不会进入等待循环
                    request_sent = False
                    expected_request_uid = None
                    expected_layer_id = None
                else:
                    try:
                        # CRITICAL FIX: 发送包含layer_id、iteration和当前放置方案的完整请求
                        # 获取当前iteration
                        current_iteration = _get_iteration()
                        # CRITICAL FIX: 确保current_iteration不为None，避免比较错误
                        if current_iteration is None:
                            current_iteration = 0
                        if not isinstance(current_iteration, int):
                            try:
                                current_iteration = int(current_iteration)
                            except (ValueError, TypeError):
                                current_iteration = 0
                                                
                        # 获取当前放置方案（上一次迭代的放置方案）
                        # replica_map就是当前的stored_models，表示上一次迭代的放置方案
                        # CRITICAL: 第一次迭代时，replica_map可能为None或全0，这表示初始放置方案p0
                        current_placement = None
                        if replica_map is not None:
                            # 检查replica_map是否全为0（表示初始状态）
                            if isinstance(replica_map, torch.Tensor):
                                is_all_zero = (replica_map.sum().item() == 0)
                                current_placement = replica_map.cpu().numpy()
                            else:
                                current_placement = np.array(replica_map)
                                is_all_zero = (current_placement.sum() == 0)
                            
                            # CRITICAL FIX: 如果replica_map全为0且iteration为0，表示第一次迭代
                            # 此时current_placement应该为None，让RL Worker使用env.reset
                            if is_all_zero and current_iteration == 0:
                                # 第一次迭代，使用None表示初始状态
                                current_placement = None
                                if dist.is_initialized() and dist.get_rank() == 0:
                                    import random
                                    if random.random() < 0.1:  # 10%概率打印
                                        print(f"[Shadow Policy] Rank 0: 第一次迭代（iteration=0），replica_map全为0，使用env.reset", flush=True)
                        else:
                            # replica_map为None，表示第一次迭代
                            current_placement = None
                        
                        # CRITICAL FIX: 验证layer_id和iteration
                        final_layer_id = layer_id if layer_id is not None else -1
                        if final_layer_id < 0:
                            # 只在第一次遇到时打印警告，避免日志过多
                            if not hasattr(global_policy, '_layer_id_warning_printed'):
                                import warnings
                                warnings.warn(
                                    f"[Shadow Policy] layer_id为-1，可能无法区分不同layer的请求。"
                                    f"请确保gate_hook正确设置layer_id属性。",
                                    UserWarning
                                )
                                global_policy._layer_id_warning_printed = True
                        
                        if current_iteration < 0:
                            if dist.is_initialized() and dist.get_rank() == 0:
                                import random
                                if random.random() < 0.1:  # 10%概率打印
                                    print(f"[Shadow Policy] 警告: iteration={current_iteration} < 0，使用0", flush=True)
                            current_iteration = 0
                        
                        # 构建完整的请求数据
                        request_data = {
                            'routing_data': data,  # 当前的路由数据
                            'layer_id': final_layer_id,  # layer索引
                            'iteration': current_iteration,  # 迭代次数
                            'current_placement': current_placement  # 上一次迭代的放置方案
                        }
                        # CRITICAL FIX: 为每个请求分配唯一request_uid，彻底避免同layer并发导致的响应错配
                        # 注意：request_uid必须在发送请求之前分配，但只有在成功发送后才使用
                        # CRITICAL FIX: 只有在成功发送请求后才递增_global_rl_request_uid，避免未发送请求的layer进入等待循环
                        global _global_rl_request_uid
                        temp_layer_id = final_layer_id
                        
                        # CRITICAL FIX: 根据官方文档，multiprocessing.Queue的qsize()在多进程环境下不可靠
                        # 避免使用qsize()进行关键逻辑判断，直接使用put_nowait()或put() with timeout
                        # 使用put_nowait()，如果队列满会抛出queue.Full异常，由异常处理处理
                        # CRITICAL FIX: 只有在成功发送请求后才分配request_uid并设置request_sent，避免未发送请求的layer进入等待循环
                        try:
                            # 先分配request_uid（在try块内，如果失败会被回退）
                            _global_rl_request_uid += 1
                            temp_request_uid = _global_rl_request_uid
                            request_data['request_uid'] = temp_request_uid
                            
                            # 尝试发送请求
                            # CRITICAL FIX: 添加队列对象诊断，确保队列对象正确
                            queue_id_before = id(to_rl_q) if to_rl_q is not None else None
                            to_rl_q.put_nowait(request_data)
                            
                            # CRITICAL FIX: 只有在成功发送请求后，才设置request_sent和expected_request_uid
                            # 这是唯一设置request_sent=True的地方，确保只有成功发送请求的layer才进入等待循环
                            request_sent = True  # 标记请求已发送
                            expected_request_uid = temp_request_uid  # 只有在成功发送后才设置
                            expected_layer_id = temp_layer_id  # 只有在成功发送后才设置
                            
                            # DEBUG: 添加更详细的日志（不依赖qsize()）
                            if dist.is_initialized() and dist.get_rank() == 0:
                                import random
                                debug_print_rl = (random.random() < 0.1)  # 10%概率打印，增加可见性
                                if debug_print_rl:
                                    print(f"[Shadow Policy] Rank 0: 已发送RL请求 (request_uid={expected_request_uid}, layer_id={expected_layer_id}, iteration={current_iteration}, data shape={data.shape if hasattr(data, 'shape') else type(data)}, queue_id={queue_id_before})，等待响应...", flush=True)
                        except queue.Full:
                            # 队列满，回退request_uid，不设置request_sent和expected_request_uid，避免进入等待循环
                            _global_rl_request_uid -= 1  # 回退request_uid，避免浪费
                            # CRITICAL FIX: 确保request_sent保持为False，expected_request_uid保持为None
                            # 这样条件`if request_sent and result is None and expected_request_uid is not None:`不会满足
                            raise
                    except queue.Full:
                        # Queue已满，使用fallback策略
                        # CRITICAL FIX: 确保request_sent保持为False，expected_request_uid保持为None
                        # 这样条件`if request_sent and result is None and expected_request_uid is not None:`不会满足
                        if dist.is_initialized() and dist.get_rank() == 0:
                            print(f"[Shadow Policy] Warning: RL请求队列已满，使用fallback策略（RL worker可能处理较慢）", flush=True)
                        result = None  # 使用fallback策略
                        # CRITICAL FIX: 明确重置request_sent和expected_request_uid，确保不会进入等待循环
                        request_sent = False
                        expected_request_uid = None
                        expected_layer_id = None
                    except (BrokenPipeError, OSError, ConnectionError, AttributeError) as e:
                        # Queue不可用，使用fallback策略
                        # CRITICAL FIX: 确保request_sent保持为False，expected_request_uid保持为None
                        if dist.is_initialized() and dist.get_rank() == 0:
                            print(f"[Shadow Policy] Warning: RL请求队列不可用，使用fallback策略: {e}", flush=True)
                        result = None  # 使用fallback策略
                        # CRITICAL FIX: 明确重置request_sent和expected_request_uid，确保不会进入等待循环
                        request_sent = False
                        expected_request_uid = None
                        expected_layer_id = None
            except Exception as e:
                # 其他异常，使用fallback策略
                # CRITICAL FIX: 确保request_sent保持为False，expected_request_uid保持为None
                if dist.is_initialized() and dist.get_rank() == 0:
                    print(f"[Shadow Policy] Error: 发送RL请求失败，使用fallback策略: {e}", flush=True)
                result = None  # 使用fallback策略
                # CRITICAL FIX: 明确重置request_sent和expected_request_uid，确保不会进入等待循环
                request_sent = False
                expected_request_uid = None
                expected_layer_id = None
        # 锁在这里释放，确保其他layer可以发送请求
        
        # CRITICAL REFACTOR: 使用响应缓存字典，彻底解决FIFO队列导致的响应错配和死锁
        # 启动响应分发线程（如果尚未启动）
        # CRITICAL FIX: 添加诊断日志，确保只有真正发送了请求的layer才进入等待循环
        # 先检查是否有bug：expected_request_uid被设置但request_sent为False
        if result is None and expected_request_uid is not None and not request_sent:
            # CRITICAL FIX: 诊断日志 - 如果expected_request_uid被设置但request_sent为False，说明有bug
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[Shadow Policy] ERROR: 检测到bug! expected_request_uid={expected_request_uid}, layer_id={expected_layer_id}, 但request_sent=False，说明请求未发送但request_uid被设置了。这不应该发生！强制重置。", flush=True)
            # 强制重置，避免进入等待循环
            expected_request_uid = None
            expected_layer_id = None
            request_sent = False
        
        # CRITICAL FIX: 只有真正发送了请求的layer才进入等待循环
        if request_sent and result is None and expected_request_uid is not None:
            # CRITICAL FIX: 确保响应分发线程已启动
            _start_rl_response_dispatcher(from_rl_q)
            
            # CRITICAL FIX: 使用非常短的超时时间，如果超时就立即使用fallback值
            # 这样可以确保rank 0能及时到达all_reduce点，避免与其他rank形成死锁
            # max_total_wait 支持通过环境变量 FMOE_RL_MAX_WAIT 调整，默认 0.5 秒
            max_retries = 50  # 减少重试次数到50次（总等待时间约0.5秒）
            retry_delay = 0.01  # 每次重试间隔10ms
            try:
                max_total_wait = float(os.environ.get("FMOE_RL_MAX_WAIT", "0.5"))
                if max_total_wait <= 0:
                    max_total_wait = 0.5
            except Exception:
                max_total_wait = 0.5  # 解析失败时回退到默认值
            start_wait_time = time.time()
            
            # CRITICAL FIX: 强制打印日志，确保能看到等待循环的执行情况
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[Shadow Policy] Rank 0: 开始等待RL响应 (request_uid={expected_request_uid}, layer_id={expected_layer_id}, max_retries={max_retries}, max_total_wait={max_total_wait}秒)", flush=True)
            else:
                # CRITICAL FIX: 非rank 0的进程应该快速跳过，到达all_reduce点
                print(f"[Shadow Policy] Rank {dist.get_rank()}: 跳过RL等待（非rank 0），直接使用fallback策略，准备执行all_reduce", flush=True)
            
            # CRITICAL REFACTOR: 从缓存字典读取响应，而不是从队列读取
            # 这样可以彻底避免FIFO队列导致的响应错配问题
            # CRITICAL: 确保锁已初始化
            if _global_rl_response_cache_lock is None:
                _global_rl_response_cache_lock = threading.Lock()
            
            # CRITICAL FIX: 确保循环能正确执行，添加初始日志
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[Shadow Policy] Rank 0: 进入等待循环 (request_uid={expected_request_uid}, layer_id={expected_layer_id})", flush=True)
            
            for retry in range(max_retries):
                # CRITICAL FIX: 先检查总等待时间，超时则立即使用fallback值
                elapsed_time = time.time() - start_wait_time
                if elapsed_time > max_total_wait:
                    # CRITICAL FIX: 超时则立即使用fallback值，确保能及时到达all_reduce点
                    if dist.is_initialized() and dist.get_rank() == 0:
                        print(f"[Shadow Policy] Rank 0: RL worker响应超时（>{max_total_wait}秒，request_uid={expected_request_uid}, layer_id={expected_layer_id}, 重试次数={retry}），立即使用fallback值以确保all_reduce不阻塞", flush=True)
                    result = None  # 使用fallback值
                    break
                
                # 从缓存字典读取响应
                with _global_rl_response_cache_lock:
                    cache_size_before = len(_global_rl_response_cache)
                    cache_keys = list(_global_rl_response_cache.keys())[:10]  # 只取前10个用于诊断
                    if expected_request_uid in _global_rl_response_cache:
                        # 找到匹配的响应
                        expert_idx, gpu_idx, timestamp = _global_rl_response_cache[expected_request_uid]
                        result = (expert_idx, gpu_idx)  # 返回旧格式，保持兼容
                        # 从缓存中删除（避免重复使用）
                        del _global_rl_response_cache[expected_request_uid]
                        
                        # DEBUG: 增加日志频率，确保能看到匹配成功
                        if dist.is_initialized() and dist.get_rank() == 0:
                            elapsed = time.time() - start_wait_time
                            print(f"[Shadow Policy] Rank 0: 从缓存字典收到匹配的RL响应: {result} (request_uid={expected_request_uid}, layer_id={expected_layer_id}, 重试次数={retry}, 等待时间={elapsed*1000:.1f}ms, 缓存大小={cache_size_before})", flush=True)
                        break
                    # 不再打印高频诊断信息，以减少训练开销
                
                # 如果缓存中没有，等待一段时间后重试
                time.sleep(retry_delay)
                
                # CRITICAL FIX: 强制打印日志，确保等待循环在执行（每5次重试打印一次，增加可见性）
                # 不使用qsize()，因为它在多进程环境下不可靠
                # CRITICAL FIX: 第一次迭代（retry=0）也打印日志，确保能看到循环在执行
                # 不再打印高频“等待RL响应中”日志，以减少训练开销
                
                # 定期清理过期响应
                if retry % 20 == 0 and retry > 0:  # 每20次重试清理一次
                    _cleanup_expired_responses()
    
    # CRITICAL REFACTOR: 参考premoe的实现，所有rank都执行相同的策略逻辑
    # premoe的策略函数内部有all_gather和all_reduce，确保所有rank都执行完策略计算后才继续
    # 当前实现：所有rank都执行策略函数，但只有rank 0发送RL请求，其他rank使用fallback策略
    # 然后通过all_reduce同步replica_map，确保所有rank都能到达all_reduce点
    
    # CRITICAL: 所有rank都执行到同一个all_reduce点，确保同步
    # 无论是否使用RL决策，所有rank都执行这个all_reduce（参考premoe第248行）
    if replica_map is not None:
        # 新代码路径：直接修改replica_map
        if result is not None:
            # RL worker返回结果，使用RL决策（只在rank 0）
            # result格式: (expert_select, rank_select, if_stored)
            expert_select = result[0]
            rank_select = result[1] % world_size
            if_stored = result[1] // world_size if len(result) > 2 else 1
            
            # 根据决策结果修改replica_map（参考premoe第236行）
            if 0 <= expert_select < replica_map.shape[0] and 0 <= rank_select < replica_map.shape[1]:
                if if_stored == 1:  # 创建副本
                    expert_rank = expert_select // num_expert
                    if expert_rank != rank_select:  # 不能在自己的rank上创建副本
                        replica_map[expert_select, rank_select] = True
                elif if_stored == 2:  # 删除副本
                    expert_rank = expert_select // num_expert
                    if expert_rank != rank_select:  # 不能在自己的rank上删除副本
                        replica_map[expert_select, rank_select] = False
        # 如果result为None，使用fallback策略（replica_map已经在前面被修改）
        
        # CRITICAL REFACTOR: 参考premoe第248行，在策略函数内部执行all_reduce
        # 这样可以确保所有rank都执行完策略计算后才继续，避免死锁
        # 无论是否使用RL决策，所有rank都执行这个all_reduce
        if dist.is_initialized():
            try:
                from ..functions import get_moe_group
                moe_group = get_moe_group()
                # CRITICAL FIX: 确保replica_map的shape在所有rank上一致
                # 问题：NCCL错误"message truncated"表明不同rank的tensor大小不一致
                # 修复：在all_reduce之前，确保所有rank的replica_map shape完全一致
                expected_shape = (world_size * num_expert, world_size)
                current_rank = dist.get_rank() if dist.is_initialized() else 0
                if replica_map.shape != expected_shape:
                    print(f"[Shadow Policy] Rank {current_rank}: 错误: replica_map shape不一致! 期望{expected_shape}, 实际{replica_map.shape}，重新创建", flush=True)
                    # 重新创建正确shape的tensor，但保留原有数据（如果可能）
                    old_replica_map = replica_map.clone() if isinstance(replica_map, torch.Tensor) else None
                    replica_map = torch.zeros(expected_shape, dtype=torch.bool, device=device)
                    # 尝试恢复数据（如果shape兼容）
                    if old_replica_map is not None:
                        min_shape = (min(replica_map.shape[0], old_replica_map.shape[0]), 
                                   min(replica_map.shape[1], old_replica_map.shape[1]))
                        replica_map[:min_shape[0], :min_shape[1]] = old_replica_map[:min_shape[0], :min_shape[1]]
                
                replica_map_device = replica_map.to(device)
                # 再次验证shape（在to(device)之后）
                if replica_map_device.shape != expected_shape:
                    print(f"[Shadow Policy] Rank {current_rank}: 严重错误: replica_map_device shape在to(device)后不一致! 期望{expected_shape}, 实际{replica_map_device.shape}，强制重新创建", flush=True)
                    # 强制重新创建
                    replica_map_device = torch.zeros(expected_shape, dtype=torch.bool, device=device)
                
                # 使用MAX操作同步：如果任何一个rank设置了某个expert的副本，所有rank都知道
                # 使用异步all_reduce+超时，避免某个rank卡住导致所有rank等待
                # DEBUG: 添加日志确认所有rank都执行到这里
                import random
                debug_print = (random.random() < 0.01)  # 1%概率打印，避免日志过多
                
                # CRITICAL: 在all_reduce之前，再次验证所有rank的tensor大小
                # 计算tensor的字节大小，确保一致
                expected_size_bytes = replica_map_device.numel() * replica_map_device.element_size()
                if debug_print:
                    print(f"[Shadow Policy] Rank {current_rank}: all_reduce前验证 - shape={replica_map_device.shape}, size_bytes={expected_size_bytes}, dtype={replica_map_device.dtype}", flush=True)
                
                if debug_print:
                    print(f"[Shadow Policy] Rank {current_rank}: 准备执行all_reduce，replica_map shape={replica_map.shape}, sum={replica_map.sum().item()}, use_rl_decision={use_rl_decision}", flush=True)
                
                # CRITICAL REFACTOR: 参考premoe第248行，使用同步all_reduce（不是async_op）
                # premoe的策略函数内部使用同步all_reduce，确保所有rank都执行完策略计算后才继续
                # 这样可以避免rank 0在等待RL响应时卡住，而其他rank已经到达all_reduce点，形成死锁
                # 注意：如果rank 0在等待RL响应时超时，会使用fallback策略，然后所有rank都会到达all_reduce点
                # CRITICAL FIX: 添加诊断日志，确认所有rank都到达all_reduce点
                if current_rank == 0:
                    print(f"[Shadow Policy] Rank 0: 准备执行all_reduce（等待其他rank到达）", flush=True)
                else:
                    print(f"[Shadow Policy] Rank {current_rank}: 到达all_reduce点（等待rank 0和其他rank）", flush=True)
                
                try:
                    # 使用同步all_reduce，确保所有rank都执行完策略计算后才继续
                    # 参考premoe第248行：dist.all_reduce(g_p_idx, group=moe_group)
                    all_reduce_start_time = time.time()
                    dist.all_reduce(replica_map_device, op=dist.ReduceOp.MAX, group=moe_group)
                    all_reduce_elapsed = time.time() - all_reduce_start_time
                    # 将同步后的结果复制回原tensor
                    if replica_map.device.type == 'cpu':
                        replica_map.copy_(replica_map_device.cpu())
                    else:
                        replica_map.copy_(replica_map_device)
                    # DEBUG: 确认all_reduce完成 - 强制打印日志，确保能看到all_reduce是否完成
                    # CRITICAL FIX: 在多节点环境下，all_reduce可能卡住，需要强制打印日志来诊断
                    print(f"[Shadow Policy] Rank {current_rank}: all_reduce完成（耗时{all_reduce_elapsed:.3f}秒），同步后replica_map sum={replica_map.sum().item()}", flush=True)
                except Exception as e:
                    # 如果all_reduce失败，继续使用本地replica map
                    print(f"[Shadow Policy] Rank {current_rank}: all_reduce失败: {e}", flush=True)
                    import traceback
                    traceback.print_exc()
            except Exception as e:
                # 如果all_reduce失败，继续使用本地replica map
                current_rank = dist.get_rank() if dist.is_initialized() else 'N/A'
                print(f"[Shadow Policy] Rank {current_rank}: replica map all_reduce失败，使用本地值: {e}", flush=True)
        # 诊断日志：标记global_policy在当前rank上的结束，便于确认是否所有rank都从策略函数安全返回
        try:
            if dist.is_initialized():
                current_rank = dist.get_rank()
                print(f"[Shadow Policy] Rank {current_rank}: global_policy结束，已完成replica map同步", flush=True)
        except Exception:
            # 诊断日志失败不影响正常执行
            pass
        return
    else:
        # 旧代码路径：返回决策值
        if result is not None:
            # result格式: (expert_select, rank_select, if_stored)
            return result[0], result[1] % world_size, result[1] // world_size if len(result) > 2 else 1
        else:
            # Fallback: 使用faster shadow policy
            shadow_expert_list = fast_policy(local_expert_count, global_expert_count, num_expert, world_size, device, all_gather_data)
            for global_exp_idx, should_shadow in enumerate(shadow_expert_list):
                if should_shadow:
                    expert_select = global_exp_idx
                    expert_rank = global_exp_idx // num_expert
                    rank_select = (expert_rank + 1) % world_size
                    if_stored = 1
                    return expert_select, rank_select, if_stored
            return 0, 0, 0
    
    # RL worker返回结果
    if replica_map is not None:
        # 新代码路径：直接修改replica_map
        # result格式: (expert_select, rank_select, if_stored)
        expert_select = result[0]
        rank_select = result[1] % world_size
        if_stored = result[1] // world_size if len(result) > 2 else 1
        
        # 根据决策结果修改replica_map（参考premoe第236行）
        if 0 <= expert_select < replica_map.shape[0] and 0 <= rank_select < replica_map.shape[1]:
            if if_stored == 1:  # 创建副本
                expert_rank = expert_select // num_expert
                if expert_rank != rank_select:  # 不能在自己的rank上创建副本
                    replica_map[expert_select, rank_select] = True
            elif if_stored == 2:  # 删除副本
                expert_rank = expert_select // num_expert
                if expert_rank != rank_select:  # 不能在自己的rank上删除副本
                    replica_map[expert_select, rank_select] = False
        
        # CRITICAL FIX: 所有rank都执行到同一个all_reduce点，确保同步
        # 这样可以避免rank 0等待非rank 0的死锁问题
        # 无论是否使用RL决策，所有rank都执行这个all_reduce
        if dist.is_initialized():
            try:
                from ..functions import get_moe_group
                moe_group = get_moe_group()
                replica_map_device = replica_map.to(device)
                # 使用MAX操作同步：如果任何一个rank设置了某个expert的副本，所有rank都知道
                # 使用异步all_reduce+超时，避免某个rank卡住导致所有rank等待
                work = dist.all_reduce(replica_map_device, op=dist.ReduceOp.MAX, group=moe_group, async_op=True)
                timeout_seconds = 2.0  # 缩短超时时间到2秒，快速失败
                start_time = time.time()
                timed_out = False
                
                while not work.is_completed():
                    if time.time() - start_time > timeout_seconds:
                        timed_out = True
                        if dist.get_rank() == 0:
                            print(f"[Shadow Policy] Warning: replica map all_reduce超时（>{timeout_seconds}秒），使用本地值", flush=True)
                        break
                    time.sleep(0.001)
                
                if not timed_out and work.is_completed():
                    try:
                        work.wait()
                        # 将同步后的结果复制回原tensor
                        if replica_map.device.type == 'cpu':
                            replica_map.copy_(replica_map_device.cpu())
                        else:
                            replica_map.copy_(replica_map_device)
                    except Exception as e:
                        # 如果wait失败，继续使用本地replica map
                        if dist.get_rank() == 0:
                            print(f"[Shadow Policy] Warning: all_reduce wait失败: {e}", flush=True)
                # 如果超时，继续使用本地replica map（不调用work.wait()，避免阻塞）
            except Exception as e:
                # 如果all_reduce失败，继续使用本地replica map
                if dist.get_rank() == 0:
                    print(f"[Shadow Policy] Warning: replica map all_reduce失败，使用本地值: {e}", flush=True)
        return
    else:
        # 旧代码路径：返回决策值
        # result格式: (expert_select, rank_select, if_stored)
        return result[0], result[1] % world_size, result[1] // world_size if len(result) > 2 else 1


def _merge_routing_trajectories(output_path=None):
    """
    合并所有已保存的轨迹文件为单个文件（可选，用于最终处理）
    
    Args:
        output_path: 输出文件路径，如果为None则使用默认路径
    """
    global _routing_data_trajectory_ids, _routing_data_save_path, _routing_data_metadata_path
    
    if len(_routing_data_trajectory_ids) == 0:
        print("[路由数据收集] 没有轨迹需要合并")
        return False
    
    try:
        # 确定输出路径
        if output_path is None:
            base_path = _routing_data_save_path.rsplit('.', 1)[0] if '.' in os.path.basename(_routing_data_save_path) else _routing_data_save_path
            output_path = f"{base_path}.merged.npz"
        
        print(f"[路由数据收集] 开始合并 {len(_routing_data_trajectory_ids)} 个轨迹...")
        
        # 加载所有轨迹
        trajectories = []
        base_path = _routing_data_save_path.rsplit('.', 1)[0] if '.' in os.path.basename(_routing_data_save_path) else _routing_data_save_path
        
        for traj_id in _routing_data_trajectory_ids:
            traj_path = f"{base_path}.traj_{traj_id:06d}.npz"
            if os.path.exists(traj_path):
                try:
                    traj_data = np.load(traj_path)
                    trajectory = traj_data['trajectory']
                    
                    # 验证校验和
                    expected_checksum = traj_data.get('checksum', '')
                    actual_checksum = _compute_data_checksum(trajectory)
                    if expected_checksum and expected_checksum != actual_checksum:
                        print(f"[路由数据收集] 警告: 轨迹 {traj_id} 校验和验证失败，跳过")
                        continue
                    
                    trajectories.append(trajectory)
                except Exception as e:
                    print(f"[路由数据收集] 警告: 加载轨迹 {traj_id} 失败: {e}，跳过")
            else:
                print(f"[路由数据收集] 警告: 轨迹文件 {traj_path} 不存在，跳过")
        
        if len(trajectories) == 0:
            print("[路由数据收集] 没有有效的轨迹可以合并")
            return False
        
        # 堆叠所有轨迹
        all_trajectories = np.stack(trajectories, axis=0)  # Shape: [num_samples, train_step, n_e, n_g]
        
        # 保存合并后的数据
        np.savez_compressed(
            output_path,
            trajectories=all_trajectories,
            trajectory_ids=_routing_data_trajectory_ids,
            num_trajectories=len(trajectories)
        )
        
        # 打印统计信息
        data_size_mb = all_trajectories.nbytes / 1024 / 1024
        print(f"[路由数据收集] 合并完成: {len(trajectories)} 个轨迹已保存到 {output_path}")
        print(f"[路由数据收集] 数据形状: {all_trajectories.shape}, 大小: {data_size_mb:.2f} MB")
        print(f"[路由数据收集] 数据范围: [{all_trajectories.min()}, {all_trajectories.max()}]")
        
        return True
        
    except Exception as e:
        print(f"[路由数据收集] 错误: 合并轨迹失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def finalize_routing_data_collection(merge_trajectories=False):
    """
    完成路由数据收集，保存最终数据
    在训练结束时调用此函数确保所有数据都被保存
    
    Args:
        merge_trajectories: 是否合并所有轨迹为单个文件
    """
    global _routing_data_buffer, _routing_data_trajectory_ids, _routing_data_step_count
    global _routing_data_collection_enabled, _routing_data_metadata_path
    
    if not _routing_data_collection_enabled:
        return
    
    try:
        if dist.get_rank() == 0:
            # 保存最后的检查点
            _save_checkpoint_metadata()
            
            # 如果缓冲区中有未完成的数据，可以选择丢弃或保存（这里选择丢弃不完整的轨迹）
            if len(_routing_data_buffer) > 0:
                print(f"[路由数据收集] 警告: 丢弃 {len(_routing_data_buffer)} 个不完整的轨迹步")
                _routing_data_buffer = []
                _routing_data_system_state_buffer = []
                _routing_data_step_count = 0
            
            # 可选：合并所有轨迹为单个文件
            if merge_trajectories and len(_routing_data_trajectory_ids) > 0:
                _merge_routing_trajectories()
            
            print(f"[路由数据收集] 最终保存完成，共 {len(_routing_data_trajectory_ids)} 个轨迹")
            print(f"[路由数据收集] 元数据文件: {_routing_data_metadata_path}")
    except Exception as e:
        print(f"[路由数据收集] 错误: 完成收集时出错: {e}")
        import traceback
        traceback.print_exc()


def fast_policy(local_expert_count, _gec, num_expert, world_size, device, all_gather_data=None):
    r"""
    This is the policy for two-layer MLPs, using the formula in the PPoPP paper.
    A few parameters are used in this policy.
    * `d_model`: feature length of the MLP input and output.
    * `alpha`: the ratio of the MLP's hidden size to `d_model`.
    * `bw_net`: bandwidth of the network (GBps)
    * `bw_mm`: computation throughput of performing GeMM (FLOPs)
    """
    bw_net = float_from_env('FMOE_FASTER_GLBPLC_NETBW', 5e9 )
    bw_mm = float_from_env('FMOE_FASTER_GLBPLC_GPUTP', 46e12)
    alpha = float_from_env('FMOE_FASTER_GLBPLC_ALPHA', 2)
    d_model = float_from_env('FMOE_FASTER_GLBPLC_DMODEL', 1024)

    moe_group = get_moe_group()
    local_expert_count = local_expert_count.to(device)
    _gec = _gec.to(device)
    
    # CRITICAL FIX: 如果提供了all_gather_data，直接使用，避免重复执行all_gather
    # 这样可以避免all_gather超时导致训练卡住
    if all_gather_data is not None:
        # 使用传入的all_gather_data，转换为tensor格式
        try:
            # all_gather_data是numpy数组，形状为[num_expert, world_size]
            # 需要转换为tensor格式，形状为[world_size, num_expert]
            all_gather_data_tensor = torch.from_numpy(all_gather_data).T.to(device)
            all_global_expert_count = all_gather_data_tensor
        except Exception as e:
            # 转换失败，使用本地数据
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[Fast Policy] Warning: all_gather_data转换失败，使用本地数据: {e}", flush=True)
            agecs = [torch.zeros_like(local_expert_count) for _ in range(world_size)]
            if dist.is_initialized():
                my_rank = dist.get_rank()
                agecs[my_rank] = local_expert_count
            else:
                agecs[0] = local_expert_count
            all_global_expert_count = torch.stack(agecs)
    else:
        # 如果没有提供all_gather_data，执行all_gather（向后兼容）
        # CRITICAL: 添加错误处理和超时机制，避免 all_gather 阻塞导致训练卡住
        try:
            agecs = [torch.empty_like(local_expert_count) for _ in range(world_size)]
            # CRITICAL FIX: 使用异步 all_gather + 超时机制，避免某个rank卡住导致所有rank都卡住
            work = dist.all_gather(agecs, local_expert_count, group=moe_group, async_op=True)
            # 设置超时时间（2秒），如果超时则使用本地数据继续
            timeout_seconds = 2.0  # 缩短超时时间，快速失败
            start_time = time.time()
            timed_out = False
            while not work.is_completed():
                if time.time() - start_time > timeout_seconds:
                    # 超时，使用本地数据继续，避免死锁
                    timed_out = True
                    if dist.is_initialized() and dist.get_rank() == 0:
                        print(f"[Fast Policy] Warning: all_gather 超时（>{timeout_seconds}秒），使用本地数据，可能某个rank卡住", flush=True)
                    break
                time.sleep(0.001)  # 短暂休眠，避免busy-waiting
            
            # 如果完成，获取结果
            if not timed_out and work.is_completed():
                work.wait()  # 确保操作完成
                all_global_expert_count = torch.stack(agecs)
            else:
                # 超时或未完成，使用本地数据（不调用work.wait()，避免阻塞）
                raise TimeoutError(f"all_gather timeout after {timeout_seconds} seconds")
        except (Exception, TimeoutError) as e:
            # 如果 all_gather 失败或超时，使用本地数据作为 fallback
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[Fast Policy] Warning: all_gather 失败，使用本地数据: {e}", flush=True)
            # 创建假的全局数据（只包含本地 rank 的数据）
            agecs = [torch.zeros_like(local_expert_count) for _ in range(world_size)]
            if dist.is_initialized():
                my_rank = dist.get_rank()
                agecs[my_rank] = local_expert_count
            else:
                agecs[0] = local_expert_count
            all_global_expert_count = torch.stack(agecs)
    # TODO: data type other than float
    data_size = 4 

    fwd_expert_counts = all_global_expert_count.sum(1).cpu()
    B_ws, indices = fwd_expert_counts.flatten().sort(0, descending=True)
    alphaH2 = alpha * (d_model ** 2)
    B_w = B_ws[0]

    comm = float('+inf')
    send_feature_time = d_model * data_size / bw_net
    send_model_time = 2 * alphaH2 * data_size / bw_net
    comp_time = 4 * alphaH2 / bw_mm
    lat_base = 3 * comp_time * B_w + 4 * send_feature_time * B_w

    res = torch.zeros(world_size * num_expert, dtype=torch.bool)
    shadow_time = 0

    for i, index in enumerate(indices):
        if i + 1 == indices.numel():
            break
        B_k = B_ws[i + 1]
        shadow_time += send_model_time
        lat_new = 3 * comp_time * B_k + 4 * send_feature_time * B_k + shadow_time
        if lat_new < lat_base:
            lat_base = lat_new
            res[index] = True
        else:
            break
    return res.tolist()

def no_shadow_policy(_lec, _gec, num_expert, world_size):
    res = torch.zeros(world_size * num_expert, dtype=bool)
    return res


def _prophet_perf_model_time(H, P, num_expert, world_size, batch_size, seq_len):
    """
    Prophet性能模型：估算给定放置方案P下的执行时间
    
    Args:
        H: GPU负载向量，H[i]表示GPU i处理的token数量
        P: Expert放置矩阵，P[i,j]=1表示expert i在GPU j上有副本
        num_expert: 每个GPU的expert数量
        world_size: GPU数量
        batch_size: batch大小
        seq_len: 序列长度
    
    Returns:
        估算的执行时间（相对值）
    """
    # 简化性能模型：使用最大负载作为瓶颈
    # 实际实现可以根据网络带宽、计算吞吐量等更精确建模
    if len(H) == 0:
        return float('inf')
    
    # 考虑副本后的负载分布
    # 如果expert在多个GPU上有副本，负载会被分散
    adjusted_H = H.copy()
    
    # 对于每个expert，如果有副本，将负载分散到有副本的GPU上
    for expert_idx in range(world_size * num_expert):
        expert_rank = expert_idx // num_expert
        # 找到该expert的所有副本位置
        replica_gpus = []
        if P is not None and expert_idx < P.shape[0]:
            for gpu_idx in range(world_size):
                if gpu_idx < P.shape[1] and P[expert_idx, gpu_idx]:
                    replica_gpus.append(gpu_idx)
        
        # 如果expert有副本，负载会被分散（简化模型）
        # 实际实现可以更精确地考虑网络传输开销
        if len(replica_gpus) > 0:
            # 简化：假设负载均匀分散到所有副本
            # 实际应该考虑原始路由数据S
            pass  # 这里简化处理，实际应该根据S矩阵计算
    
    # 返回最大负载（瓶颈）
    return float(np.max(adjusted_H))


def _prophet_balanced(H, threshold=None, batch_size=None, seq_len=None, num_experts=None):
    """
    判断负载是否平衡
    
    Args:
        H: GPU负载向量
        threshold: 平衡阈值，如果为None则自动计算
        batch_size: batch大小（用于自动计算阈值）
        seq_len: 序列长度（用于自动计算阈值）
        num_experts: expert总数（用于自动计算阈值）
    
    Returns:
        bool: True表示已平衡，False表示未平衡
    """
    if len(H) == 0:
        return True
    
    max_H = np.max(H)
    min_H = np.min(H)
    diff = max_H - min_H
    
    # 如果提供了阈值，直接使用
    if threshold is not None:
        return diff < threshold
    
    # 否则自动计算阈值：3 * BS * SeqLen / Ne
    if batch_size is not None and seq_len is not None and num_experts is not None:
        auto_threshold = 3 * batch_size * seq_len / num_experts
        return diff < auto_threshold
    
    # 如果无法自动计算，使用默认阈值（相对值）
    default_threshold = np.mean(H) * 0.1  # 10%的均值作为阈值
    return diff < default_threshold


def _prophet_heuristic_schedule(S, H, Emem, C, num_expert, world_size, batch_size=None, seq_len=None):
    """
    Prophet启发式专家调度算法（贪心搜索）
    
    Args:
        S: Token传输矩阵，S[j,i]表示从GPU j发送到GPU i的token数量（对于选中的hot expert）
            形状: [world_size, world_size]，S[j,i]表示从GPU j到GPU i的token数
        H: GPU负载向量，H[i]表示GPU i处理的token数量（代理负载）
            形状: [world_size]
        Emem: 每个GPU最多存储的expert数量（内存限制）
        C: 复制度，每个选中的hot expert会被复制到top-C个GPU
        num_expert: 每个GPU的expert数量
        world_size: GPU数量
        batch_size: batch大小（用于平衡判断）
        seq_len: 序列长度（用于平衡判断）
    
    Returns:
        P: Expert放置矩阵，P[i,j]=1表示expert i在GPU j上有副本
           形状: [world_size * num_expert, world_size]
        L_best: 选中的expert列表（用于复制的expert索引）
    """
    # 初始化：从EP（Expert Parallelism）开始，每个expert只在其原始GPU上
    # P[i,j] = 1 表示expert i在GPU j上有副本
    # 初始状态：expert i只在其原始GPU (i // num_expert) 上
    P_best = np.zeros((world_size * num_expert, world_size), dtype=bool)
    for expert_idx in range(world_size * num_expert):
        original_gpu = expert_idx // num_expert
        if original_gpu < world_size:
            P_best[expert_idx, original_gpu] = True
    
    P_work = P_best.copy()
    T_best = float('inf')
    L_best = set()
    L_work = set()
    
    # Num[j]: GPU j上存储的额外expert数量（副本数）
    Num = np.zeros(world_size, dtype=int)
    
    # 初始状态：每个GPU存储num_expert个expert（原始分配）
    for gpu_idx in range(world_size):
        Num[gpu_idx] = num_expert
    
    # 计算初始性能（baseline）
    T0 = _prophet_perf_model_time(H.copy(), P_best, num_expert, world_size, batch_size, seq_len)
    T_best = T0
    
    # 计算平衡阈值
    num_experts_total = world_size * num_expert
    threshold = None
    if batch_size is not None and seq_len is not None:
        threshold = 3 * batch_size * seq_len / num_experts_total
    
    # 贪心迭代：直到负载平衡或内存饱和
    max_iterations = world_size * num_expert * C  # 防止无限循环
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        
        # 检查是否已平衡
        if _prophet_balanced(H, threshold, batch_size, seq_len, num_experts_total):
            break
        
        # (Greedy-1) 找到负载最高的GPU（当前straggler）
        i = int(np.argmax(H))
        
        # (Greedy-2) 选择top-C个GPU，这些GPU发送最多token到GPU i
        # 找到GPU i上的hot expert（负载最高的expert）
        # 简化：假设GPU i上的所有expert都是hot expert，选择发送最多token的expert
        
        # 计算每个expert在GPU i上的负载
        # S矩阵的列i表示发送到GPU i的token数
        # 我们需要找到GPU i上负载最高的expert
        expert_loads_on_i = {}
        for expert_idx in range(i * num_expert, (i + 1) * num_expert):
            # 计算发送到该expert的token总数（从所有GPU）
            total_tokens = 0
            for src_gpu in range(world_size):
                if src_gpu < S.shape[0] and i < S.shape[1]:
                    # S[src_gpu, i]表示从src_gpu发送到GPU i的token数
                    # 这里简化：假设所有发送到GPU i的token都均匀分配给该GPU上的expert
                    # 实际应该根据路由数据更精确计算
                    total_tokens += S[src_gpu, i] if src_gpu != i else 0
            expert_loads_on_i[expert_idx] = total_tokens
        
        # 如果没有找到hot expert，尝试下一个straggler
        if len(expert_loads_on_i) == 0:
            # 标记GPU i为已处理（通过降低其负载）
            H[i] = 0
            continue
        
        # 选择负载最高的expert（hot expert）
        expert_i = max(expert_loads_on_i.items(), key=lambda x: x[1])[0]
        
        # 找到发送最多token到GPU i的top-C个GPU
        # 计算从每个GPU发送到GPU i的token数
        tokens_to_i = []
        for src_gpu in range(world_size):
            if src_gpu != i and src_gpu < S.shape[0] and i < S.shape[1]:
                tokens_to_i.append((src_gpu, S[src_gpu, i]))
        
        # 按token数降序排序，选择top-C
        tokens_to_i.sort(key=lambda x: x[1], reverse=True)
        J = [src_gpu for src_gpu, _ in tokens_to_i[:C]]
        
        # 如果找不到足够的GPU，跳过
        if len(J) == 0:
            H[i] = 0  # 标记为已处理
            continue
        
        # 对每个选中的GPU j，复制expert_i到GPU j
        for j in J:
            if j == i:
                continue
            
            # 检查GPU j的内存是否已满
            if Num[j] >= Emem:
                continue  # 跳过，尝试下一个GPU
            
            # 检查expert_i是否已经在GPU j上（避免重复）
            if P_work[expert_i, j]:
                continue
            
            # 复制expert_i到GPU j
            # 更新负载：GPU j接管这些token的计算
            tokens_saved = S[j, i] if j < S.shape[0] and i < S.shape[1] else 0
            H[j] = H[j] + tokens_saved
            H[i] = H[i] - tokens_saved
            
            # 更新放置矩阵
            P_work[expert_i, j] = True
            L_work.add(expert_i)
            Num[j] += 1
            
            # 如果GPU j的内存已满，停止在该GPU上复制
            if Num[j] >= Emem:
                continue
        
        # 评估修改后的放置方案
        T_work = _prophet_perf_model_time(H.copy(), P_work, num_expert, world_size, batch_size, seq_len)
        
        # 保留最佳方案
        if T_work < T_best:
            T_best = T_work
            P_best = P_work.copy()
            L_best = L_work.copy()
    
    return P_best, L_best


def prophet_policy(local_expert_count, global_expert_count, num_expert, world_size, device, to_rl_q=None, from_rl_q=None, all_gather_data=None, replica_map=None, layer_id=None, **kwargs):
    """
    Prophet策略函数：使用启发式贪心算法进行专家调度
    
    Args:
        local_expert_count: 本地expert count
        global_expert_count: 全局expert count
        num_expert: 每个GPU的expert数量
        world_size: GPU数量
        device: torch设备
        to_rl_q: RL队列（Prophet不使用，保持接口兼容）
        from_rl_q: RL队列（Prophet不使用，保持接口兼容）
        all_gather_data: 全局路由数据，形状 [num_expert * world_size, world_size]
        replica_map: Expert放置矩阵tensor，会被直接修改
        layer_id: layer索引（可选）
        **kwargs: 其他参数，包括batch_size和seq_len（可选）
    
    Returns:
        None（直接修改replica_map）
    """
    import torch.distributed as dist
    
    # 检查是否启用Prophet策略
    prophet_enabled = switch_from_env('FMOE_PROPHET_ENABLE', False)
    if not prophet_enabled:
        # 如果未启用，使用fast policy作为fallback
        if replica_map is not None:
            shadow_expert_list = fast_policy(local_expert_count, global_expert_count, num_expert, world_size, device, all_gather_data)
            for global_exp_idx, should_shadow in enumerate(shadow_expert_list):
                if should_shadow:
                    expert_rank = global_exp_idx // num_expert
                    rank_select = (expert_rank + 1) % world_size
                    if 0 <= global_exp_idx < replica_map.shape[0] and 0 <= rank_select < replica_map.shape[1]:
                        replica_map[global_exp_idx, rank_select] = True
        return
    
    # 如果replica_map为None，无法使用Prophet策略
    if replica_map is None:
        return
    
    # 确保replica_map是tensor且在正确的设备上
    if not isinstance(replica_map, torch.Tensor):
        return
    
    expected_shape = (world_size * num_expert, world_size)
    if replica_map.shape != expected_shape:
        if dist.is_initialized() and dist.get_rank() == 0:
            print(f"[Prophet Policy] Warning: replica_map shape不一致! 期望{expected_shape}, 实际{replica_map.shape}，重新创建", flush=True)
        replica_map = torch.zeros(expected_shape, dtype=torch.bool, device=device)
    
    if replica_map.device != device:
        replica_map = replica_map.to(device)
    
    # 获取Prophet算法参数
    Emem = int(os.environ.get('FMOE_PROPHET_EMEM', '8'))
    C = int(os.environ.get('FMOE_PROPHET_C', '2'))
    
    # 从kwargs或环境变量获取batch_size和seq_len
    batch_size = kwargs.get('batch_size', None)
    seq_len = kwargs.get('seq_len', None)
    if batch_size is None:
        try:
            batch_size = int(os.environ.get('FMOE_PROPHET_BATCH_SIZE', '32'))
        except:
            batch_size = None
    if seq_len is None:
        try:
            seq_len = int(os.environ.get('FMOE_PROPHET_SEQ_LEN', '128'))
        except:
            seq_len = None
    
    # 获取路由数据
    if all_gather_data is None:
        # 如果没有提供，使用本地数据
        local_data = local_expert_count.cpu().numpy()
        data = np.zeros((local_expert_count.shape[0], world_size), dtype=local_data.dtype)
        if dist.is_initialized():
            my_rank = dist.get_rank()
            data[:, my_rank] = local_data
        else:
            data[:, 0] = local_data
    else:
        data = all_gather_data
    
    # 计算S矩阵和H向量
    # data的形状是 [num_expert * world_size, world_size]
    # data[e, g] 表示expert e在GPU g上的token数量
    # 
    # S[j,i]: 从GPU j发送到GPU i的token数量（对于GPU i上的hot expert）
    # H[i]: GPU i的总负载（处理的token数量）
    
    S = np.zeros((world_size, world_size), dtype=np.float32)
    H = np.zeros(world_size, dtype=np.float32)
    
    for gpu_i in range(world_size):
        # 找到GPU i上的所有expert
        expert_start = gpu_i * num_expert
        expert_end = (gpu_i + 1) * num_expert
        
        # 计算GPU i的总负载（所有expert在GPU i上的token数之和）
        total_load = 0
        for expert_idx in range(expert_start, expert_end):
            if expert_idx < data.shape[0] and gpu_i < data.shape[1]:
                total_load += data[expert_idx, gpu_i]
        H[gpu_i] = total_load
        
        # 找到GPU i上的hot expert（负载最高的expert）
        hot_expert_idx = None
        max_expert_load = 0
        for expert_idx in range(expert_start, expert_end):
            if expert_idx < data.shape[0] and gpu_i < data.shape[1]:
                expert_load = data[expert_idx, gpu_i]
                if expert_load > max_expert_load:
                    max_expert_load = expert_load
                    hot_expert_idx = expert_idx
        
        # 如果找到了hot expert，计算从其他GPU发送到该expert的token数
        if hot_expert_idx is not None:
            for gpu_j in range(world_size):
                if gpu_j == gpu_i:
                    continue
                # S[j,i] = 从GPU j发送到GPU i的hot expert的token数
                # 这里简化：假设从GPU j发送到GPU i的token数等于GPU j上路由到该hot expert的token数
                # 实际应该根据路由数据更精确计算，但这里使用简化模型
                if hot_expert_idx < data.shape[0] and gpu_j < data.shape[1]:
                    # 简化：假设GPU j上的所有token都可能路由到hot_expert_idx
                    # 更精确的做法是跟踪实际的路由决策
                    S[gpu_j, gpu_i] = data[hot_expert_idx, gpu_j] if gpu_j < data.shape[1] else 0
    
    # 调用Prophet启发式调度算法
    P_best, L_best = _prophet_heuristic_schedule(
        S, H, Emem, C, num_expert, world_size, batch_size, seq_len
    )
    
    # 将结果写入replica_map
    # P_best的形状是 [world_size * num_expert, world_size]
    P_best_tensor = torch.from_numpy(P_best.astype(np.uint8)).to(device)
    replica_map.copy_(P_best_tensor.bool())
    
    # 同步replica_map（所有rank执行all_reduce）
    if dist.is_initialized():
        try:
            from ..functions import get_moe_group
            moe_group = get_moe_group()
            replica_map_device = replica_map.to(device)
            dist.all_reduce(replica_map_device, op=dist.ReduceOp.MAX, group=moe_group)
            if replica_map.device.type == 'cpu':
                replica_map.copy_(replica_map_device.cpu())
            else:
                replica_map.copy_(replica_map_device)
        except Exception as e:
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[Prophet Policy] Warning: all_reduce失败: {e}", flush=True)


def get_shadow_policy(d_model=None):
    if d_model is not None and 'FMOE_FASTER_GLBPLC_DMODEL' not in os.environ:
        os.environ['FMOE_FASTER_GLBPLC_DMODEL'] = str(d_model)
    if not switch_from_env('FMOE_FASTER_SHADOW_ENABLE'):
        return no_shadow_policy
    
    # 检查是否启用Prophet策略
    prophet_enabled = switch_from_env('FMOE_PROPHET_ENABLE', False)
    if prophet_enabled:
        # 返回prophet_policy，它已经兼容接口
        return prophet_policy
    
    # 否则使用RL策略或fast policy
    return global_policy
