import os
import torch
import torch.distributed as dist
from pathlib import Path
import json
import hashlib
import time
import queue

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


def global_policy(local_expert_count, global_expert_count, num_expert, world_size,device,to_rl_q=None, from_rl_q=None):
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
    
    bw_net = float_from_env('FMOE_FASTER_GLBPLC_NETBW', 10.3769e9  / 4)
    bw_mm = float_from_env('FMOE_FASTER_GLBPLC_GPUTP', 46.98e12)
    alpha = float_from_env('FMOE_FASTER_GLBPLC_ALPHA', 2)
    d_model = float_from_env('FMOE_FASTER_GLBPLC_DMODEL', 1024)
    moe_group = get_moe_group()
    local_expert_count = local_expert_count.to(device)
    global_expert_count = global_expert_count.to(device)
    agecs = [torch.empty_like(local_expert_count) for _ in range(world_size)]
    dist.all_gather(agecs, local_expert_count, group=moe_group)
    all_local_expert_count = torch.stack(agecs)
    data = all_local_expert_count.T.cpu().numpy()  # Shape: [num_experts, num_gpus]
    
    # ===== 路由数据收集逻辑 =====
    # 检查是否启用数据收集（通过环境变量 FMOE_COLLECT_ROUTING_DATA 控制）
    if not _routing_data_collection_enabled:
        # 只在第一次调用时初始化
        _routing_data_collection_enabled = switch_from_env('FMOE_COLLECT_ROUTING_DATA', default=False)
        if _routing_data_collection_enabled:
            # 初始化保存路径
            # 默认路径：fastmoe/gates_data/{model_name}/routing_data.npy
            # 可以通过环境变量 FMOE_ROUTING_DATA_PATH 自定义
            default_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "gates_data", "bert_fastmoe_rlopt", "routing_data.npy"
            )
            _routing_data_save_path = os.environ.get('FMOE_ROUTING_DATA_PATH', default_path)
            _routing_data_metadata_path = _routing_data_save_path.rsplit('.', 1)[0] + '.metadata.json'
            if '.' not in os.path.basename(_routing_data_save_path):
                _routing_data_metadata_path = _routing_data_save_path + '.metadata.json'
            
            # 确保目录存在
            os.makedirs(os.path.dirname(_routing_data_save_path), exist_ok=True)
            
            # 保存配置参数用于验证
            # 注意：data的形状是 [num_expert * world_size, world_size]
            # 因为 local_expert_count 的形状是 [num_expert * world_size]（全局expert数量）
            # 所以这里应该使用全局expert数量，而不是每个GPU的expert数量
            _routing_data_num_experts = num_expert * world_size
            _routing_data_world_size = world_size
            
            # 尝试从检查点恢复
            try:
                if dist.get_rank() == 0:
                    if _load_checkpoint_metadata():
                        print(f"[路由数据收集] 从检查点恢复: 已有 {len(_routing_data_trajectory_ids)} 个轨迹")
                    else:
                        print(f"[路由数据收集] 开始新的数据收集会话")
            except:
                pass
    
    # 如果启用了数据收集，且未达到最大轨迹数，则收集数据
    if _routing_data_collection_enabled and len(_routing_data_trajectory_ids) < _routing_data_max_trajectories:
        try:
            # 只在rank 0收集数据（避免重复）
            if dist.get_rank() == 0:
                # 验证数据有效性
                routing_step = data.astype(np.int32).copy()
                is_valid, msg = _validate_routing_data(routing_step, _routing_data_num_experts, _routing_data_world_size)
                
                if not is_valid:
                    print(f"[路由数据收集] 警告: 数据验证失败: {msg}，跳过此步")
                else:
                    # 数据验证通过，添加到缓冲区
                    _routing_data_buffer.append(routing_step)
                    
                    # 收集系统状态信息
                    system_state = _collect_system_state(device, _routing_data_world_size)
                    _routing_data_system_state_buffer.append(system_state)
                    
                    _routing_data_step_count += 1
                    
                    # 检查是否完成一个轨迹
                    if _routing_data_step_count >= _routing_data_trajectory_length:
                        try:
                            # 将缓冲区转换为轨迹数组: [train_step, n_e, n_g]
                            trajectory = np.stack(_routing_data_buffer, axis=0)  # Shape: [train_step, n_e, n_g]
                            
                            # 流式保存：立即保存到文件，释放内存（包含系统状态）
                            trajectory_id = _routing_data_trajectory_id_counter
                            success, result = _save_trajectory_streaming(
                                trajectory, trajectory_id, _routing_data_num_experts, _routing_data_world_size,
                                system_states=_routing_data_system_state_buffer
                            )
                            
                            if success:
                                _routing_data_trajectory_ids.append(trajectory_id)
                                _routing_data_trajectory_id_counter += 1
                                
                                # 清空缓冲区（释放内存）
                                _routing_data_buffer = []
                                _routing_data_system_state_buffer = []
                                _routing_data_step_count = 0
                                
                                # 定期保存元数据（用于错误恢复）
                                current_time = time.time()
                                if (_routing_data_last_checkpoint_time is None or 
                                    current_time - _routing_data_last_checkpoint_time > 60):  # 每60秒保存一次检查点
                                    _save_checkpoint_metadata()
                                    _routing_data_last_checkpoint_time = current_time
                                
                                # 批量更新元数据（每100个轨迹）
                                if len(_routing_data_trajectory_ids) % _routing_data_save_interval == 0:
                                    _save_checkpoint_metadata()
                                    print(f"[路由数据收集] 已保存 {len(_routing_data_trajectory_ids)} 个轨迹")
                                
                                # 如果达到最大轨迹数，停止收集
                                if len(_routing_data_trajectory_ids) >= _routing_data_max_trajectories:
                                    _save_checkpoint_metadata()
                                    print(f"[路由数据收集] 已完成 {len(_routing_data_trajectory_ids)} 个轨迹的收集，停止收集")
                            else:
                                print(f"[路由数据收集] 错误: 保存轨迹失败: {result}")
                                # 保存失败时不增加计数器，保留缓冲区以便重试
                        except Exception as e:
                            print(f"[路由数据收集] 错误: 处理轨迹时出错: {e}")
                            import traceback
                            traceback.print_exc()
                            # 清空缓冲区，避免损坏的数据累积
                            _routing_data_buffer = []
                            _routing_data_system_state_buffer = []
                            _routing_data_step_count = 0
        except Exception as e:
            # 数据收集失败不应影响训练，只打印警告
            try:
                if dist.get_rank() == 0:
                    print(f"[路由数据收集] 警告: 数据收集失败: {e}")
                    import traceback
                    traceback.print_exc()
            except:
                pass
    # ===== 路由数据收集逻辑结束 =====
    
    # Check if RL queues are available
    if to_rl_q is None or from_rl_q is None:
        # Fallback: use faster shadow policy if RL queues are not available
        # This allows data collection without RL worker
        # Use fast_policy to compute which experts should be shadowed
        shadow_expert_list = fast_policy(local_expert_count, global_expert_count, num_expert, world_size, device)
        # fast_policy returns a list of booleans indicating which experts should be shadowed
        # We need to convert this to (expert_select, rank_select, if_stored) format
        # For simplicity, we select the first expert that should be shadowed and create shadow on a different rank
        # Note: This is a simplified implementation. In practice, the schedule.py will handle
        # the actual shadow creation/deletion based on the current state
        for global_exp_idx, should_shadow in enumerate(shadow_expert_list):
            if should_shadow:
                expert_select = global_exp_idx
                expert_rank = global_exp_idx // num_expert
                # Select a different rank to create shadow (round-robin)
                rank_select = (expert_rank + 1) % world_size
                if_stored = 1  # Create shadow
                return expert_select, rank_select, if_stored
        # No shadow needed, return no-op
        return 0, 0, 0
    
    # Use put_nowait to avoid blocking if queue is full
    try:
        to_rl_q.put_nowait(data)
    except queue.Full:
        # Queue is full, skip this request and return fallback
        # This prevents blocking the main training process
        return 0, 0, 0
    except AttributeError:
        # Queue object doesn't have put_nowait (shouldn't happen, but handle gracefully)
        try:
            to_rl_q.put(data, block=False)
        except:
            return 0, 0, 0
    except Exception as e:
        # Handle other exceptions gracefully
        return 0, 0, 0
    
    # Try to get result with timeout (non-blocking or short timeout)
    result = None
    # Import configs here to avoid circular import issues
    try:
        from fmoe.Params import configs
        timeout = getattr(configs, 'rl_request_timeout', 0.01)  # Very short timeout for training
    except ImportError:
        # Fallback if configs not available
        timeout = 0.01
    
    try:
        # Try non-blocking first
        result = from_rl_q.get_nowait()
    except queue.Empty:
        # Queue is empty, try with short timeout as fallback
        try:
            result = from_rl_q.get(timeout=timeout)
        except queue.Empty:
            # Still empty after timeout, return fallback
            result = None
    except AttributeError:
        # Queue object doesn't have get_nowait, use get with timeout
        try:
            result = from_rl_q.get(timeout=timeout)
        except queue.Empty:
            result = None
    except Exception as e:
        # Handle other exceptions gracefully
        result = None
    
    if result is None:
        # Fallback: return default values if no result available
        # This ensures training continues even if RL worker is slow or unavailable
        return 0, 0, 0
    
    # print("result:", result)
    return result[0], result[1] % world_size, result[1] // world_size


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


def fast_policy(local_expert_count, _gec, num_expert, world_size, device):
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
    agecs = [torch.empty_like(local_expert_count) for _ in range(world_size)]
    dist.all_gather(agecs, local_expert_count, group=moe_group)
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


def get_shadow_policy(d_model=None):
    if d_model is not None and 'FMOE_FASTER_GLBPLC_DMODEL' not in os.environ:
        os.environ['FMOE_FASTER_GLBPLC_DMODEL'] = str(d_model)
    if not switch_from_env('FMOE_FASTER_SHADOW_ENABLE'):
        return no_shadow_policy
    return global_policy
