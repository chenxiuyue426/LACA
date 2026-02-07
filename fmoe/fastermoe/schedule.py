r"""
FMoE core layer and nn modules to replace Megatron's native ones
"""
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import tree module (dm-tree package)
try:
    import tree
except ImportError:
    try:
        import dm_tree as tree
    except ImportError:
        raise ImportError("Please install dm-tree: pip install dm-tree")

from ..functions import prepare_forward, ensure_comm
from ..functions import MOEScatter, MOEGather
from ..functions import AllGather, Slice
from ..gates import NaiveGate

from .config import switch_from_env

# Lazy imports to avoid circular dependencies and ensure Megatron is initialized
# These will be imported when needed in __new__ and fmoefy functions


def mark_module_parallel_comm(module, comm):
    r"""
    Mark all parameters in `module` as doing data parallel in `comm`, where
    `comm` may be one of `'world', 'dp', 'none'`.
    """
    for p in module.parameters():
        setattr(p, "dp_comm", comm)


def _fmoe_general_global_forward(inp, gate, expert_fn, num_expert, world_size, 
                                  experts=None, stored_models=None, nccl_comm_group=None,
                                  lookup_com=None, shadow_expert=None, to_rl_q=None, 
                                  from_rl_q=None, layer_id=None, enable_pipeline=False, **kwargs):
    r"""
    A private function that performs the following steps to complete the MoE
    computation.
    * Count the number of tokens from each worker to each expert.
    * Send the features to their target position so that input features to each
    expert are contiguous in memory.
    * Perform the forward computation of the experts using `expert_fn`
    * Gather the output features of experts back, and reorder them as sentences.
    Intermediate results like expert counts are hidden from users by this
    function.
    
    This version supports RL optimization with additional parameters for replica management.
    """
    # CRITICAL: 在函数开头导入dist，避免后续使用时的UnboundLocalError
    import torch.distributed as dist
    
    (
        pos,
        local_expert_count,
        global_expert_count,
        fwd_expert_count,
        fwd_batch_size,
    ) = prepare_forward(gate, num_expert, world_size)
    
    # CRITICAL FIX: 验证local_expert_count和global_expert_count的shape，避免NCCL错误
    # 这些count用于MOEScatter/MOEGather的通信，必须确保在所有rank上一致
    if dist.is_initialized():
        expected_count_shape = (num_expert * world_size,)
        if local_expert_count.shape != expected_count_shape:
            current_rank = dist.get_rank()
            print(f"[FMoE Schedule] Rank {current_rank}: 错误: local_expert_count shape不一致! 期望{expected_count_shape}, 实际{local_expert_count.shape}", flush=True)
        if global_expert_count.shape != expected_count_shape:
            current_rank = dist.get_rank()
            print(f"[FMoE Schedule] Rank {current_rank}: 错误: global_expert_count shape不一致! 期望{expected_count_shape}, 实际{global_expert_count.shape}", flush=True)
    
    topk = 1
    if len(gate.shape) == 2:
        topk = gate.shape[1]
    
    # CRITICAL: 参考premoe的设计，使用tensor存储replica map，异步执行RL策略
    # 设计原理：
    # 1. 所有rank收集全局路由数据（通过all_gather，必须在所有rank上执行）
    # 2. 使用tensor存储replica map（类似premoe的next_prefetch_idx）
    # 3. 在CUDA stream中异步执行RL策略，不阻塞训练流程
    # 4. 策略函数直接修改tensor，不需要返回值
    # 5. 使用all_reduce同步replica map，而不是broadcast
    # Note: dist已经在函数开头导入，这里不需要再次导入
    
    # CRITICAL: 确保device变量在所有情况下都已定义
    if isinstance(inp, torch.Tensor):
        device = inp.device
    else:
        device = tree.flatten(inp)[0].device if hasattr(tree, 'flatten') else gate.device
    
    # 初始化replica_map tensor（如果为None）
    # replica_map形状: [world_size * num_expert, world_size]，表示每个expert在哪些rank上有副本
    # CRITICAL FIX: 确保所有rank的replica_map shape完全一致，避免NCCL "message truncated"错误
    expected_shape = (world_size * num_expert, world_size)
    
    if stored_models is None:
        if dist.is_initialized():
            stored_models = torch.zeros(expected_shape, dtype=torch.bool, device=device)
        else:
            stored_models = torch.zeros(expected_shape, dtype=torch.bool)
    elif isinstance(stored_models, list):
        # 兼容旧代码：将Python list转换为tensor
        stored_models_tensor = torch.zeros(expected_shape, dtype=torch.bool, device=device)
        for i, row in enumerate(stored_models):
            if i < expected_shape[0]:
                if isinstance(row, (list, tuple)):
                    for j, val in enumerate(row):
                        if j < expected_shape[1]:
                            stored_models_tensor[i, j] = bool(val)
                else:
                    # 如果row不是list，可能是单个值
                    if i < expected_shape[0] and 0 < expected_shape[1]:
                        stored_models_tensor[i, 0] = bool(row)
        stored_models = stored_models_tensor
    elif not isinstance(stored_models, torch.Tensor):
        # 如果不是tensor，重新初始化
        stored_models = torch.zeros(expected_shape, dtype=torch.bool, device=device)
    
    # CRITICAL FIX: 验证并修复shape不一致的问题
    if isinstance(stored_models, torch.Tensor):
        if stored_models.shape != expected_shape:
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[FMoE Schedule] Warning: stored_models shape不一致! 期望{expected_shape}, 实际{stored_models.shape}，重新创建", flush=True)
            # 重新创建正确shape的tensor
            stored_models = torch.zeros(expected_shape, dtype=torch.bool, device=device)
        
        # 确保stored_models在正确的设备上
        if stored_models.device != device:
            stored_models = stored_models.to(device)
        
        # 再次验证shape（在to(device)之后）
        if stored_models.shape != expected_shape:
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[FMoE Schedule] Error: stored_models shape在to(device)后不一致! 期望{expected_shape}, 实际{stored_models.shape}，强制重新创建", flush=True)
            stored_models = torch.zeros(expected_shape, dtype=torch.bool, device=device)
    
    # CRITICAL FIX: 在调用policy_fn之前，先确保所有rank都执行all_gather
    # 这样可以避免某个rank在policy_fn内部失败导致all_gather未执行
    # all_gather必须在所有rank上执行，否则会导致其他rank超时
    # CRITICAL: local_expert_count在prepare_forward中被转换为CPU，需要移回CUDA设备
    from ..functions import get_moe_group
    moe_group = get_moe_group()
    all_gather_data = None
    all_gather_success = False
    
    if dist.is_initialized():
        try:
            # 将local_expert_count移回CUDA设备（all_gather需要CUDA tensor）
            local_expert_count_cuda = local_expert_count.to(device)
            agecs = [torch.empty_like(local_expert_count_cuda) for _ in range(world_size)]
            work = dist.all_gather(agecs, local_expert_count_cuda, group=moe_group, async_op=True)
            timeout_seconds = 2.0  # 缩短超时时间到2秒，快速失败
            start_time = time.time()
            timed_out = False
            
            while not work.is_completed():
                if time.time() - start_time > timeout_seconds:
                    timed_out = True
                    break
                time.sleep(0.001)
            
            if not timed_out and work.is_completed():
                try:
                    work.wait()
                    all_local_expert_count = torch.stack(agecs)
                    all_gather_data = all_local_expert_count.T.cpu().numpy()
                    all_gather_success = True
                except Exception as e:
                    # 如果wait失败，使用本地数据
                    if dist.get_rank() == 0:
                        print(f"[FMoE Schedule] Warning: all_gather wait失败: {e}，使用本地数据", flush=True)
            else:
                # 超时，但继续执行，使用本地数据
                if dist.get_rank() == 0:
                    print(f"[FMoE Schedule] Warning: all_gather超时（>{timeout_seconds}秒），使用本地数据", flush=True)
        except Exception as e:
            # all_gather失败，但继续执行，使用本地数据
            if dist.get_rank() == 0:
                print(f"[FMoE Schedule] Warning: all_gather失败，使用本地数据: {e}", flush=True)
    
    # 如果all_gather失败，使用本地数据
    if not all_gather_success:
        local_data = local_expert_count.cpu().numpy()
        all_gather_data = np.zeros((local_expert_count.shape[0], world_size), dtype=local_data.dtype)
        if dist.is_initialized():
            my_rank = dist.get_rank()
            all_gather_data[:, my_rank] = local_data
        else:
            all_gather_data[:, 0] = local_data
    
    # CRITICAL FIX: 彻底解决卡住问题 - 不在CUDA stream中执行策略函数
    # premoe的策略函数是纯计算，执行很快，在CUDA stream中执行不会阻塞
    # 我们的策略函数涉及队列操作（CPU操作），在CUDA stream中执行可能导致同步问题
    # 解决方案：直接同步执行策略函数，确保所有rank都完成策略计算后才执行all_reduce
    try:
        from .shadow_policy import get_shadow_policy
        # 获取输入维度（支持单个tensor或tree结构）
        if isinstance(inp, torch.Tensor):
            d_model = inp.shape[-1]
        else:
            d_model = tree.flatten(inp)[0].shape[-1]
        policy_fn = get_shadow_policy(d_model=d_model)
        
        # CRITICAL: 直接同步执行策略函数，不在CUDA stream中执行
        # 这样可以确保所有rank都完成策略计算后才执行all_reduce，避免同步问题
        # 策略函数内部会执行all_reduce，all_reduce会等待所有rank到达
        # CRITICAL: 策略函数内部的所有操作都有超时保护，如果超时就使用fallback策略
        import time as time_module
        policy_start_time = time_module.time()
        
        try:
            # 策略函数直接修改stored_models tensor（新代码路径）
            # 如果replica_map为None，策略函数会返回旧格式的决策值（向后兼容）
            # 策略函数内部的所有all_reduce都有2秒超时保护，如果超时就使用本地值继续
            policy_result = policy_fn(
                local_expert_count, global_expert_count, num_expert, world_size, 
                device, to_rl_q, from_rl_q, all_gather_data, stored_models, layer_id=layer_id
            )
            # 如果返回了值（旧代码路径），忽略它（新代码路径返回None）
            policy_elapsed = time_module.time() - policy_start_time
            if policy_elapsed > 0.5 and dist.is_initialized() and dist.get_rank() == 0:
                print(f"[FMoE Schedule] Warning: RL策略执行耗时 {policy_elapsed:.3f}秒", flush=True)
        except Exception as e:
            # 如果策略函数失败，不影响训练流程
            policy_elapsed = time_module.time() - policy_start_time
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[FMoE Schedule] Warning: RL策略执行失败（耗时{policy_elapsed:.3f}秒），使用默认replica map: {e}", flush=True)
    except Exception as e:
        # 如果RL策略初始化失败，不影响训练流程
        if dist.is_initialized() and dist.get_rank() == 0:
            print(f"[FMoE Schedule] Warning: RL策略初始化失败，使用默认replica map: {e}", flush=True)
    
    # CRITICAL FIX: all_reduce现在在策略函数内部执行（参考premoe第248行）
    # 这样可以确保所有rank都执行完策略后才执行all_reduce，避免同步问题
    # 如果策略函数在CUDA stream中执行，all_reduce会在策略函数内部等待stream完成
    # 因此这里不需要再次执行all_reduce
    
    # 更新shadow_expert（基于stored_models tensor）
    if shadow_expert is None:
        shadow_expert = [False] * (num_expert * world_size)
    
    # 根据stored_models tensor更新shadow_expert
    for expert_idx in range(num_expert * world_size):
        if isinstance(stored_models, torch.Tensor):
            shadow_expert[expert_idx] = stored_models[expert_idx].any().item()
        else:
            shadow_expert[expert_idx] = any(stored_models[expert_idx] if isinstance(stored_models[expert_idx], (list, tuple)) else [stored_models[expert_idx]])

    # 记录时间用于 timebreakdown 输出
    t1 = time.time()  # scatter 开始
    
    # CRITICAL FIX: local_expert_count和global_expert_count在prepare_forward中被转换为CPU
    # 但MOEScatter/MOEGather的CUDA函数需要它们在CUDA设备上
    # 必须在scatter/gather之前将它们移回CUDA设备，否则会导致NCCL通信大小计算错误
    # 获取输入tensor的设备（支持单个tensor或tree结构）
    if isinstance(inp, torch.Tensor):
        input_device = inp.device
    else:
        input_device = tree.flatten(inp)[0].device
    local_expert_count_cuda = local_expert_count.to(input_device)
    global_expert_count_cuda = global_expert_count.to(input_device)
    
    # DEBUG: 添加日志确认scatter开始
    import random
    debug_print = False
    if dist.is_initialized():
        current_rank = dist.get_rank()
        debug_print = (random.random() < 0.01)  # 1%概率打印
        if debug_print:
            print(f"[FMoE Schedule] Rank {current_rank}: 准备执行scatter", flush=True)
    
    def scatter_func(tensor):
        return MOEScatter.apply(
            tensor,
            torch.div(pos, topk, rounding_mode='floor'),
            local_expert_count_cuda,
            global_expert_count_cuda,
            fwd_batch_size,
            world_size,
        )

    x = tree.map_structure(scatter_func, inp)
    t2 = time.time()  # scatter 结束，computation 开始
    
    # DEBUG: 确认scatter完成
    if debug_print and dist.is_initialized():
        print(f"[FMoE Schedule] Rank {dist.get_rank()}: scatter完成，开始expert计算", flush=True)
    
    # DEBUG: 确认scatter完成
    if dist.is_initialized():
        current_rank = dist.get_rank()
        if random.random() < 0.01:  # 1%概率打印
            print(f"[FMoE Schedule] Rank {current_rank}: scatter完成，开始expert计算", flush=True)

    # Handle expert_fn_single which requires idx parameter
    # expert_fn_single has signature: (inp, fwd_expert_count, idx)
    # We need to check if expert_fn is expert_fn_single and handle it differently
    import inspect
    try:
        sig = inspect.signature(expert_fn)
        param_count = len(sig.parameters)
        # expert_fn_single has 3 parameters (including self if it's a method)
        # expert_fn has 2 parameters (including self if it's a method)
        # We check by looking at the function name or parameter count
        is_expert_fn_single = ('expert_fn_single' in str(expert_fn) or 
                               (param_count >= 3 and 'idx' in str(sig.parameters)))
        
        if is_expert_fn_single:
            # Wrap expert_fn_single to handle all experts in a loop
            if isinstance(fwd_expert_count, torch.Tensor):
                fwd_expert_count_cpu = fwd_expert_count.cpu().numpy()
            else:
                fwd_expert_count_cpu = fwd_expert_count
            outputs = []
            base_idx = 0
            for i in range(num_expert):
                batch_size = int(fwd_expert_count_cpu[i])
                if batch_size > 0:
                    # Extract input slice for this expert
                    if isinstance(x, torch.Tensor):
                        inp_slice = x[base_idx : base_idx + batch_size]
                    else:
                        inp_slice = tree.map_structure(lambda t: t[base_idx : base_idx + batch_size], x)
                    # Call expert_fn_single with idx parameter
                    expert_output = expert_fn(inp_slice, torch.tensor([fwd_expert_count[i]], dtype=torch.long, device=fwd_expert_count.device if isinstance(fwd_expert_count, torch.Tensor) else None), i)
                    outputs.append(expert_output)
                base_idx += batch_size
            # Concatenate outputs
            if len(outputs) > 0:
                if isinstance(outputs[0], torch.Tensor):
                    x = torch.cat(outputs, dim=0)
                else:
                    x = tree.map_structure(lambda *args: torch.cat(args, dim=0), *outputs)
            else:
                # No experts to process, return empty tensor matching input shape
                x = tree.map_structure(lambda t: torch.empty(0, *t.shape[1:], dtype=t.dtype, device=t.device), inp)
        else:
            # Regular expert_fn with 2 parameters
            x = expert_fn(x, fwd_expert_count)
    except Exception:
        # Fallback: assume it's a regular expert_fn
        x = expert_fn(x, fwd_expert_count)
    
    t3 = time.time()  # computation 结束，gather 开始
    
    # DEBUG: 确认computation完成
    if debug_print and dist.is_initialized():
        print(f"[FMoE Schedule] Rank {dist.get_rank()}: expert计算完成，准备执行gather", flush=True)

    out_batch_size = tree.flatten(inp)[0].shape[0]
    if len(gate.shape) == 2:
        out_batch_size *= gate.shape[1]

    def gather_func(tensor):
        return MOEGather.apply(
            tensor,
            pos,
            local_expert_count_cuda,
            global_expert_count_cuda,
            out_batch_size,
            world_size,
        )

    outp = tree.map_structure(gather_func, x)
    t4 = time.time()  # gather 结束
    
    # DEBUG: 确认gather完成（使用确定性日志而非随机采样，便于排查死锁）
    if dist.is_initialized():
        try:
            current_rank = dist.get_rank()
        except Exception:
            current_rank = -1
        print(f"[FMoE Schedule] Rank {current_rank}: gather完成，MoE forward完成 (layer_id={layer_id})", flush=True)
    
    # 计算时间分解：all_to_all_time = scatter + gather, computation_time = expert forward
    all_to_all_time = (t2 - t1) + (t4 - t3)  # scatter + gather 时间（秒）
    computation_time = t3 - t2  # expert computation 时间（秒）
    
    # 将时间信息存储在线程局部存储中，供 layer forward 使用
    import threading
    if not hasattr(threading.current_thread(), '_fmoe_timing'):
        threading.current_thread()._fmoe_timing = []
    threading.current_thread()._fmoe_timing.append((all_to_all_time, computation_time))
    
    # Return 5 values as expected by layers.py:
    # (fwd, stored_models, nccl_comm_group, lookup_com, shadow_expert)
    return outp, stored_models, nccl_comm_group, lookup_com, shadow_expert


fmoe_faster_schedule = False
if switch_from_env('FMOE_FASTER_SCHEDULE_ENABLE', False):
    fmoe_faster_schedule = True


class FMoE(nn.Module):
    r"""
    A general moe implementation that supports an arbitrary module as the
    expert.
    * `num_expert` stands for the number of experts on **each** worker.
    * `world_size` stands for the total number of workers that contains
    different experts.
    * `slice_group` can be a torch's communication group, indicating that
    specific model parallel is applied across the group, and workers in the
    group hold the same copy of input feature, and requires the same copy of
    the output. For each worker, FMoE only computes the output of a certain
    slice of the input batch, and will all-gather the outputs after
    computation.
    * `mp_group` is a deprecated alias of `slice_group`
    * `moe_group` stands for the group of process that performs expert
    parallelism. The default value `None` means all processes. See the
    parallelism document for more details of the groups.
    * `top_k` stands for the number of experts each token is going to.
    * `gate` is a gate class which can found in `fmoe.gates`.
    * `expert` can be specified as a module class, it is used to generate
    `num_expert` expert modules.
    * `gate_bias` is only valid for naive_gate and its subclasses, it means
    whether to add bias to the gate module.
    """

    def __init__(
        self,
        num_expert=32,
        d_model=1024,
        world_size=1,
        mp_group=None,  # being deprecated
        slice_group=None,
        moe_group=None,
        top_k=2,
        gate=NaiveGate,
        expert=None,
        gate_hook=None,
        mask=None,
        mask_dict=None,
        gate_bias=True,
    ):
        super().__init__()
        self.num_expert = num_expert
        self.d_model = d_model
        self.world_size = world_size

        self.slice_group = slice_group
        if mp_group is not None:
            print("[Warning] mp_group is being deprecated")
            self.slice_group = mp_group
        if self.slice_group is None:
            self.slice_size = 1
            self.slice_rank = 0
        else:
            self.slice_size = self.slice_group.size()
            self.slice_rank = self.slice_group.rank()

        self.top_k = top_k
        if type(expert) is list:
            self.experts = nn.ModuleList([e(d_model) for e in expert])
            self.experts_fused = False
            self.num_expert = num_expert = len(expert)
        elif expert is not None:
            self.experts = nn.ModuleList([expert(d_model) for _ in range(num_expert)])
            self.experts_fused = False
        else:
            self.experts_fused = True

        if issubclass(gate, NaiveGate):
            self.gate = gate(d_model, num_expert, world_size, top_k, gate_bias=gate_bias)
        else:
            self.gate = gate(d_model, num_expert, world_size, top_k)
        self.gate_hook = gate_hook
        self.mask = mask
        self.mask_dict = mask_dict
        self.moe_group = moe_group

    def expert_fn(self, inp, fwd_expert_count):
        r"""
        The default expert function which either calls the experts as a whole
        or as separate experts.
        """
        if self.experts_fused:
            return self.experts(inp, fwd_expert_count)
        if isinstance(fwd_expert_count, torch.Tensor):
            fwd_expert_count_cpu = fwd_expert_count.cpu().numpy()
        outputs = []
        base_idx = 0
        for i in range(self.num_expert):
            batch_size = fwd_expert_count_cpu[i]
            inp_slice = inp[base_idx : base_idx + batch_size]
            outputs.append(self.experts[i](inp_slice, torch.tensor([fwd_expert_count[i]])))
            base_idx += batch_size
        return torch.cat(outputs, dim=0)

    def expert_fn_single(self, inp, fwd_expert_count, idx):
        r"""
        forward single expert for smart scheduling.
        """
        assert not self.experts_fused, "should not use fused experts"
        output = self.experts[idx](inp, fwd_expert_count)
        return output

    def mark_parallel_comm(self, expert_dp_comm="none"):
        r"""
        Automatically mark the data parallel comms of the parameters within the
        module. This can be typically called at the end of the __init__ function
        in child classes.
        """
        if self.experts is not None:
            comm = expert_dp_comm
            if isinstance(self.experts, list):
                for e in self.experts:
                    mark_module_parallel_comm(e, comm)
            else:
                mark_module_parallel_comm(self.experts, comm)
        mark_module_parallel_comm(self.gate, "gate")

    def forward(self, moe_inp):
        r"""
        The FMoE module first computes gate output, and then conduct MoE forward
        according to the gate.  The score of the selected gate given by the
        expert is multiplied to the experts' output tensors as a weight.
        """

        moe_inp_batch_size = tree.flatten(
            tree.map_structure(lambda tensor: tensor.shape[0], moe_inp)
        )
        assert all(
            [batch_size == moe_inp_batch_size[0] for batch_size in moe_inp_batch_size]
        ), "MoE inputs must have the same batch size"

        if self.world_size > 1:

            def ensure_comm_func(tensor):
                ensure_comm(tensor, self.moe_group)

            tree.map_structure(ensure_comm_func, moe_inp)
        if self.slice_size > 1:

            def slice_func(tensor):
                return Slice.apply(
                    tensor, self.slice_rank, self.slice_size, self.slice_group
                )

            moe_inp = tree.map_structure(slice_func, moe_inp)

        gate_top_k_idx, gate_score = self.gate(moe_inp)

        if self.gate_hook is not None:
            self.gate_hook(gate_top_k_idx, gate_score, None)

        # delete masked tensors
        if self.mask is not None and self.mask_dict is not None:
            # TODO: to fix
            def delete_mask_func(tensor):
                # to: (BxL') x d_model
                tensor = tensor[mask == 0, :]
                return tensor

            mask = self.mask.view(-1)
            moe_inp = tree.map_structure(delete_mask_func, moe_inp)
            gate_top_k_idx = gate_top_k_idx[mask == 0, :]

        # For schedule.py's FMoE class, we only need the output (first return value)
        # The other return values are for layers.py's FMoE class with RL optimization
        fwd = _fmoe_general_global_forward(
            moe_inp, gate_top_k_idx, self.expert_fn_single if fmoe_faster_schedule else self.expert_fn,
            self.num_expert, self.world_size,
            experts=self.experts
        )
        # Extract only the first return value (output) for schedule.py's FMoE class
        if isinstance(fwd, tuple):
            fwd = fwd[0]

        # recover deleted tensors
        if self.mask is not None and self.mask_dict is not None:

            def recover_func(tensor):
                # to: (BxL') x top_k x dim
                dim = tensor.shape[-1]
                tensor = tensor.view(-1, self.top_k, dim)
                # to: (BxL) x top_k x d_model
                x = torch.zeros(
                    mask.shape[0],
                    self.top_k,
                    dim,
                    device=tensor.device,
                    dtype=tensor.dtype,
                )
                # recover
                x[mask == 0] = tensor
                for k, v in self.mask_dict.items():
                    x[mask == k] = v
                return x

            moe_outp = tree.map_structure(recover_func, fwd)
        else:

            def view_func(tensor):
                dim = tensor.shape[-1]
                tensor = tensor.view(-1, self.top_k, dim)
                return tensor

            moe_outp = tree.map_structure(view_func, fwd)

        gate_score = gate_score.view(-1, 1, self.top_k)

        def bmm_func(tensor):
            dim = tensor.shape[-1]
            tensor = torch.bmm(gate_score, tensor).reshape(-1, dim)
            return tensor

        moe_outp = tree.map_structure(bmm_func, moe_outp)

        if self.slice_size > 1:

            def all_gather_func(tensor):
                return AllGather.apply(
                    tensor, self.slice_rank, self.slice_size, self.slice_group
                )

            moe_outp = tree.map_structure(all_gather_func, moe_outp)

        moe_outp_batch_size = tree.flatten(
            tree.map_structure(lambda tensor: tensor.shape[0], moe_outp)
        )
        assert all(
            [batch_size == moe_outp_batch_size[0] for batch_size in moe_outp_batch_size]
        ), "MoE outputs must have the same batch size"
        return moe_outp


class _FakeMegatronMLP(nn.Module):
    r"""
    A fake mlp without model parallelism for correctness testing
    """

    def __init__(self, args, _):
        super().__init__()
        self.fc1 = nn.Linear(args.hidden_size, args.hidden_hidden_size)
        self.fc2 = nn.Linear(args.hidden_hidden_size, args.hidden_size)

    def forward(self, x):
        r"""
        Directly use GeLU
        """
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x, torch.zeros_like(x)


def _megatron_init_method(self, rng, sigma):
    r"""
    Init method based on N(0, sigma).
    Copied from Megatron-LM
    """
    device = self.weight.device
    dtype = self.weight.dtype
    weight = rng.normal(loc=0.0, scale=sigma, size=tuple(self.weight.size()))
    self.weight.data = torch.from_numpy(weight).to(dtype=dtype, device=device)

    if self.bias is not None:
        # Always initialize bias to zero.
        with torch.no_grad():
            self.bias.zero_()


def _random_init_weight(self, rng):
    r"""
    Copied from torch.nn.init.kaiming_uniform_
    """
    fan = nn.init._calculate_correct_fan(self.weight[0], "fan_in")
    gain = nn.init.calculate_gain("leaky_relu", math.sqrt(5))
    std = gain / math.sqrt(fan)
    bound = math.sqrt(3.0) * std
    device = self.weight.device
    dtype = self.weight.dtype
    weight = rng.uniform(-bound, bound, size=tuple(self.weight.size()))
    self.weight.data = torch.from_numpy(weight).to(dtype=dtype, device=device)

    if self.bias is not None:
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight[0])
        bound = 1 / math.sqrt(fan_in)
        bias = rng.uniform(-bound, bound, size=tuple(self.bias.size()))
        self.bias.data = torch.from_numpy(bias).to(dtype=dtype, device=device)


class MegatronMLP:
    r"""
    Make the FMoETransformerMLP layer that distributes experts across
    communication group `group` to replace the original MLP layer in Megatron.
    """
    
    def __new__(cls, args, layer_idx, gate=None, moe_layer=None):
        # Lazy import to avoid circular dependency
        from fmoe.transformer import FMoETransformerMLP
        
        # Create a new class that inherits from FMoETransformerMLP
        class _MegatronMLP(FMoETransformerMLP):
            def __init__(self, args, layer_idx, gate=None, moe_layer=None):
                if not args.distributed_experts:
                    world_size = 1
                    moe_group = None
                else:
                    world_size = args.data_parallel_size
                    from megatron.mpu import get_data_parallel_group
                    moe_group = get_data_parallel_group()

                if not args.balance_strategy or args.balance_strategy == "naive":
                    from fmoe.gates import NaiveGate
                    gate = NaiveGate
                elif args.balance_strategy == "noisy":
                    from fmoe.gates import NoisyGate
                    gate = NoisyGate
                elif args.balance_strategy == "gshard":
                    from fmoe.gates import GShardGate
                    gate = GShardGate
                elif args.balance_strategy == "switch":
                    from fmoe.gates import SwitchGate
                    gate = SwitchGate
                elif args.balance_strategy == "swipe":
                    from fmoe.gates import SwipeGate
                    gate = SwipeGate
                elif args.balance_strategy == "faster":
                    from fmoe.gates import FasterGate
                    gate = FasterGate
                elif gate is None:
                    assert False, "Undefined balance strategy {}" % (args.balance_strategy)

                # Lazy import to avoid circular dependency
                from fmoe.megatron.balance import generate_megatron_gate_hook
                
                super().__init__(
                    args.fmoe_num_experts,
                    top_k=args.top_k,
                    d_model=args.hidden_size,
                    d_hidden=args.hidden_hidden_size,
                    world_size=world_size,
                    moe_group=moe_group,
                    expert_dp_comm="none" if args.distributed_experts else "dp",
                    gate_hook=generate_megatron_gate_hook(
                        layer_idx, args.fmoe_num_experts * world_size
                    ),
                    gate=gate
                )
                self.hidden_size = args.hidden_size
                self.moe_layer = moe_layer  # Store moe_layer as instance variable if needed
                if args.distributed_experts:
                    self.rank = args.rank
                else:
                    self.rank = 0
                self.sigma = args.init_method_std
                self.num_layers = args.num_layers
                self.reset_parameters()

            def reset_parameters(self):
                r"""
                Initialize the weight as linear layers.
                As megatron is using fixed random seed for some nasty stuff, an
                additional numpy rng is used.
                """
                rng = np.random.default_rng(np.random.randint(2048) + self.rank)
                
                if type(self.experts) is nn.ModuleList:
                    for expert in self.experts:
                        _megatron_init_method(expert.htoh4, rng, self.sigma)
                else:
                    _megatron_init_method(self.experts.htoh4, rng, self.sigma)
                
                std = self.sigma / math.sqrt(2.0 * self.num_layers)
                
                if type(self.experts) is nn.ModuleList:
                    for expert in self.experts:
                        _megatron_init_method(expert.h4toh, rng, std)
                else:
                    _megatron_init_method(self.experts.h4toh, rng, std)
            
            def forward(self, inp):
                from megatron import mpu
                x = super().forward(inp)
                x = mpu.reduce_from_tensor_model_parallel_region(x)
                # ParallelTransformerLayer expects (mlp_output, mlp_bias) from self.mlp
                # Return output with a zero bias tensor matching the output shape
                # Balance loss is computed by the gate and handled in forward_step_func, not here
                return x, torch.zeros_like(x)
        
        return _MegatronMLP(args, layer_idx, gate, moe_layer)


def fmoefy(
    model,
    fmoe_num_experts=None,
    distributed_experts=True,
    hidden_hidden_size=None,
    top_k=None,
    gate=None,
    megatron_version=None,
    moe_blocks=None
):
    r"""
    Replace MLP layers in a transformer-based model in Megatron by MoE.
    * `model` should be a standard Megatron model that has
    `model.language_model.transformer.layers` as transformer layers, which is an
    array of transformer blocks that contain an `mlp` member.
    * `distributed_expert` is set to True if different experts are located in
    different workers. Otherwise, the experts on the workers are identical, and
    they are trained in data-parallel mode. This can be useful when testing on
    small models that do not require high training throughput or large parameter
    capacity.
    """
    from megatron import get_args
    args = get_args()

    # Set distributed_experts to None to use default setting in args
    if distributed_experts is not None:
        args.distributed_experts = distributed_experts

    if fmoe_num_experts is not None:
        args.fmoe_num_experts = fmoe_num_experts
    assert (
        "fmoe_num_experts" in args
    ), "fmoe_num_experts should be specified in arguments or fmoefy function"

    if top_k is not None:
        args.top_k = top_k
    elif not hasattr(args, "top_k"):
        args.top_k = 2

    args.hidden_hidden_size = hidden_hidden_size

    if megatron_version == "v2.2":
        for idx, l in enumerate(model.language_model.transformer.layers):
            l.mlp = MegatronMLP(args, idx, gate=gate)
        # initialize gate hook
        num_layers = len(model.language_model.transformer.layers)
    elif megatron_version in ["v2.5", "v3.0.2"]:
        # If moe_blocks is None, replace all layers (consistent with MegaBlocks/Tutel)
        moe_blocks_to_use = moe_blocks
        if moe_blocks_to_use is None:
            moe_blocks_to_use = set(range(len(model.language_model.encoder.layers)))
        for idx, l in enumerate(model.language_model.encoder.layers):
            if idx in moe_blocks_to_use:
                l.mlp = MegatronMLP(args, idx, gate=gate, moe_layer=idx)
        if hasattr(model.language_model, "decoder") and model.language_model.decoder is not None:
            for idx, l in enumerate(model.language_model.decoder.layers):
                l.mlp = MegatronMLP(args, idx, gate=gate, moe_layer=idx)

        # initialize gate hook
        num_layers = len(model.language_model.encoder.layers)
        if hasattr(model.language_model, "decoder") and model.language_model.decoder is not None:
            num_layers += len(model.language_model.decoder.layers)
    else:
        # print(model.language_model)
        assert False, f"megatron_version {megatron_version} not known."

    # Lazy import to avoid circular dependency
    from fmoe.megatron.balance import reset_gate_hook
    reset_gate_hook(num_layers)
    return model
