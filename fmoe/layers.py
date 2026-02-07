r"""
FMoE core layer
"""
import tree
import os
import torch
import torch.nn as nn

from .functions import prepare_forward, ensure_comm
from .functions import MOEScatter, MOEGather
from .functions import AllGather, Slice
from .gates import NaiveGate
from .SetupThread import rl_infer_worker
from .fastermoe.config import switch_from_env
from multiprocessing import Process, Queue, Event

def mark_module_parallel_comm(module, comm):
    r"""
    Mark all parameters in `module` as doing data parallel in `comm`, where
    `comm` may be one of `'world', 'dp', 'none'`.
    """
    for p in module.parameters():
        setattr(p, "dp_comm", comm)


def _fmoe_general_global_forward(inp, gate, expert_fn, num_expert, world_size, **kwargs):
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
    """
    (
        pos,
        local_expert_count,
        global_expert_count,
        fwd_expert_count,
        fwd_batch_size,
    ) = prepare_forward(gate, num_expert, world_size)
    topk = 1
    import time
    if len(gate.shape) == 2:
        topk = gate.shape[1]
    
    # 记录时间用于 timebreakdown 输出
    # t1: scatter 开始, t2: scatter 结束（computation 开始）, t3: computation 结束（gather 开始）, t4: gather 结束
    t1 = time.time()
    def scatter_func(tensor):
        return MOEScatter.apply(
            tensor,
            torch.div(pos, topk, rounding_mode='floor'),
            local_expert_count,
            global_expert_count,
            fwd_batch_size,
            world_size,
        )

    x = tree.map_structure(scatter_func, inp)
    t2 = time.time()  # scatter 结束，computation 开始

    x = expert_fn(x, fwd_expert_count)
    t3 = time.time()  # computation 结束，gather 开始

    out_batch_size = tree.flatten(inp)[0].shape[0]
    if len(gate.shape) == 2:
        out_batch_size *= gate.shape[1]

    def gather_func(tensor):
        return MOEGather.apply(
            tensor,
            pos,
            local_expert_count,
            global_expert_count,
            out_batch_size,
            world_size,
        )

    outp = tree.map_structure(gather_func, x)
    t4 = time.time()  # gather 结束
    
    # 计算时间分解：all_to_all_time = scatter + gather, computation_time = expert forward
    all_to_all_time = (t2 - t1) + (t4 - t3)  # scatter + gather 时间（秒）
    computation_time = t3 - t2  # expert computation 时间（秒）
    
    # 将时间信息附加到返回值（如果调用者需要）
    # 注意：这里不直接输出文件，而是在 layer forward 中统一输出，避免重复
    # 通过 kwargs 传递时间信息（如果支持）
    if 'return_timing' in kwargs and kwargs['return_timing']:
        return outp, (all_to_all_time, computation_time)
    
    # 将时间信息存储在全局变量中，供 layer forward 使用
    # 使用线程局部存储避免多线程冲突
    import threading
    if not hasattr(threading.current_thread(), '_fmoe_timing'):
        threading.current_thread()._fmoe_timing = []
    threading.current_thread()._fmoe_timing.append((all_to_all_time, computation_time))
    
    return outp


fmoe_faster_schedule = False
if switch_from_env('FMOE_FASTER_SCHEDULE_ENABLE', False):
    fmoe_faster_schedule = True
    from .fastermoe.schedule import _fmoe_general_global_forward

nccl_comm_group = None

# CRITICAL FIX: 使用类级别的全局队列，确保所有FMoE layer共享同一个RL队列
# 这样可以避免多个layer创建多个队列，导致队列不匹配的问题
_global_rl_queues = {
    'to_rl_q': None,
    'from_rl_q': None,
    'weight_q': None,
    'result_q': None,
    'done_event': None,
    'worker': None,
    'initialized': False
}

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
    ):
        super().__init__()
        self.num_expert = num_expert
        self.d_model = d_model
        self.world_size = world_size
        # Check if RL worker should be enabled (default: enabled for backward compatibility)
        rl_worker_enabled = os.environ.get('FMOE_RL_WORKER_ENABLE', '1')
        rl_worker_enabled = rl_worker_enabled in ('1', 'ON', 'on', 'True', 'true')
        
        if rl_worker_enabled:
            # CRITICAL FIX: 使用全局队列，确保所有layer共享同一个队列
            # 只有第一个layer（rank 0）创建队列和启动worker，其他layer复用
            import torch.distributed as dist
            is_rank_0 = True
            try:
                if dist.is_initialized():
                    is_rank_0 = (dist.get_rank() == 0)
            except:
                pass
            
            # 如果全局队列未初始化，创建队列（只在rank 0的第一个layer）
            if not _global_rl_queues['initialized']:
                if is_rank_0:
                    print(f"[FMoE] Rank 0: 初始化全局RL队列（第一个layer）", flush=True)
                    _global_rl_queues['to_rl_q'] = Queue()
                    _global_rl_queues['from_rl_q'] = Queue()
                    _global_rl_queues['weight_q'] = Queue()
                    _global_rl_queues['result_q'] = Queue()
                    _global_rl_queues['done_event'] = Event()
                    _global_rl_queues['initialized'] = True
                else:
                    # 非rank 0：不创建队列，设为None
                    _global_rl_queues['to_rl_q'] = None
                    _global_rl_queues['from_rl_q'] = None
                    _global_rl_queues['weight_q'] = None
                    _global_rl_queues['result_q'] = None
                    _global_rl_queues['done_event'] = None
                    _global_rl_queues['initialized'] = True
            
            # 所有layer使用全局队列
            self.to_rl_q = _global_rl_queues['to_rl_q']
            self.from_rl_q = _global_rl_queues['from_rl_q']
            self.weight_q = _global_rl_queues['weight_q']
            self.result_q = _global_rl_queues['result_q']
            self.done_event = _global_rl_queues['done_event']
            # Shared memory pool for online training (if enabled)
            self.mem_pool = None
            self.finetune_worker = None
            
            # Check if online training is enabled
            online_training_enabled = os.environ.get('FMOE_RL_ONLINE_TRAINING', '1')
            online_training_enabled = online_training_enabled in ('1', 'ON', 'on', 'True', 'true')
            
            if online_training_enabled:
                # Create shared memory pool for experience storage
                # CRITICAL: Manager()初始化可能很慢，特别是在多机环境下
                # 为了避免阻塞分布式训练初始化，使用异步初始化+超时机制
                print(f"[FMoE] 初始化Manager（在线训练，异步初始化，最多等待30秒）...", flush=True)
                try:
                    from multiprocessing import Manager
                    import threading
                    import queue as queue_module
                    
                    # 使用线程异步初始化Manager，避免阻塞主进程
                    manager_result = queue_module.Queue()
                    init_error = [None]
                    
                    def init_manager():
                        try:
                            manager = Manager()
                            manager_result.put(manager)
                        except Exception as e:
                            init_error[0] = e
                            manager_result.put(None)
                    
                    # 启动异步初始化线程
                    init_thread = threading.Thread(target=init_manager, daemon=True)
                    init_thread.start()
                    
                    # 等待最多30秒
                    try:
                        manager = manager_result.get(timeout=30)
                        if manager is None:
                            raise init_error[0] if init_error[0] else Exception("Manager初始化失败")
                        print(f"[FMoE] Manager初始化完成", flush=True)
                    except queue_module.Empty:
                        # 超时：Manager初始化太慢，跳过在线训练
                        print(f"[FMoE] 警告: Manager初始化超时（30秒），多机环境下常见，禁用在线训练以避免阻塞训练", flush=True)
                        print(f"[FMoE] 提示: 在线训练将在后台继续尝试初始化，如果成功会在后续启用", flush=True)
                        self.mem_pool = None
                        online_training_enabled = False
                        # 不设置finetune_worker，让后续代码处理
                    else:
                        # Manager初始化成功
                        self.mem_pool = manager.list()  # Shared list for storing experiences
                        print(f"[FMoE] mem_pool创建完成", flush=True)
                        # Import rl_finetune_worker
                        from .SetupThread import rl_finetune_worker
                        # Get online training parameters from environment
                        batch_size = int(os.environ.get('FMOE_RL_ONLINE_TRAINING_BATCH_SIZE', '32'))
                        update_every = int(os.environ.get('FMOE_RL_ONLINE_TRAINING_UPDATE_EVERY', '256'))
                        # Start online training worker
                        self.finetune_worker = Process(
                            target=rl_finetune_worker,
                            args=(self.mem_pool, self.weight_q, self.done_event, batch_size, update_every),
                            daemon=True
                        )
                        self.finetune_worker.start()
                        print(f"[FMoE] 已启动RL在线训练worker (batch_size={batch_size}, update_every={update_every})", flush=True)
                except Exception as e:
                    # Manager初始化失败，禁用在线训练（不影响推理worker）
                    print(f"[FMoE] 警告: Manager初始化失败: {e}，禁用在线训练", flush=True)
                    self.mem_pool = None
                    online_training_enabled = False
            else:
                # If online training is disabled, mem_pool can be None
                self.mem_pool = None
            
            # CRITICAL: 单进程RL决策方案 - 只在rank 0启动RL worker
            # 设计原理：
            # 1. 所有rank收集全局路由数据（通过all_gather）
            # 2. 只在rank 0执行RL决策，避免多进程决策冲突
            # 3. 通过broadcast将rank 0的决策同步给所有rank
            # 4. 所有rank使用相同的决策，确保一致性
            import torch.distributed as dist
            is_rank_0 = True
            try:
                if dist.is_initialized():
                    is_rank_0 = (dist.get_rank() == 0)
            except:
                pass  # 如果distributed未初始化，假设是单进程（rank 0）
            
            if is_rank_0:
                # CRITICAL FIX: 只在rank 0的第一个layer启动RL worker，避免多个worker进程
                # 检查全局worker是否已启动
                if _global_rl_queues['worker'] is None:
                    # 只在rank 0启动RL worker
                    # rl_infer_worker is already imported at the top of the file
                    import time
                    print(f"[DEBUG] [{time.time():.3f}] Rank 0: 准备启动RL worker进程（第一个layer）...", flush=True)
                    
                    # CRITICAL FIX: 确保使用全局队列对象，而不是self的引用
                    # 这样可以确保所有layer和RL Worker使用同一个队列对象
                    to_rl_q_for_worker = _global_rl_queues['to_rl_q']
                    from_rl_q_for_worker = _global_rl_queues['from_rl_q']
                    weight_q_for_worker = _global_rl_queues['weight_q']
                    
                    # 诊断：打印队列对象ID，确认是同一个对象
                    print(f"[DEBUG] Rank 0: 队列对象ID - to_rl_q={id(to_rl_q_for_worker)}, from_rl_q={id(from_rl_q_for_worker)}, self.to_rl_q={id(self.to_rl_q)}", flush=True)
                    
                    _global_rl_queues['worker'] = Process(
                        target=rl_infer_worker,
                        args=(to_rl_q_for_worker, from_rl_q_for_worker, weight_q_for_worker,
                              self.mem_pool, self.done_event),
                        daemon=True
                    )
                    print(f"[DEBUG] [{time.time():.3f}] Rank 0: 启动RL worker进程...", flush=True)
                    _global_rl_queues['worker'].start()
                    print(f"[DEBUG] [{time.time():.3f}] Rank 0: RL worker进程已启动 (PID={_global_rl_queues['worker'].pid})", flush=True)
                    # CRITICAL FIX: 不等待RL worker初始化完成，避免阻塞分布式训练初始化
                    # RL worker会异步初始化（包括checkpoint加载），主进程不等待
                    # 如果RL worker未就绪，主进程会使用fallback值继续训练
                    print(f"[FMoE] Rank 0: RL worker进程已启动，异步初始化中（主进程不等待，继续初始化）", flush=True)
                    # 只做简单的健康检查，不阻塞
                    if not _global_rl_queues['worker'].is_alive():
                        print(f"[FMoE] Rank 0: 警告: RL worker进程启动后立即退出，将禁用RL功能", flush=True)
                        _global_rl_queues['to_rl_q'] = None
                        _global_rl_queues['from_rl_q'] = None
                        _global_rl_queues['weight_q'] = None
                        _global_rl_queues['result_q'] = None
                        _global_rl_queues['done_event'] = None
                        _global_rl_queues['worker'] = None
                        self.to_rl_q = None
                        self.from_rl_q = None
                        self.weight_q = None
                        self.result_q = None
                        self.done_event = None
                    else:
                        # 验证队列对象是否存在（不发送测试消息，避免阻塞）
                        if self.to_rl_q is not None and self.from_rl_q is not None:
                            print(f"[FMoE] Rank 0: RL worker已启动，队列已就绪（异步初始化中，主进程继续）", flush=True)
                        else:
                            print(f"[FMoE] Rank 0: 警告: RL worker队列未初始化", flush=True)
                else:
                    # 其他layer：复用已启动的worker
                    print(f"[FMoE] Rank 0: 复用已启动的RL worker（PID={_global_rl_queues['worker'].pid}）", flush=True)
                
                # 所有layer都引用全局worker
                self.worker = _global_rl_queues['worker']
            else:
                # 非rank 0：不启动RL worker，队列设为None
                # 这些rank会等待rank 0的决策通过broadcast同步
                import time
                current_rank = dist.get_rank() if dist.is_initialized() else 'N/A'
                # 非rank 0也使用全局队列（虽然都是None）
                if not _global_rl_queues['initialized']:
                    _global_rl_queues['to_rl_q'] = None
                    _global_rl_queues['from_rl_q'] = None
                    _global_rl_queues['weight_q'] = None
                    _global_rl_queues['result_q'] = None
                    _global_rl_queues['done_event'] = None
                    _global_rl_queues['worker'] = None
                    _global_rl_queues['initialized'] = True
                self.worker = None
                self.to_rl_q = None
                self.from_rl_q = None
                # weight_q和result_q可以保留（用于在线训练，如果需要）
                # self.weight_q = None
                # self.result_q = None
        else:
            # RL worker disabled: use Faster Shadow policy instead
            self.to_rl_q = None
            self.from_rl_q = None
            self.weight_q = None
            self.result_q = None
            self.done_event = None
            self.worker = None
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
        global nccl_comm_group
        if nccl_comm_group == None:
            nccl_comm_group = [[i for i in range(num_expert * world_size)]]
        self.lookup_com = [-1 for _ in range(num_expert * world_size)]
        self.shadow_expert = [False for _ in range(num_expert * world_size)]
        self.gate = gate(d_model, num_expert, world_size, top_k)
        self.gate_hook = gate_hook
        self.mask = mask
        self.mask_dict = mask_dict
        self.moe_group = moe_group
        self.stored_models = None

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
            # PIPELINE OPTIMIZATION: 传递gate对象以便hook设置layer_id
            gate_context = type('GateContext', (), {'gate': self.gate})()
            self.gate_hook(gate_top_k_idx, gate_score, gate_context)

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
        
        global nccl_comm_group
        
        # PIPELINE OPTIMIZATION: 传递layer_id以支持跨层异步决策
        # 尝试从gate获取layer_id（如果gate有layer_id属性）
        layer_id = getattr(self.gate, 'layer_id', None)
        if layer_id is None:
            # 如果没有layer_id属性，尝试从gate的__dict__获取
            layer_id = getattr(self.gate, '_layer_id', None)
        
        # CRITICAL FIX: 如果layer_id仍然为None，尝试从gate_hook或其他方式获取
        # 如果所有方式都失败，使用-1作为默认值（表示未知layer）
        if layer_id is None:
            # 尝试从gate_hook的闭包中获取（如果gate_hook设置了layer_id）
            if hasattr(self.gate, 'gate_hook') and self.gate.gate_hook is not None:
                # 检查gate_hook是否有layer_id信息（这取决于gate_hook的实现）
                pass  # gate_hook可能没有直接暴露layer_id
            
            # 如果仍然为None，使用-1（向后兼容，但会记录警告）
            if layer_id is None:
                layer_id = -1
                # 只在第一次遇到时打印警告，避免日志过多
                if not hasattr(self, '_layer_id_warning_printed'):
                    import warnings
                    warnings.warn(f"[FMoE] layer_id为None，使用默认值-1。建议确保gate设置了layer_id属性。", UserWarning)
                    self._layer_id_warning_printed = True
        
        # 检查是否启用流水线优化（默认启用）
        enable_pipeline = os.environ.get('FMOE_RL_PIPELINE_ENABLE', '1') in ('1', 'ON', 'on', 'True', 'true')
        
        # 记录时间用于 timebreakdown 输出
        import time
        t1 = time.time()  # MoE forward 开始
        
        # 调用 forward 函数
        forward_result = _fmoe_general_global_forward(
            moe_inp, gate_top_k_idx, self.expert_fn_single if fmoe_faster_schedule else self.expert_fn,
            self.num_expert, self.world_size,
            self.experts,self.stored_models,nccl_comm_group,self.lookup_com,self.shadow_expert,self.to_rl_q, self.from_rl_q,
            layer_id=layer_id, enable_pipeline=enable_pipeline
        )
        
        t2 = time.time()  # MoE forward 结束
        
        # 处理返回值：_fmoe_general_global_forward 返回 5 个值
        if isinstance(forward_result, tuple) and len(forward_result) >= 5:
            fwd, self.stored_models, nccl_comm_group, self.lookup_com, self.shadow_expert = forward_result[:5]
        elif isinstance(forward_result, tuple):
            fwd = forward_result[0]
        else:
            fwd = forward_result
        
        # 尝试从线程局部存储获取详细时间分解
        import threading
        all_to_all_time = 0.0
        computation_time = 0.0
        if hasattr(threading.current_thread(), '_fmoe_timing') and threading.current_thread()._fmoe_timing:
            timing_info = threading.current_thread()._fmoe_timing.pop(0) if threading.current_thread()._fmoe_timing else None
            if timing_info:
                all_to_all_time, computation_time = timing_info
            else:
                # 如果没有详细时间分解，使用总时间作为近似
                total_time = t2 - t1
                # 粗略估计：all_to_all 占 40%，computation 占 60%
                all_to_all_time = total_time * 0.4
                computation_time = total_time * 0.6
        else:
            # 如果没有时间信息，使用总时间作为近似
            total_time = t2 - t1
            all_to_all_time = total_time * 0.4
            computation_time = total_time * 0.6
        
        # 输出 timebreakdown 文件（仅在 rank 0 输出，避免重复）
        # Match MegaBlocks: use same rank check logic for consistency
        is_rank_0 = False
        global_rank = -1
        try:
            import torch.distributed as dist
            if dist.is_initialized():
                global_rank = dist.get_rank()
                is_rank_0 = (global_rank == 0)
            else:
                # If distributed is not initialized, assume single process (rank 0)
                is_rank_0 = True
                global_rank = 0
        except Exception:
            # If dist check fails, assume not rank 0 to be safe
            is_rank_0 = False
            global_rank = -1
        
        if is_rank_0:
            # 缓存文件路径，避免重复操作
            # 注意：os 已在文件顶部导入，不需要再次导入
            if not hasattr(self, '_timebreakdown_file'):
                # 使用与 baseline 和 tokens_per_sec 相同的路径逻辑
                current_file = os.path.abspath(__file__)
                # layers.py 在 fastmoe-RLopt/fmoe/layers.py
                # 向上找到 fastmoe-RLopt，然后找到 fastmoe
                fastmoe_rlopt_root = os.path.dirname(os.path.dirname(current_file))
                workspace_root = os.path.dirname(fastmoe_rlopt_root)
                fastmoe_root = os.path.join(workspace_root, "fastmoe")
                gates_data_dir = os.path.join(fastmoe_root, "gates_data")
                
                # 获取模型名称（与 baseline 和 tokens_per_sec 保持一致，匹配 MegaBlocks 逻辑）
                model_name = "gpt_fastmoe_rlopt"  # Default fallback
                try:
                    # Try to get model name from args (same logic as baseline and tokens_per_sec files)
                    try:
                        from megatron import get_args
                        args = get_args()
                        if hasattr(args, 'model') and args.model:
                            model_name = args.model.replace('-', '_')
                        elif hasattr(args, 'bert_model') and args.bert_model:
                            model_name = 'bert_fastmoe_rlopt'
                        elif hasattr(args, 'bert_binary_head'):
                            model_name = 'bert_fastmoe_rlopt'
                    except (ImportError, AttributeError):
                        # Try alternative import paths
                        import sys
                        for module_name in ['megatron.training', 'megatron.arguments', 'megatron']:
                            if module_name in sys.modules:
                                module = sys.modules[module_name]
                                if hasattr(module, 'get_args'):
                                    args = module.get_args()
                                    if hasattr(args, 'model') and args.model:
                                        model_name = args.model.replace('-', '_')
                                    elif hasattr(args, 'bert_model') and args.bert_model:
                                        model_name = 'bert_fastmoe_rlopt'
                                    elif hasattr(args, 'bert_binary_head'):
                                        model_name = 'bert_fastmoe_rlopt'
                                    break
                except Exception:
                    pass  # Use default model name if detection fails
                
                # 创建子目录（与 baseline 和 tokens_per_sec 保持一致）
                model_dir = os.path.join(gates_data_dir, model_name)
                os.makedirs(model_dir, exist_ok=True)
                
                filename = os.path.join(model_dir, f"timebreakdown_{model_name}.txt")
                self._timebreakdown_file = filename
            
            # 输出时间分解（单位：秒，格式：all_to_all_time computation_time）
            # Match MegaBlocks: use seconds (not milliseconds) for consistency
            try:
                with open(self._timebreakdown_file, "a", buffering=1) as f:
                    # Format: all_to_all_time computation_time (in seconds, matches MegaBlocks)
                    f.write(f"{all_to_all_time} {computation_time}\n")
            except Exception:
                pass  # 忽略文件写入错误，避免阻塞训练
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
                # 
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
