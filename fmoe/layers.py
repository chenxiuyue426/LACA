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

    x = expert_fn(x, fwd_expert_count)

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
    return outp


fmoe_faster_schedule = False
if switch_from_env('FMOE_FASTER_SCHEDULE_ENABLE', False):
    fmoe_faster_schedule = True
    from .fastermoe.schedule import _fmoe_general_global_forward

nccl_comm_group = None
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
            self.to_rl_q   = Queue()
            self.from_rl_q = Queue()
            self.weight_q  = Queue()
            self.result_q  = Queue()
            self.done_event = Event()
            # Shared memory pool for online training (if enabled)
            self.mem_pool = None
            self.finetune_worker = None
            
            # Check if online training is enabled
            online_training_enabled = os.environ.get('FMOE_RL_ONLINE_TRAINING', '1')
            online_training_enabled = online_training_enabled in ('1', 'ON', 'on', 'True', 'true')
            
            if online_training_enabled:
                # Create shared memory pool for experience storage
                from multiprocessing import Manager
                manager = Manager()
                self.mem_pool = manager.list()  # Shared list for storing experiences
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
                print(f"[FMoE] 已启动RL在线训练worker (batch_size={batch_size}, update_every={update_every})")
            else:
                # If online training is disabled, mem_pool can be None
                self.mem_pool = None
            
            # Start inference worker (always start if RL is enabled)
            # rl_infer_worker is already imported at the top of the file
            self.worker = Process(
                target=rl_infer_worker,
                args=(self.to_rl_q, self.from_rl_q, self.weight_q,
                      self.mem_pool, self.done_event),
                daemon=True
            )
            self.worker.start()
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
        
        # 检查是否启用流水线优化（默认启用）
        enable_pipeline = os.environ.get('FMOE_RL_PIPELINE_ENABLE', '1') in ('1', 'ON', 'on', 'True', 'true')
        
        fwd,self.stored_models,nccl_comm_group,self.lookup_com,self.shadow_expert = _fmoe_general_global_forward(
            moe_inp, gate_top_k_idx, self.expert_fn_single if fmoe_faster_schedule else self.expert_fn,
            self.num_expert, self.world_size,
            self.experts,self.stored_models,nccl_comm_group,self.lookup_com,self.shadow_expert,self.to_rl_q, self.from_rl_q,
            layer_id=layer_id, enable_pipeline=enable_pipeline
        )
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
