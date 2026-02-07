r"""
distributed support for Megatron
"""
import torch
import torch.distributed as dist

from fmoe.distributed import DistributedGroupedDataParallel


_groups = None


def _set_groups(**kwargs):
    global _groups
    _groups = kwargs


def get_moe_group():
    return _groups["moe_group"]


def _init():
    from megatron import get_args
    from megatron import mpu
    args = get_args()
    
    rank = dist.get_rank() if dist.is_initialized() else -1
    print(f"[DEBUG _init] Rank {rank}: Starting group initialization", flush=True)

    # Create a comm prependicular to the pipeline group as gate group
    stage_size = args.world_size // args.pipeline_model_parallel_size
    print(f"[DEBUG _init] Rank {rank}: world_size={args.world_size}, pipeline_model_parallel_size={args.pipeline_model_parallel_size}, stage_size={stage_size}", flush=True)
    
    # Ensure all ranks are synchronized before creating groups
    # This helps avoid TCPStore connection issues in multi-node training
    if dist.is_initialized():
        try:
            dist.barrier()
            print(f"[DEBUG _init] Rank {rank}: Barrier passed before group creation", flush=True)
        except Exception as e:
            print(f"[DEBUG _init] Rank {rank}: Warning - barrier failed: {e}", flush=True)
    
    gate_group = None
    for i in range(0, args.world_size, stage_size):
        ranks = list(range(i, i + stage_size))
        print(f"[DEBUG _init] Rank {rank}: Creating group for ranks {ranks}", flush=True)
        try:
            # All ranks must call new_group, even if they're not in the group
            # This is required by PyTorch's distributed API
            group = torch.distributed.new_group(ranks, timeout=torch.distributed.default_pg_timeout)
            print(f"[DEBUG _init] Rank {rank}: Created group for ranks {ranks}", flush=True)
            if args.rank in ranks:
                gate_group = group
                print(f"[DEBUG _init] Rank {rank}: Assigned to gate_group", flush=True)
        except Exception as e:
            print(f"[DEBUG _init] Rank {rank}: Error creating group for ranks {ranks}: {e}", flush=True)
            raise RuntimeError(f"Failed to create communication group for ranks {ranks}: {e}. "
                             f"This may indicate a TCPStore connection issue. "
                             f"Please check network connectivity and ensure all ranks are properly initialized.")

    # Synchronize again after group creation to ensure all groups are ready
    if dist.is_initialized():
        try:
            dist.barrier()
            print(f"[DEBUG _init] Rank {rank}: Barrier passed after group creation", flush=True)
        except Exception as e:
            print(f"[DEBUG _init] Rank {rank}: Warning - barrier after group creation failed: {e}", flush=True)

    print(f"[DEBUG _init] Rank {rank}: Getting data parallel group...", flush=True)
    dp_group = mpu.get_data_parallel_group()
    print(f"[DEBUG _init] Rank {rank}: Got dp_group, setting groups...", flush=True)
    
    _set_groups(
            dp_group=dp_group,
            moe_group=dp_group,
            gate_group=gate_group)
    
    print(f"[DEBUG _init] Rank {rank}: Group initialization completed", flush=True)


class DistributedDataParallel(DistributedGroupedDataParallel):
    r"""
    A wrapper that is used to replace the DDP module provided by Megatron, which
    is adapted to enable the sophiscated parallel and reduction strategies in
    Fast MoE.
    """
    
    def __init__(self, module, accumulate_allreduce_grads_in_fp32=False, use_contiguous_buffers_in_ddp=False):
        rank = dist.get_rank() if dist.is_initialized() else -1
        print(f"[DEBUG DistributedDataParallel.__init__] Rank {rank}: Starting initialization", flush=True)
        
        assert not accumulate_allreduce_grads_in_fp32, "FastMoE not supports accumulate_allrecude_grads_in_fp32"
        assert not use_contiguous_buffers_in_ddp, "FastMoE not supports use_contiguous_buffers_in_ddp"
        
        if _groups is None:
            print(f"[DEBUG DistributedDataParallel.__init__] Rank {rank}: _groups is None, calling _init()", flush=True)
            _init()
            print(f"[DEBUG DistributedDataParallel.__init__] Rank {rank}: _init() completed", flush=True)
        else:
            print(f"[DEBUG DistributedDataParallel.__init__] Rank {rank}: _groups already set", flush=True)
        
        print(f"[DEBUG DistributedDataParallel.__init__] Rank {rank}: Calling super().__init__ with groups: {list(_groups.keys()) if _groups else None}", flush=True)
        super().__init__(module, **_groups)
        print(f"[DEBUG DistributedDataParallel.__init__] Rank {rank}: super().__init__ completed", flush=True)

    def set_input_tensor(self, *args, **kwargs):
        r"""
        Keep consitency with Megatron
        """
        return self.module.set_input_tensor(*args, **kwargs)

    def state_dict(self, *args, **kwargs):
        r"""
        Keep consitency with Megatron
        """
        return self.module.state_dict(*args, **kwargs)

    def state_dict_for_save_checkpoint(self, *args, **kwargs):
        r"""
        Keep consitency with Megatron
        """
        return self.module.state_dict_for_save_checkpoint(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        r"""
        Keep consitency with Megatron
        """
        return self.module.load_state_dict(*args, **kwargs)
