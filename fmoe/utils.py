r"""
Utils to play with PyTorch.
"""
import os
import torch
import torch.distributed as dist


# pylint: disable=broad-except
# pylint: disable=protected-access
def get_torch_default_comm():
    r"""
    The NCCL communicator is needed so that Fast MoE can perform customized
    communication operators in the C code. However, it is not a publicly
    available variable. Therefore, a hacking class of the `ProcessGroupNCCL`
    in Fast MoE's C code takes the `_default_pg` and tries to dig the
    communicator out from the object. As PyTorch's private interface varies from
    time to time, different hacking techniques are tried one-by-one to be
    compatible with various versions of PyTorch.
    """
    try:
        comm = dist.distributed_c10d._get_default_group()
        return comm
    except Exception as _:
        pass
    try:
        comm = dist.distributed_c10d._default_pg
        if comm is not None:
            return comm
    except Exception as _:
        pass
    raise RuntimeError("Unsupported PyTorch version")


# Cache to avoid repeated all_gather calls that may trigger NCCL communicator creation
_rank_0_cache = {}

def get_rank_0_in_comm(comm):
    r"""
    Get the rank 0 (smallest global rank) in the given communication group.
    This function collects all global ranks in the comm and returns the minimum one.
    The returned rank is used as the root for broadcast operations.
    
    Note: For PyTorch's broadcast, the root parameter should be the rank within
    the comm group, not the global rank. However, this function returns the
    global rank of the smallest rank in the comm, which is used directly
    in broadcast. This works because PyTorch's ProcessGroup automatically maps
    global ranks to comm-internal ranks.
    
    This function uses caching to avoid repeated all_gather calls that may
    trigger NCCL communicator creation and cause TCPStore connection issues
    in multi-node training scenarios.
    """
    # Use comm object id as cache key to avoid repeated computation
    comm_id = id(comm)
    if comm_id in _rank_0_cache:
        return _rank_0_cache[comm_id]
    
    try:
        world_size = dist.get_world_size(comm)
        x = torch.tensor([dist.get_rank()], dtype=torch.int64, device='cuda')
        ys = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(ys, x, group=comm)
        # Find the minimum global rank in the comm (this is the "rank 0" in comm)
        # Note: ys[0] might not be the minimum, so we should find min of all ranks
        all_ranks = [y.item() for y in ys]
        root_rank = min(all_ranks)
        _rank_0_cache[comm_id] = root_rank
        return root_rank
    except Exception as e:
        # If all_gather fails (e.g., TCPStore broken pipe), try alternative method
        # For ProcessGroup, we can try to get the rank directly from the group
        try:
            # Try to use the group's internal rank mapping if available
            # This is a fallback that may work if the group is already initialized
            if hasattr(comm, '_ranks'):
                # Some ProcessGroup implementations expose _ranks
                root_rank = min(comm._ranks)
                _rank_0_cache[comm_id] = root_rank
                return root_rank
        except:
            pass
        
        # If all methods fail, re-raise the original exception
        raise RuntimeError(f"Failed to get rank 0 in comm: {e}. This may indicate "
                         f"a TCPStore connection issue or NCCL initialization problem. "
                         f"Please check if all ranks are properly initialized and "
                         f"the network connection is stable.")

