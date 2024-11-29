r"""
The smart schedule proposed in FasterMoE.
"""
import torch
from torch.autograd.function import Function
import random
from fmoe.functions import prepare_forward, ensure_comm
from fmoe.functions import _local_scatter, _local_gather 
import fmoe_cuda as fmoe_native
from fmoe.fastermoe import expert_utils

from .shadow_policy import get_shadow_policy


class MoEForward(Function):
    @staticmethod
    def forward(
            ctx,
            expert_fn,
            experts,
            inp, # models,
            pos_s, pos_g,
            local_expert_count, global_expert_count,
            stored_models,
            shadow_expert,
            fwd_batch_size,
            out_batch_size,
            num_expert,
            world_size):
        local_input_buf = _local_scatter(inp, pos_s)

        ctx.gibs = [None] * (world_size * num_expert * 2)
        ctx.gobs = [None] * (world_size * num_expert * 2)
        def _expert_forward(x, y, expert_idx, store_idx):
            nothing = lambda a: a
            x = x.data
            with torch.enable_grad():
                x.requires_grad = True
                try:
                    # To skip torch autograd's version check.
                    with torch.autograd.graph.saved_tensors_hooks(nothing, nothing):
                        y0 = expert_fn(x, torch.tensor([x.shape[0]], dtype=torch.int64), expert_idx)
                except Exception as e:
                    # Ignore the error and fall back for compatibility to older
                    # versions of PyTorch
                    y0 = expert_fn(x, torch.tensor([x.shape[0]], dtype=torch.int64), expert_idx)
            ctx.gibs[store_idx] = x
            ctx.gobs[store_idx] = y0
            y.copy_(y0)
            # print("output_buf:",y.shape)

        ctx.experts = experts
        if stored_models != None:
            ctx.expert_size = expert_utils.get_expert_param_size(experts, 0)
            for i in range(num_expert):
                assert ctx.expert_size == expert_utils.get_expert_param_size(experts, i), "report bug"            
        else:
            ctx.expert_size = 0
        get_param_fn = lambda out, idx: expert_utils.get_expert_params(experts, out, idx)
        pop_fn = lambda idx: expert_utils.pop_expert_params(experts, idx)
        ctx.shadows = [None] * world_size * num_expert
        def stash_fn(params, store_idx, expert_idx):
            expert_utils.stash_expert_params(experts, params, expert_idx)
            ctx.shadows[store_idx] = params
        expert_select = random.randint(0,100) % (num_expert * world_size)
        rank_select = random.randint(0,100) % world_size
        if_stored = random.randint(0,100) % 3
        num_replica = 2
        if if_stored == 1 and (expert_select // num_expert) != rank_select:
            stored_models[expert_select][rank_select] = True
            shadow_expert[expert_select] = True
        elif (expert_select // num_expert) != rank_select and if_stored == 2:
            stored_models[expert_select][rank_select] = False
            f1 = False
            for j in range(world_size):
                if j != expert_select // num_expert and stored_models[expert_select][j] == True:
                    f1 = True
            shadow_expert[expert_select] = f1
        local_output_buf, gib = fmoe_native.smart_sch_forward(
                local_input_buf,
                local_expert_count, global_expert_count, 
                stored_models ,shadow_expert ,fwd_batch_size, ctx.expert_size,
                world_size, num_replica,_expert_forward, get_param_fn, stash_fn, pop_fn,if_stored)

        out = _local_gather(local_output_buf, pos_g, out_batch_size,
                maybe_overlap=False)
        # print("out:",out)
        # gib and local_input_buf are necessary, because ctx.gibs are created
        # based on their memory
        variables = (pos_s, pos_g, local_expert_count, global_expert_count,
                torch.tensor(stored_models,requires_grad=False),torch.tensor(shadow_expert,requires_grad=False), gib, local_input_buf)
        
        ctx.moe_args = fwd_batch_size, inp.shape[0], num_expert, world_size
        ctx.save_for_backward(*variables)

        return out,stored_models

    @staticmethod
    def backward(ctx, grad_out,stored_models_grad):
        (pos_s, pos_g, local_expert_count, global_expert_count,
                stored_models,expert_select,_1, _2) = ctx.saved_tensors
        (fwd_batch_size, inp_batch_size, num_expert, world_size) = ctx.moe_args
        # print("stroed_models:",stored_models)
        def _expert_backward(grad_y, grad_x, expert_idx, store_idx):
            y = ctx.gobs[store_idx]
            x = ctx.gibs[store_idx]
            torch.autograd.backward([y], [grad_y])
            grad_x.copy_(x.grad)
            # print("x.grad:",x.grad)
        print("stored_models:",stored_models)
        experts = ctx.experts
        def stash_fn(store_idx, expert_idx):
            expert_utils.stash_expert_params(experts, ctx.shadows[store_idx], expert_idx)
        pop_fn = lambda idx: expert_utils.pop_expert_params(experts, idx)
        get_param_fn = lambda out, idx: expert_utils.get_expert_params(experts, out, idx)
        def collect_fn(store_idx, root, expert_idx,rk): 
            device = f"cuda:{rk}"
            grad = torch.zeros(ctx.expert_size,dtype = torch.float16,device = device)
            if expert_idx == 0:
                grad = ctx.shadows[store_idx]
                expert_utils.collect_expert_grads(experts, grad, expert_idx)
            # grad.device = stored_models.device
            fmoe_native.reduce_grad(grad, root, ctx.expert_size,stored_models[num_expert*root + expert_idx].tolist())
        set_grad_fn = lambda store_idx, expert_idx: expert_utils.set_grads(experts, ctx.shadows[store_idx], expert_idx)
        grad_out_buf = _local_scatter(grad_out.contiguous(), pos_g)
        # print("grad_out_buf:",grad_out_buf)
        grad_in_buf = fmoe_native.smart_sch_backward(
                grad_out_buf,
                local_expert_count, global_expert_count,
                stored_models.tolist(),
                expert_select.tolist(),
                pos_s.shape[0], fwd_batch_size,
                world_size,
                _expert_backward, stash_fn, pop_fn, collect_fn, set_grad_fn)
        
        # print("backward grad_in_buf = ", grad_in_buf)
        grad_in = _local_gather(grad_in_buf, pos_s, inp_batch_size) # ([512, 768])
        # print("grad_in:",grad_in)
        
        #print("backward grad_in = ", grad_in)

        return (None, None, grad_in, None, None, None, None, None, None, None, None, None, None)


policy_fn = None

def _fmoe_general_global_forward(inp, gate, expert_fn, n_expert, world_size, experts=None,stored_models=None):
    # TODO: Using multiple tensors as input is to be supported.
    assert(isinstance(inp, torch.Tensor))
    (
        pos,
        local_expert_count,
        global_expert_count,
        fwd_expert_count,
        fwd_batch_size,
    ) = prepare_forward(gate, n_expert, world_size)
    global policy_fn
    if policy_fn is None:
        policy_fn = get_shadow_policy(d_model=inp.shape[-1])
    device = gate.device
    shadow_expert = []
    if stored_models is None:
        stored_models = [[False if m // n_expert != n else True for n in range(world_size)] for m in range(n_expert*world_size)]

    for i in range(n_expert * world_size):
        f1 = False
        for j in range(world_size):
            if j != i // n_expert and stored_models[i][j] == True:
                f1 = True
        shadow_expert.append(f1)
    topk = 1
    if len(gate.shape) == 2:
        topk = gate.shape[1]
    out_batch_size = inp.shape[0] * topk

    return MoEForward.apply(expert_fn, experts, inp,
            torch.div(pos, topk, rounding_mode='floor'), pos,
            local_expert_count, global_expert_count, stored_models,shadow_expert,
            fwd_batch_size, out_batch_size, n_expert, world_size)
