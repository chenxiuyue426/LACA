import torch
from torch.autograd.function import Function
import random
from fmoe.functions import prepare_forward, ensure_comm
from fmoe.functions import _local_scatter, _local_gather 
import fmoe_cuda as fmoe_native
from fmoe.fastermoe import expert_utils

fmoe_native.reduce_grad()