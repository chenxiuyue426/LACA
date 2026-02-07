"""
Iteration Helper Module for FMoE RL Optimization

This module provides helper functions to set and manage training iteration
for the FMoE RL optimization system.

Usage in Megatron training loop:
    from fmoe.fastermoe.iteration_helper import set_iteration
    
    # In train() function, at the start of each iteration:
    set_iteration(iteration)
"""

import os

def set_iteration(iteration):
    """
    设置当前训练iteration（供Megatron训练循环调用）
    
    This function should be called at the start of each training iteration
    in the Megatron training loop to ensure correct iteration tracking.
    
    Args:
        iteration (int): Current training iteration number (>= 0)
    
    Example:
        # In Megatron's train() function:
        while iteration < args.train_iters:
            set_iteration(iteration)  # Set iteration before forward pass
            # ... rest of training code ...
            iteration += 1
    """
    if not isinstance(iteration, int) or iteration < 0:
        raise ValueError(f"iteration must be a non-negative integer, got {iteration}")
    
    # Set environment variable (for cross-process communication)
    os.environ['MEGATRON_CURR_ITERATION'] = str(iteration)
    
    # Also update the global counter in shadow_policy module
    try:
        from fmoe.fastermoe.shadow_policy import set_iteration as _set_iteration_internal
        _set_iteration_internal(iteration)
    except ImportError:
        # If shadow_policy is not imported yet, that's okay
        # The environment variable will be used when shadow_policy is imported
        pass

