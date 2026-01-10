from .Params import configs
from copy import deepcopy
from .Simulate_Env import Simulate_Env
import copy
from .uniform_instance import Regular_Dataset
from .agent_utils import sample_select_action
from .agent_utils import greedy_select_action
import numpy as np
import torch
import matplotlib.pyplot as plt
from .Params import configs
from tqdm import tqdm
from .agent_utils import update_gpu_links, update_gpu_nodes, calculate_average_except_one

def validate(vali_set, batch_size, policy_expert, policy_gpu):
    policy_expert = copy.deepcopy(policy_expert)
    policy_gpu = copy.deepcopy(policy_gpu)
    
    def eval_model_bat(bat, i):
        C_max = []
        with torch.no_grad():
            data = bat.numpy()
            env = Simulate_Env(configs.n_e * configs.n_g, configs.n_g)  # 注意：n_e是全局expert数量
            device = torch.device(configs.device)
            expert_nodes, gpu_links, gpu_nodes, replica_map = env.reset(
                data[:, 0, :, :], configs.simu_tokens, configs.expert_size,
                configs.token_size, configs.rnn_hidden_dim
            )
            env_rewards = []
            fast_rewards = []
            pro_rewards = []
            env_done = []
            hidden_state = None
            
            for state in tqdm(range(configs.train_step - 1)):
                data_s = data[:, state, :, :]  # [batch_size, num_expert, num_gpu]
                data_new = data[:, state + 1, :, :]
                env_expert_nodes = deepcopy(torch.Tensor(expert_nodes)).to(device).requires_grad_(False)
                expert_prob, expert_index, ep_prob, hidden_state, rnn_output = policy_expert(
                    ep_nodes=env_expert_nodes,
                    hidden_state=hidden_state,
                    old_policy=True
                )
                hidden_one = rnn_output.clone().detach().to(device).requires_grad_(False)
                b_size = data_s.shape[0]
                update_nodes = update_gpu_nodes(
                    gpu_nodes, expert_index.cpu().numpy(), configs.n_e, configs.n_g, 
                    replica_map, data_s, hidden_one.view(b_size, configs.n_e, configs.rnn_hidden_dim).cpu().numpy()
                )
                update_links = update_gpu_links(
                    gpu_links, expert_index.cpu().numpy(), configs.n_e, configs.n_g, 
                    replica_map, data_s, configs.token_size, configs.data_size, configs.expert_size
                )
                
                gpu_update_nodes = deepcopy(torch.Tensor(update_nodes)).to(device).requires_grad_(False)
                gpu_update_links = deepcopy(torch.Tensor(update_links)).to(device).requires_grad_(False)
                
                gpu_prob, gpu_index, gp_prob = policy_gpu(
                    gp_nodes=gpu_update_nodes,
                    gp_links=gpu_update_links,
                    old_policy=True
                )
                # submit and receive rewards
                expert_nodes, gpu_nodes, gpu_links, replica_map, reward, done, faster_reward, prophet_reward = env.step(
                    expert_index.cpu().numpy(),
                    gpu_index.cpu().numpy(),
                    data_new, state
                )
                env_rewards.append(deepcopy(reward))
                fast_rewards.append(deepcopy(faster_reward))
                pro_rewards.append(deepcopy(prophet_reward))
                env_done.append(deepcopy(done))
                if all(done == 1 for item in done):
                    break
            
            mean_time = calculate_average_except_one(env_rewards)
            mean_fast = calculate_average_except_one(fast_rewards)
            return mean_time, mean_fast
    
    couple = []
    for i, batch in enumerate(tqdm(vali_set)):
        mean_time, mean_fast = eval_model_bat(batch, i)
        couple.append((mean_time, mean_fast))
    
    return couple

