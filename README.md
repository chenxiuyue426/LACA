# LACA: Learning-based Adaptive Communication-Aware Routing for MoE

LACA (Learning-based Adaptive Communication-Aware) is a reinforcement learning-based routing and scheduling system for Mixture of Experts (MoE) models. The system uses Proximal Policy Optimization (PPO) algorithm to optimize the training and inference performance of large-scale MoE models through intelligent expert routing and GPU scheduling strategies.

## Core Features

### 1. Reinforcement Learning-Driven Routing Decisions
- **PPO Algorithm**: Uses Proximal Policy Optimization (PPO) for policy learning, balancing exploration and exploitation
- **Dual-Agent Architecture**: 
  - **Expert Routing Agent**: Determines token-to-expert assignment
  - **GPU Scheduling Agent**: Optimizes expert replica placement strategy across GPUs

### 2. Temporal-Aware Routing Prediction
- **LSTM Routing Predictor**: Uses Long Short-Term Memory networks to predict future routing distributions
- **Pretrained Weight Transfer**: Supports transferring pretrained routing predictor weights to RL agents for faster convergence
- **Cross-Iteration Learning**: Supports temporal information learning across training iterations

### 3. Graph Neural Network Feature Extraction
- **Expert Node Features**: Extracts key features such as expert load and communication overhead
- **GPU Node Features**: Extracts GPU features including computational capacity, queue length, and communication bandwidth
- **Graph Structure Modeling**: Uses GNN to model the topology relationships between experts and GPUs

### 4. Adaptive Expert Replica Management
- **Dynamic Replica Creation**: Dynamically creates expert replicas based on load conditions
- **Load Balancing**: Intelligently distributes expert replicas across different GPUs for load balancing
- **Communication Optimization**: Minimizes cross-GPU communication overhead to improve overall performance

### 5. Scalability Support
- **Multi-Scale Configuration**: Supports different configurations of expert numbers and GPU counts
- **Bandwidth-Aware**: Supports different network bandwidth configurations (100GB/s, 200GB/s, 300GB/s, etc.)
- **Layer-Level Placement**: Supports independent placement strategies for different layers in MoE models

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  LACA System Architecture                  │
├─────────────────────────────────────────────────────────┤
│                                                           │
│  ┌──────────────┐      ┌──────────────┐                │
│  │  Routing     │      │   RL Agent   │                │
│  │  Predictor   │─────▶│   (PPO)      │                │
│  │  (LSTM)      │      └──────────────┘                │
│  └──────────────┘             │                         │
│         │                      ▼                         │
│         │            ┌──────────────────┐                │
│         │            │ Expert Routing   │                │
│         │            │ GPU Scheduling   │                │
│         │            │   Decisions      │                │
│         │            └──────────────────┘                │
│         │                      │                         │
│         └──────────────────────┼─────────────────────────┤
│                                ▼                         │
│                    ┌────────────────────────┐          │
│                    │   FastMoE Execution     │          │
│                    │  (Expert Compute +      │          │
│                    │   Communication)        │          │
│                    └────────────────────────┘          │
│                                │                         │
│                                ▼                         │
│                    ┌────────────────────────┐          │
│                    │ Performance Metrics &   │          │
│                    │      Rewards           │          │
│                    │ (Latency, Load Balance)│          │
│                    └────────────────────────┘          │
└─────────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites

- Python >= 3.8
- PyTorch >= 1.7.2 (recommended 1.10.0+)
- CUDA >= 10.0 (recommended 11.3+)
- NCCL >= 2.7.5 (for distributed training)

### Installation Steps

1. Clone the repository:
```bash
git clone <repository-url>
cd LACA
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Build CUDA extensions:
```bash
python setup.py install
```

To disable distributed expert features, set the environment variable:
```bash
USE_NCCL=0 python setup.py install
```

## Quick Start

### 1. Train Routing Predictor (Optional)

First, train the LSTM routing predictor to predict future routing distributions:

```bash
cd scripts
python train_routing_predictor.py \
    --data_dir /path/to/routing_data \
    --output_dir ./saved_models \
    --seq_len 10 \
    --pred_len 5 \
    --epochs 50 \
    --batch_size 64
```

### 2. Prepare RL Training Data

Generate or prepare offline data for RL training:

```bash
python generate_synthetic_data.py \
    --num_experts 32 \
    --num_gpus 32 \
    --output_path ./data/routing_data.npy
```

### 3. Train RL Agent

Train routing and scheduling policies using the PPO algorithm:

```bash
python prepare_rl_training.py \
    --config_path ./configs/rl_config.yaml \
    --data_path ./data/routing_data.npy \
    --save_path ./saved_network
```

### 4. Scalability Experiments

Run scalability experiments at different scales:

```bash
# Run a single experiment
bash scripts/run_single_scalability_experiment.sh

# Run all scalability experiments
bash scripts/run_all_scalability_experiments.sh
```

## Configuration

Main configuration parameters are defined in `fmoe/Params.py`, including:

### Model Configuration
- `n_e`: Number of experts
- `n_g`: Number of GPUs
- `num_moe_layers`: Number of MoE layers
- `expert_size`: Expert model size

### Training Configuration
- `max_epochs`: Maximum training epochs
- `batch_size`: Batch size
- `lr`: Learning rate
- `ppo_trajectory_length`: PPO trajectory length

### Reward Configuration
- `beta_speedup`: Speedup reward weight
- `beta_balance`: Load balancing reward weight
- `beta_reducecom`: Communication reduction reward weight
- `beta_replicas`: Replica reward weight

### Network Configuration
- `intra_nodebd`: Intra-node bandwidth
- `inter_nodebd`: Inter-node bandwidth
- `gpu_per_node`: Number of GPUs per node

## Main Modules

### `fmoe/PPOwithValue.py`
Core implementation of the PPO algorithm, including:
- Policy network (Actor)
- Value network (Critic)
- PPO update logic
- Experience replay buffer

### `fmoe/Simulate_Env.py`
Simulation environment implementation, including:
- Expert load simulation
- GPU queue management
- Communication overhead calculation
- Reward function calculation

### `fmoe/agent_utils.py`
Agent utility functions, including:
- Action selection strategies
- Feature extraction and aggregation
- GPU node updates

### `fmoe/models/routing_predictor.py`
LSTM routing predictor implementation

### `scripts/`
Collection of training and evaluation scripts

## Experimental Results

LACA has been validated for scalability under multiple configurations:

- **Number of Experts**: 32, 64
- **Number of GPUs**: 32, 64
- **Network Bandwidth**: 100GB/s, 200GB/s, 300GB/s

Experimental results are saved in `saved_finetune_scalability_*` directories.

## Visualization Tools

The project provides several visualization tools:

- `visualize_training.py`: Visualize training process
- `plot_convergence_curve.py`: Plot convergence curves
- `visualize_long_term_predictions.py`: Visualize long-term prediction results

## Citation

If you use LACA, please cite:

```bibtex
@article{laca2024,
  title={LACA: Learning-based Adaptive Communication-Aware Routing for MoE},
  author={Your Name},
  journal={Conference/Journal Name},
  year={2024}
}
```

## License

This project is open source under the Apache-2.0 license.

## Acknowledgments

LACA is built on top of the [FastMoE](https://github.com/laekov/fastmoe) framework. We thank the FastMoE team for their open-source contributions.

## Contact

For questions or suggestions, please contact us via:
- Submit an Issue
- Send an email
