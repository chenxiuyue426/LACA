"""
路由数据加载器：从routing_data.traj_*.npz文件加载数据并准备训练数据
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
from typing import List, Tuple, Optional


class RoutingTrajectoryDataset(Dataset):
    """
    路由轨迹数据集
    
    从routing_data.traj_*.npz文件加载数据，并创建序列预测任务：
    输入：历史seq_len步的路由数据
    输出：未来pred_len步的路由数据
    """
    
    def __init__(
        self,
        data_dir: str,
        seq_len: int = 10,  # 历史序列长度
        pred_len: int = 5,  # 预测未来步数
        feature_mode: str = 'flatten',  # 'flatten': 展平为n_e*n_g, 'expert': 按专家特征
        normalize: bool = True,  # 是否归一化
        max_trajectories: Optional[int] = None,  # 最多加载多少个轨迹
        min_trajectory_length: int = 100,  # 最小轨迹长度（过滤太短的轨迹）
        num_layers: Optional[int] = None,  # 总layer数（如果时间轴按layer轮流记录）
        layer_index: Optional[int] = None,  # 要抽取的layer索引（0 <= layer_index < num_layers）
    ):
        """
        Args:
            data_dir: 数据目录（包含routing_data.traj_*.npz文件）
            seq_len: 输入序列长度
            pred_len: 预测序列长度
            feature_mode: 特征模式
                - 'flatten': 将[n_e, n_g]展平为[n_e * n_g]
                - 'expert': 按专家聚合，每个专家一个特征向量
            normalize: 是否归一化（将路由数据归一化为比例）
            max_trajectories: 最多加载的轨迹数（None表示全部）
            min_trajectory_length: 最小轨迹长度
        """
        self.data_dir = Path(data_dir)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.feature_mode = feature_mode
        self.normalize = normalize
        self.min_trajectory_length = min_trajectory_length
        self.num_layers = num_layers
        self.layer_index = layer_index
        
        # 加载所有轨迹文件
        self.trajectories = []
        self.trajectory_metadata = []
        
        self._load_trajectories(max_trajectories)
        
        # 如果指定了num_layers和layer_index，则按照layer拆分时间轴
        # 假设trajectory按 layer 0..L-1 依次记录，然后下一轮再重复
        if self.num_layers is not None and self.layer_index is not None:
            if not (0 <= self.layer_index < self.num_layers):
                raise ValueError(
                    f"无效的layer_index={self.layer_index}，应在[0, {self.num_layers-1}]区间内"
                )
            
            print(
                f"按layer拆分轨迹: num_layers={self.num_layers}, "
                f"当前layer_index={self.layer_index}"
            )
            new_trajectories = []
            new_metadata = []
            for traj, meta in zip(self.trajectories, self.trajectory_metadata):
                if traj.ndim != 3:
                    raise ValueError(
                        f"期望trajectory为3维 [T, n_e, n_g]，但得到shape={traj.shape}"
                    )
                
                T, n_e, n_g = traj.shape
                if T < self.num_layers:
                    print(
                        f"警告: 轨迹长度T={T} 小于num_layers={self.num_layers}，"
                        f"无法按layer拆分，跳过该轨迹: {meta.get('file_path', '')}"
                    )
                    continue
                
                # 为了保证能够整除，必要时截断到最近的完整轮数
                full_steps = (T // self.num_layers) * self.num_layers
                if full_steps != T:
                    print(
                        f"警告: 轨迹长度T={T} 不是num_layers={self.num_layers}的整数倍，"
                        f"截断为full_steps={full_steps}: {meta.get('file_path', '')}"
                    )
                    traj = traj[:full_steps]
                    T = full_steps
                
                # 按照layer_index从时间轴上每隔num_layers取一个时间步
                # 对应: step0-layer0..L-1, step1-layer0..L-1, ...
                layer_traj = traj[self.layer_index::self.num_layers]  # [T_layer, n_e, n_g]
                # 对按layer拆分后的轨迹，最小长度要求应该以“能否形成至少一个样本”为主，
                # 即至少需要 seq_len + pred_len 步，而不是继续沿用原始的min_trajectory_length。
                required_length = self.seq_len + self.pred_len
                if layer_traj.shape[0] < required_length:
                    print(
                        f"警告: layer {self.layer_index} 的轨迹长度 "
                        f"{layer_traj.shape[0]} < 最小样本长度 {required_length}，跳过"
                    )
                    continue
                
                new_trajectories.append(layer_traj)
                meta_copy = dict(meta)
                meta_copy['layer_index'] = self.layer_index
                meta_copy['num_layers'] = self.num_layers
                new_metadata.append(meta_copy)
            
            if len(new_trajectories) == 0:
                raise ValueError(
                    f"在按layer拆分后，没有得到任何有效轨迹，"
                    f"请检查num_layers={self.num_layers}或layer_index={self.layer_index}"
                )
            
            self.trajectories = new_trajectories
            self.trajectory_metadata = new_metadata
        
        # 创建样本（滑动窗口）
        self.samples = self._create_samples()
        
        print(f"数据集加载完成:")
        print(f"  - 轨迹数: {len(self.trajectories)}")
        print(f"  - 总样本数: {len(self.samples)}")
        print(f"  - 输入序列长度: {seq_len}")
        print(f"  - 预测序列长度: {pred_len}")
        print(f"  - 特征模式: {feature_mode}")
    
    def _load_trajectories(self, max_trajectories: Optional[int]):
        """加载所有轨迹文件"""
        # 查找所有轨迹文件
        traj_files = sorted(self.data_dir.glob("routing_data.traj_*.npz"))
        
        if max_trajectories is not None:
            traj_files = traj_files[:max_trajectories]
        
        print(f"找到 {len(traj_files)} 个轨迹文件")
        
        for traj_file in traj_files:
            try:
                data = np.load(traj_file, allow_pickle=True)
                
                if 'trajectory' not in data:
                    print(f"警告: {traj_file.name} 缺少 'trajectory' 键，跳过")
                    continue
                
                trajectory = data['trajectory']  # [train_step, n_e, n_g]
                
                # 检查轨迹长度
                if trajectory.shape[0] < self.min_trajectory_length:
                    print(f"警告: {traj_file.name} 轨迹太短 ({trajectory.shape[0]} < {self.min_trajectory_length})，跳过")
                    continue
                
                # 获取元数据
                metadata = {
                    'num_experts': data.get('num_experts', trajectory.shape[1]),
                    'num_gpus': data.get('num_gpus', trajectory.shape[2]),
                    'trajectory_id': data.get('trajectory_id', -1),
                    'file_path': str(traj_file)
                }
                
                self.trajectories.append(trajectory)
                self.trajectory_metadata.append(metadata)
                
            except Exception as e:
                print(f"警告: 加载 {traj_file.name} 失败: {e}，跳过")
                continue
        
        if len(self.trajectories) == 0:
            raise ValueError(f"没有找到有效的轨迹文件在 {self.data_dir}")
    
    def _create_samples(self) -> List[Tuple[int, int, int]]:
        """
        创建训练样本
        
        Returns:
            List of (traj_idx, start_idx, end_idx) tuples
        """
        samples = []
        
        for traj_idx, trajectory in enumerate(self.trajectories):
            traj_length = trajectory.shape[0]
            
            # 滑动窗口创建样本
            # 每个样本需要 seq_len + pred_len 步
            required_length = self.seq_len + self.pred_len
            
            if traj_length < required_length:
                continue
            
            # 创建所有可能的样本
            for start_idx in range(traj_length - required_length + 1):
                end_idx = start_idx + required_length
                samples.append((traj_idx, start_idx, end_idx))
        
        return samples
    
    def _process_trajectory(self, trajectory: np.ndarray) -> np.ndarray:
        """
        处理轨迹数据：特征提取和归一化
        
        Args:
            trajectory: [T, n_e, n_g] 原始路由数据
        
        Returns:
            processed: [T, feature_dim] 处理后的特征
        """
        T, n_e, n_g = trajectory.shape
        
        if self.feature_mode == 'flatten':
            # 展平为 [T, n_e * n_g]
            processed = trajectory.reshape(T, n_e * n_g).astype(np.float32)
        elif self.feature_mode == 'expert':
            # 按专家聚合：每个专家在所有GPU上的token总数
            # [T, n_e, n_g] -> [T, n_e]
            processed = trajectory.sum(axis=2).astype(np.float32)  # [T, n_e]
        else:
            raise ValueError(f"未知的特征模式: {self.feature_mode}")
        
        # 归一化：将token数量归一化为比例
        if self.normalize:
            # 计算每个时间步的总token数
            totals = processed.sum(axis=1, keepdims=True)  # [T, 1]
            # 避免除零
            totals = np.maximum(totals, 1e-6)
            processed = processed / totals
        
        return processed
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        获取一个训练样本
        
        Returns:
            x: [seq_len, feature_dim] 输入序列
            y: [pred_len, feature_dim] 目标序列
        """
        traj_idx, start_idx, end_idx = self.samples[idx]
        trajectory = self.trajectories[traj_idx]
        
        # 提取序列
        sequence = trajectory[start_idx:end_idx]  # [seq_len + pred_len, n_e, n_g]
        
        # 处理特征
        processed = self._process_trajectory(sequence)  # [seq_len + pred_len, feature_dim]
        
        # 分割输入和目标
        x = processed[:self.seq_len]  # [seq_len, feature_dim]
        y = processed[self.seq_len:]  # [pred_len, feature_dim]
        
        # 转换为torch tensor
        x = torch.FloatTensor(x)
        y = torch.FloatTensor(y)
        
        return x, y


def create_data_loaders(
    data_dir: str,
    seq_len: int = 10,
    pred_len: int = 5,
    feature_mode: str = 'flatten',
    normalize: bool = True,
    train_ratio: float = 0.8,
    batch_size: int = 32,
    num_workers: int = 4,
    max_trajectories: Optional[int] = None,
    **kwargs
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和验证数据加载器
    
    Args:
        data_dir: 数据目录
        seq_len: 输入序列长度
        pred_len: 预测序列长度
        feature_mode: 特征模式
        normalize: 是否归一化
        train_ratio: 训练集比例
        batch_size: batch大小
        num_workers: 数据加载线程数
        max_trajectories: 最多加载的轨迹数
    
    Returns:
        train_loader, val_loader
    """
    # 创建完整数据集
    full_dataset = RoutingTrajectoryDataset(
        data_dir=data_dir,
        seq_len=seq_len,
        pred_len=pred_len,
        feature_mode=feature_mode,
        normalize=normalize,
        max_trajectories=max_trajectories,
        **kwargs
    )
    
    # 分割训练集和验证集
    train_size = int(len(full_dataset) * train_ratio)
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 固定随机种子
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    return train_loader, val_loader

