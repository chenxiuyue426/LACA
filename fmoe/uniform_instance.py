import numpy as np
from torch.utils.data import Dataset
import torch
import os

# regular dataset - 用于加载收集的路由数据
class Regular_Dataset(Dataset):
    def __init__(self, data, target_train_step=None):
        """
        Args:
            data: numpy array of shape [num_samples, data_train_step, n_e, n_g]
            target_train_step: 目标序列长度（如果为None，则使用数据的原始长度）
                              如果数据长度 > target_train_step，会将每个样本分成多个轨迹
        """
        self.data = data
        self.original_num_samples = len(self.data)
        self.data_train_step = data.shape[1]  # 数据中的序列长度
        
        # 如果指定了target_train_step且小于数据长度，则分割数据
        if target_train_step is not None and target_train_step < self.data_train_step:
            self.target_train_step = target_train_step
            self.split_data = True
            # 每个原始样本可以分成多少个目标长度的轨迹
            self.num_segments_per_sample = self.data_train_step // self.target_train_step
            # 如果剩余部分足够大（至少是target_train_step的一半），也创建一个轨迹
            remainder = self.data_train_step % self.target_train_step
            if remainder >= self.target_train_step // 2:
                self.num_segments_per_sample += 1
            # 更新样本总数
            self.num_samples = self.original_num_samples * self.num_segments_per_sample
            print(f"[Regular_Dataset] 数据分割: 原始 {self.original_num_samples} 个样本 (每样本 {self.data_train_step} 步) -> {self.num_samples} 个样本 (每样本 {self.target_train_step} 步)")
        else:
            self.target_train_step = self.data_train_step
            self.split_data = False
            self.num_segments_per_sample = 1
            self.num_samples = self.original_num_samples
        
        self.train_size = int(0.9 * self.num_samples)
        self.val_size = self.num_samples - self.train_size
        self.size = self.num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        if idx < self.train_size:
            # train
            return self._get_data(idx)
        else:
            # vali
            return self._get_data(idx, train=False)

    def _get_data(self, idx, train=True):
        if self.split_data:
            # 计算原始样本索引和段索引
            original_idx = idx // self.num_segments_per_sample
            segment_idx = idx % self.num_segments_per_sample
            
            # 获取原始数据
            original_sample = self.data[original_idx]  # [data_train_step, n_e, n_g]
            
            # 提取对应的段
            start_idx = segment_idx * self.target_train_step
            end_idx = start_idx + self.target_train_step
            
            # 如果超出范围，使用最后一段（可能会重叠）
            if end_idx > self.data_train_step:
                end_idx = self.data_train_step
                start_idx = end_idx - self.target_train_step
                if start_idx < 0:
                    # 如果数据太短，重复最后一个状态
                    start_idx = 0
            
            segment = original_sample[start_idx:end_idx]  # [target_train_step, n_e, n_g]
            
            # 如果段长度不足，用最后一个状态填充
            if segment.shape[0] < self.target_train_step:
                padding = np.tile(segment[-1:], (self.target_train_step - segment.shape[0], 1, 1))
                segment = np.concatenate([segment, padding], axis=0)
            
            return segment
        else:
            # 不分割，直接返回原始数据
            return self.data[idx]

