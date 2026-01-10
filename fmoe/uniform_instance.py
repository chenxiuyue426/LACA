import numpy as np
from torch.utils.data import Dataset
import torch
import os

# regular dataset - 用于加载收集的路由数据
class Regular_Dataset(Dataset):
    def __init__(self, data):
        self.data = data
        self.train_size = int(0.9 * len(self.data))
        self.val_size = len(self.data) - self.train_size
        self.size = len(self.data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if idx < self.train_size:
            # train
            return self._get_data(idx)
        else:
            # vali
            return self._get_data(idx, train=False)

    def _get_data(self, idx, train=True):
        return self.data[idx]

