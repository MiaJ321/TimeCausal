from torch.utils.data import Dataset
from .HealthcareDataConfig import HealthcareDataConfig
from typing import List, Tuple
import torch
import os
import pickle as pkl
import numpy as np


class HealthcareDataset(Dataset):
    def __init__(self,
                 data_dir: str,
                 data_config: HealthcareDataConfig,
                 ids: List[int],
                 normalization_mean: torch.Tensor = None,
                 normalization_std: torch.Tensor = None):

        self.data_dir = data_dir
        self.data_config = data_config
        self.ids = ids
        self.num_samples = len(self.ids)
        self.normalization_mean = normalization_mean
        self.normalization_std = normalization_std
        
        # Load the data
        self._load_data()
        
    def _load_data(self):

        with open(os.path.join(self.data_dir, f'time_series_{self.data_config.indicator}.pkl'), 'rb') as f:
            time_series_raw = pkl.load(f)
            self.time_series = torch.from_numpy(time_series_raw[:, 1:].astype(np.float64))

        with open(os.path.join(self.data_dir, f'labels_{self.data_config.indicator}.pkl'), 'rb') as f:
            self.labels = torch.tensor(pkl.load(f))

        with open(os.path.join(self.data_dir, f'indices_{self.data_config.indicator}.pkl'), 'rb') as f:
            self.all_indices = pkl.load(f)

        if self.data_config.normalize:
            if self.normalization_mean is not None and self.normalization_std is not None:
                self.time_series = (self.time_series - self.normalization_mean) / (self.normalization_std + 1e-8)
            else:
                time_series_mean = torch.mean(self.time_series, dim=0)
                time_series_std = torch.std(self.time_series, dim=0)
                self.time_series = (self.time_series - time_series_mean) / (time_series_std + 1e-8)

    def __len__(self):
        """ Returns the number of samples in the dataset. """
        return self.num_samples

    def __getitem__(self, idx):
        index = self.ids[idx]
        dataset_idx = self.all_indices[index]
        seq_len = self.data_config.seq_len
        healthcare_data = self.time_series[dataset_idx:dataset_idx+seq_len, :]  # [seq_len, num_variates]
        current_label = self.labels[index].float().repeat(seq_len).unsqueeze(1)
        combined_data = torch.cat([healthcare_data, current_label], dim=1).T
        reshaped_data = combined_data.unsqueeze(-1)
        reshaped_data = reshaped_data.unsqueeze(0)

        return reshaped_data.float(), [], [], []

