from typing import List, Dict, Any, Tuple
import torch
import lightning as L
import os
import numpy as np
import pickle as pkl
from .WeatherDataConfig import WeatherDataConfig
from .WeatherDataset import WeatherDataset
from ..utils.pylogger import RankedLogger
import torch.nn.functional as F
from torch.utils.data import DataLoader

log = RankedLogger(__name__, rank_zero_only=True)


class WeatherDataModule(L.LightningDataModule):

    def __init__(self,
                 data_dir: str,
                 data_config: WeatherDataConfig,
                 batch_size: int,
                 num_workers: int = 0,
                 pin_memory: bool = False
                 ):

        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_dir = data_dir
        self.data_config = data_config
        self.batch_size = batch_size

        with open(os.path.join(self.data_dir, 'indices.pkl'), 'rb') as f:
            indices = pkl.load(f)
        
        data_size = len(indices)
        num_train = int(data_size * 0.6)
        num_test = int(data_size * 0.2)
        num_vali = data_size - num_train - num_test

        seq_len_day = data_config.seq_len // 24
        self.train_ids = list(range(num_train - seq_len_day))
        self.val_ids = list(range(num_train - seq_len_day, num_train + num_vali - seq_len_day))
        self.test_ids = list(range(num_train + num_vali - seq_len_day, num_train + num_vali + num_test - seq_len_day))

    def prepare_data(self) -> None:

        log.info("Verifying if weather data files exist...")

        files_to_check = [
            f'time_series_{self.data_config.city}.pkl',
            f'rain_{self.data_config.city}.pkl',
            'indices.pkl',
            'dates.pkl'
        ]
        
        for file_name in files_to_check:
            assert os.path.exists(os.path.join(
                self.data_dir, file_name)), f"File {file_name} does not exist!"

        log.info("Verified that all required data files are present!")

    def _calculate_normalization_from_train_only(self):
        if not self.data_config.normalize:
            return None, None

        with open(os.path.join(self.data_dir, f'time_series_{self.data_config.city}.pkl'), 'rb') as f:
            time_series = torch.from_numpy(pkl.load(f))
        
        with open(os.path.join(self.data_dir, 'indices.pkl'), 'rb') as f:
            all_indices = pkl.load(f)

        train_data_points = []
        seq_len = self.data_config.seq_len
        
        for idx in self.train_ids:
            dataset_idx = all_indices[idx]
            for t in range(dataset_idx, min(dataset_idx + seq_len, len(time_series))):
                train_data_points.append(time_series[t])
        
        if len(train_data_points) > 0:
            train_data_tensor = torch.stack(train_data_points)
            normalization_mean = torch.mean(train_data_tensor, dim=0)
            normalization_std = torch.std(train_data_tensor, dim=0)
            return normalization_mean, normalization_std
        else:
            return torch.mean(time_series, dim=0), torch.std(time_series, dim=0)
    
    def setup(self, stage: str):
        if stage == "fit":
            norm_mean, norm_std = self._calculate_normalization_from_train_only()
            self.normalization_mean = norm_mean
            self.normalization_std = norm_std

            self.train_dataset = WeatherDataset(self.data_dir,
                                              self.data_config,
                                              self.train_ids,
                                              normalization_mean=self.normalization_mean,
                                              normalization_std=self.normalization_std)
            self.val_dataset = WeatherDataset(self.data_dir,
                                            self.data_config,
                                            self.val_ids,
                                            normalization_mean=self.normalization_mean,
                                            normalization_std=self.normalization_std)
        if stage == "test":
            self.test_dataset = WeatherDataset(self.data_dir,
                                             self.data_config,
                                             self.test_ids,
                                             normalization_mean=getattr(self, 'normalization_mean', None),
                                             normalization_std=getattr(self, 'normalization_std', None))

        if stage == "predict":
            raise NotImplementedError

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader."""
        return DataLoader(
            dataset=self.val_dataset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader."""
        return DataLoader(
            dataset=self.test_dataset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False
        )
