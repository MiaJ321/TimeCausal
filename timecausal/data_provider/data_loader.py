import os
import numpy as np
import pandas as pd
import glob
import re
import torch
from torch.utils.data import Dataset, DataLoader
import warnings
import pickle as pkl


warnings.filterwarnings('ignore')

class Dataset_Base(Dataset):
    def __init__(self):
        self.texts = []
        self.num_feature = 0

    def get_text(self, index):
        if isinstance(index, torch.Tensor):
            index = index.cpu().numpy()
        return [self.texts[int(i)] for i in index]

class Dataset_Weather(Dataset_Base):
    def __init__(self, root_path, file_list=None, limit_size=None, flag=None, args=None):
        super().__init__()
        self.seq_len = 24
        self.pred_len = 1
        
        self.max_seq_len = self.seq_len
        self.num_feature = 5
        self.class_names = ['not rain', 'rain']

        if flag is None:
            flag = 'TRAIN'
        self.flag = flag.upper() if isinstance(flag, str) else flag
        
        if '_' in root_path:
            self.city = root_path.split('_')[-1]
        else:
            self.city = root_path.split('/')[-1] if '/' in root_path else root_path

        possible_paths = [
            os.path.join(args.data_root, 'weather') if getattr(args, 'data_root', None) else None,
            os.path.join('dataset', 'weather'),
            os.path.join('..', 'dataset', 'weather'),
            os.path.join(root_path, '..', '..', 'dataset', 'weather') if root_path else None,
            './dataset/weather'
        ]
        self.data_path = None
        for path in possible_paths:
            if path and os.path.exists(path):
                self.data_path = path
                break
        if self.data_path is None:
            self.data_path = os.path.join('..', 'dataset', 'weather')
        
        self.__read_data__()

        self.feature_df = pd.DataFrame(np.zeros((1, self.num_feature)))

    def __read_data__(self):
        with open(os.path.join(self.data_path, 'indices.pkl'), 'rb') as f:
            self.indices = pkl.load(f)
        
        with open(os.path.join(self.data_path, f'time_series_{self.city}.pkl'), 'rb') as f:
            self.time_series = torch.from_numpy(pkl.load(f))
        
        print(f'Loading {self.city} dataset...')
        with open(os.path.join(self.data_path, f'rain_{self.city}.pkl'), 'rb') as f:
            self.rain = torch.tensor(pkl.load(f))

        self.texts = []
        for i in self.indices:
            txt_path = os.path.join(self.data_path, 'gpt_summary', f'{self.city}_{i}.txt')
            if os.path.exists(txt_path):
                with open(txt_path, 'r', encoding='utf-8') as f:
                    self.texts.append(f.read().strip())
            else:
                self.texts.append("")

        data_size = len(self.indices)
        num_train = int(data_size * 0.6)
        num_test = int(data_size * 0.2)
        num_vali = data_size - num_train - num_test

        self.seq_len_day = self.seq_len // 24
        
        if self.flag == 'TRAIN':
            self.idx = np.arange(num_train - self.seq_len_day)
        elif self.flag == 'VAL':
            self.idx = np.arange(num_train - self.seq_len_day, num_train + num_vali - self.seq_len_day)
        elif self.flag == 'TEST':
            self.idx = np.arange(num_train + num_vali - self.seq_len_day, num_train + num_vali + num_test - self.seq_len_day)
        elif self.flag == 'ALL':
            self.idx = np.arange(num_train + num_vali + num_test - self.seq_len_day)

        test_idx=np.arange(num_train + num_vali - self.seq_len_day, num_train + num_vali + num_test - self.seq_len_day)

        self.llm_preds = None
        self.test_idx_to_llm_idx = {}
        
        if self.flag == 'TEST':
            llm_predictions = []
            actual_index_to_test_idx = {}
            for _i in test_idx:
                actual_idx = self.indices[_i]
                actual_index_to_test_idx[actual_idx] = _i

            llm_idx = 0
            for i in actual_index_to_test_idx:
                file_path = os.path.join(self.data_path, 'gpt_predict_in-context', f'{self.city}_k5_{i}_ref.txt')
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip().lower()
                    if 'not rain' in content:
                        llm_predictions.append(0)
                    elif 'rain' in content:
                        llm_predictions.append(1)
                    else:
                        llm_predictions.append(0)

                test_idx_val = actual_index_to_test_idx[i]
                self.test_idx_to_llm_idx[test_idx_val] = llm_idx
                llm_idx += 1
            
            self.llm_preds = torch.tensor(llm_predictions)

        class_train = self.rain[np.arange(self.seq_len_day, num_train)]
        self.class_freq = np.bincount(class_train)

    def instance_norm(self, case):
        mean = case.mean(0, keepdim=True)
        case = case - mean
        stdev = torch.sqrt(torch.var(case, dim=0, keepdim=True, unbiased=False) + 1e-5)
        case /= stdev
        return case

    def __getitem__(self, index):
        i = self.idx[index]
        s = self.indices[i]
        
        seq_x_time = self.time_series[s:s+self.seq_len]
        seq_y = self.rain[i+self.pred_len]
        
        seq_x_time = self.instance_norm(seq_x_time)
        seq_y = seq_y.unsqueeze(0)

        padding_mask = torch.ones(self.seq_len, dtype=torch.int)

        if self.flag == 'TEST' and self.llm_preds is not None and i in self.test_idx_to_llm_idx:
            llm_idx = self.test_idx_to_llm_idx[i]
            seq_y_llm = self.llm_preds[llm_idx]
        else:
            seq_y_llm = torch.tensor(0)

        return seq_x_time, seq_y, padding_mask, i ,seq_y_llm

    def __len__(self):
        return len(self.idx)

class Dataset_Finance(Dataset_Base):
    def __init__(self, root_path, file_list=None, limit_size=None, flag=None, args=None):
        super().__init__()
        self.seq_len = 20
        self.pred_len = 1
        
        self.max_seq_len = self.seq_len
        self.num_feature = 9
        self.class_names = ['decrease', 'increase', 'neutral']

        if flag is None:
            flag = 'TRAIN'
        self.flag = flag.upper() if isinstance(flag, str) else flag
        
        if '_' in root_path:
            self.indicator = root_path.split('_')[-1]
        else:
            self.indicator = root_path.split('/')[-1] if '/' in root_path else root_path

        possible_paths = [
            os.path.join(args.data_root, 'finance') if getattr(args, 'data_root', None) else None,
            os.path.join('dataset', 'finance'),
            os.path.join('..', 'dataset', 'finance'),
            os.path.join(root_path, '..', '..', 'dataset', 'finance') if root_path else None,
            './dataset/finance'
        ]
        self.data_path = None
        for path in possible_paths:
            if path and os.path.exists(path):
                self.data_path = path
                break
        if self.data_path is None:
            self.data_path = os.path.join('..', 'dataset', 'finance')
        
        self.__read_data__()
        self.feature_df = pd.DataFrame(np.zeros((1, self.num_feature)))

    def __read_data__(self):
        with open(os.path.join(self.data_path, 'indices.pkl'), 'rb') as f:
            self.indices = pkl.load(f)
        
        with open(os.path.join(self.data_path, f'time_series.pkl'), 'rb') as f:
            self.time_series = torch.from_numpy(pkl.load(f)[:,1:].astype(np.float64))
            
        with open(os.path.join(self.data_path, f'labels_{self.indicator}.pkl'), 'rb') as f:
            self.labels = torch.tensor(pkl.load(f))

        self.texts = []
        for i in self.indices:
            txt_path = os.path.join(self.data_path, 'gpt_summary', f'{i}.txt')
            if os.path.exists(txt_path):
                with open(txt_path, 'r', encoding='utf-8') as f:
                    self.texts.append(f.read().strip())
            else:
                self.texts.append("")

        data_size = len(self.indices)
        num_train = int(data_size * 0.6)
        num_test = int(data_size * 0.2)
        num_vali = data_size - num_train - num_test
        
        if self.flag == 'TRAIN':
            self.idx = np.arange(num_train)
        elif self.flag == 'VAL':
            self.idx = np.arange(num_train, num_train + num_vali)
        elif self.flag == 'TEST':
            self.idx = np.arange(num_train + num_vali, num_train + num_vali + num_test)
        elif self.flag == 'ALL':
            self.idx = np.arange(num_train + num_vali + num_test)

        test_idx=np.arange(num_train + num_vali, num_train + num_vali + num_test)

        self.llm_preds = None
        self.test_idx_to_llm_idx = {}
        
        if self.flag == 'TEST':
            llm_predictions = []
            actual_index_to_test_idx = {}
            for _i in test_idx:
                actual_idx = self.indices[_i]
                actual_index_to_test_idx[actual_idx] = _i

            llm_idx = 0
            for i in actual_index_to_test_idx:
                file_path = os.path.join(self.data_path, 'gpt_predict_in-context', f'k5_{i}_{self.indicator}_ref.txt')
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip().lower()

                    if 'increase' in content:
                        llm_predictions.append(2)
                    elif 'decrease' in content:
                        llm_predictions.append(0)
                    elif 'neutral' in content:
                        llm_predictions.append(1)
                    else:
                        llm_predictions.append(0)

                test_idx_val = actual_index_to_test_idx[i]
                self.test_idx_to_llm_idx[test_idx_val] = llm_idx
                llm_idx += 1
            
            self.llm_preds = torch.tensor(llm_predictions)
            
        class_train = self.labels[np.arange(1, num_train)]
        self.class_freq = np.bincount(class_train)

    def instance_norm(self, case):
        mean = case.mean(0, keepdim=True)
        case = case - mean
        stdev = torch.sqrt(torch.var(case, dim=0, keepdim=True, unbiased=False) + 1e-5)
        case /= stdev
        return case

    def __getitem__(self, index):
        i = self.idx[index]
        seq_x_time = self.time_series[i:i+self.seq_len]
        seq_y = self.labels[i]
        
        seq_x_time = self.instance_norm(seq_x_time)
        seq_y = seq_y.unsqueeze(0)
        
        padding_mask = torch.ones(self.seq_len, dtype=torch.int)

        if self.flag == 'TEST' and self.llm_preds is not None and i in self.test_idx_to_llm_idx:
            llm_idx = self.test_idx_to_llm_idx[i]
            seq_y_llm = self.llm_preds[llm_idx]
        else:
            seq_y_llm = torch.tensor(0)
        
        return seq_x_time, seq_y, padding_mask, i,seq_y_llm

    def __len__(self):
        return len(self.idx)

class Dataset_Healthcare(Dataset_Base):
    def __init__(self, root_path, file_list=None, limit_size=None, flag=None, args=None):
        super().__init__()
        self.seq_len = 20
        self.pred_len = 1
        
        self.max_seq_len = self.seq_len
        self.class_names = ['exceed', 'not exceed']

        if flag is None:
            flag = 'TRAIN'
        self.flag = flag.upper() if isinstance(flag, str) else flag
        
        if '_' in root_path:
            self.indicator = root_path.split('_')[-1]
        else:
            self.indicator = root_path.split('/')[-1] if '/' in root_path else root_path
        
        if self.indicator == 'mortality':
            self.num_feature = 4
        elif self.indicator == 'positive':
            self.num_feature = 6
        else:
            self.num_feature = 4

        possible_paths = [
            os.path.join(args.data_root, 'healthcare') if getattr(args, 'data_root', None) else None,
            os.path.join('dataset', 'healthcare'),
            os.path.join('..', 'dataset', 'healthcare'),
            os.path.join(root_path, '..', '..', 'dataset', 'healthcare') if root_path else None,
            './dataset/healthcare'
        ]
        self.data_path = None
        for path in possible_paths:
            if path and os.path.exists(path):
                self.data_path = path
                break
        if self.data_path is None:
            self.data_path = os.path.join('..', 'dataset', 'illness')
        
        self.__read_data__()
        self.feature_df = pd.DataFrame(np.zeros((1, self.num_feature)))

    def __read_data__(self):
        with open(os.path.join(self.data_path, f'indices_{self.indicator}.pkl'), 'rb') as f:
            self.indices = pkl.load(f)
        
        with open(os.path.join(self.data_path, f'time_series_{self.indicator}.pkl'), 'rb') as f:
            self.time_series = torch.from_numpy(pkl.load(f)[:,1:].astype(np.float64))
            
        with open(os.path.join(self.data_path, f'labels_{self.indicator}.pkl'), 'rb') as f:
            self.labels = torch.tensor(pkl.load(f))
            
        self.texts = []
        for i in self.indices:
            txt_path = os.path.join(self.data_path, 'gpt_summary', f'{i}_{self.indicator}.txt')
            if os.path.exists(txt_path):
                with open(txt_path, 'r', encoding='utf-8') as f:
                    self.texts.append(f.read().strip())
            else:
                self.texts.append("")
        
        data_size = len(self.indices)
        num_train = int(data_size * 0.6)
        num_test = int(data_size * 0.2)
        num_vali = data_size - num_train - num_test
        
        if self.flag == 'TRAIN':
            self.idx = np.arange(num_train)
        elif self.flag == 'VAL':
            self.idx = np.arange(num_train, num_train + num_vali)
        elif self.flag == 'TEST':
            self.idx = np.arange(num_train + num_vali, num_train + num_vali + num_test)
        elif self.flag == 'ALL':
            self.idx = np.arange(num_train + num_vali + num_test)

        test_idx=np.arange(num_train + num_vali, num_train + num_vali + num_test)

        self.llm_preds = None
        self.test_idx_to_llm_idx = {}
        
        if self.flag == 'TEST':
            llm_predictions = []
            actual_index_to_test_idx = {}
            for _i in test_idx:
                actual_idx = self.indices[_i]
                actual_index_to_test_idx[actual_idx] = _i

            llm_idx = 0
            for i in actual_index_to_test_idx:
                file_path = os.path.join(self.data_path, 'gpt_predict_in-context', f'k5_{i}_{self.indicator}_ref.txt')
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip().lower()
                    if 'not exceed' in content:
                        llm_predictions.append(0)
                    elif 'exceed' in content:
                        llm_predictions.append(1)
                    else:
                        llm_predictions.append(0)

                test_idx_val = actual_index_to_test_idx[i]
                self.test_idx_to_llm_idx[test_idx_val] = llm_idx
                llm_idx += 1
            
            self.llm_preds = torch.tensor(llm_predictions)
            
        class_train = self.labels[np.arange(1, num_train)]
        self.class_freq = np.bincount(class_train)

    def instance_norm(self, case):
        mean = case.mean(0, keepdim=True)
        case = case - mean
        stdev = torch.sqrt(torch.var(case, dim=0, keepdim=True, unbiased=False) + 1e-5)
        case /= stdev
        return case

    def __getitem__(self, index):
        i = self.idx[index]
        seq_x_time = self.time_series[i:i+self.seq_len]
        seq_y = self.labels[i]
        
        seq_x_time = self.instance_norm(seq_x_time)
        seq_y = seq_y.unsqueeze(0)
        
        padding_mask = torch.ones(self.seq_len, dtype=torch.int)

        if self.flag == 'TEST' and self.llm_preds is not None and i in self.test_idx_to_llm_idx:
            llm_idx = self.test_idx_to_llm_idx[i]
            seq_y_llm = self.llm_preds[llm_idx]
        else:
            seq_y_llm = torch.tensor(0)
        
        return seq_x_time, seq_y, padding_mask,i,seq_y_llm

    def __len__(self):
        return len(self.idx)
