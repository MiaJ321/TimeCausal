from dataclasses import dataclass
from typing import List


@dataclass
class FinanceDataConfig:
    """Data configuration for finance data"""
    # Finance dataset params
    indicator: str = "Nikkei"
    lag: int = 3  # Number of previous time steps to consider for causality
    num_nodes: int = 9  # 9 financial variables (excluding date column)
    nx: int = 1  # Finance data doesn't have spatial dimensions
    ny: int = 1
    num_variates: int = 9  # 9 financial variables (excluding date column)
    seq_len: int = 20  # 20 time steps
    
    # Data preprocessing
    normalize: bool = True

