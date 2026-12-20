from dataclasses import dataclass
from typing import List


@dataclass
class HealthcareDataConfig:
    indicator: str = "mortality"  # Healthcare indicator name (e.g., mortality, positive)
    lag: int = 3  # Number of previous time steps to consider for causality
    num_nodes: int = 5  # Number of healthcare variables (excluding date column) + label
    # For mortality: 4 variables  + 1 label = 5
    # For positive: 6 variables + 1 label = 7
    nx: int = 1  # Healthcare data doesn't have spatial dimensions
    ny: int = 1
    num_variates: int = 5  # Number of healthcare variables (excluding date column) + label
    seq_len: int = 20  # 20 time steps
    
    # Data preprocessing
    normalize: bool = True

