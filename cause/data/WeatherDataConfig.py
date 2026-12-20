from dataclasses import dataclass
from typing import List


@dataclass
class WeatherDataConfig:
    city: str = "ny"  # hs (Houston), ny (New York)
    lag: int = 3  # Number of previous time steps to consider for causality
    num_nodes: int = 6  # 5 weather variables + rain
    nx: int = 1  # Weather data doesn't have spatial dimensions like SST
    ny: int = 1
    num_variates: int = 6  # 5 weather variables + rain
    seq_len: int = 24  # 24 hours
    
    # Data preprocessing
    normalize: bool = True
