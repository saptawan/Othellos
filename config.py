# config.py
"""
Simple configuration for Othello Glimpse Model.
Edit values directly in this file to change model behavior.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    """All model and training configuration in one place."""
    
    # === Model Architecture ===
    embed_dim: int = 128          # Size of token embeddings
    n_heads: int = 4              # Number of attention heads
    n_layers: int = 2             # Number of transformer layers
    mlp_ratio: int = 2            # MLP hidden size = embed_dim * mlp_ratio
    dropout: float = 0.1          # Dropout rate
    
    # Glimpse settings
    num_glimpses: int = 1         # Number of glimpses per step (K)
    glimpse_size: Tuple[int, int] = (3, 3)  # Size of each glimpse window
    max_steps: int = 10           # Maximum attention steps (T)
    conf_threshold: float = 0.85  # Early stopping threshold
    
    # === Training ===
    batch_size: int = 64
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    warmup_steps: int = 1000
    gradient_clip: float = 1.0
    
    # Loss weights
    policy_weight: float = 1.0
    value_weight: float = 0.5
    
    # === Data ===
    validation_split: float = 0.1
    value_scale: float = 64.0     # Normalize game values by this
    
    # === Logging ===
    log_every: int = 100          # Log every N steps
    eval_every: int = 500         # Evaluate every N steps
    save_every: int = 5000        # Save checkpoint every N steps
    
    # === Device ===
    device: str = "cuda"          # "cuda" or "cpu"


def get_config() -> Config:
    """Get the configuration."""
    return Config()