"""Exact Day 3 architecture: a small handwritten-digit classifier."""
import torch
from torch import nn


def build_model(config: dict) -> nn.Module:
    """Rebuild the architecture before loading saved learned weights."""
    return nn.Sequential(
        nn.Linear(int(config['input_size']), int(config['hidden_size'])),
        nn.ReLU(),
        nn.Linear(int(config['hidden_size']), int(config['num_classes'])),
    )
