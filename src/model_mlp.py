"""
Multi-Layer Perceptron (MLP) for gait analysis.

Architecture:
    Statistical features (351-dim) → FC layers → binary_head + severity_head

Unlike BiLSTM/1D-CNN, MLP does NOT use raw temporal sequences.
It operates on the same statistical features as RF/XGBoost/SVM,
but as a neural network with learnable non-linear transformations.

This bridges the gap between traditional ML and deep sequential models,
answering: "Does a neural network help even without temporal modeling?"

Usage:
    from src.model_mlp import GaitMLP
    model = GaitMLP(input_dim=351)
"""

import torch
import torch.nn as nn

from src.config import DROPOUT, NUM_SEVERITY_CLASSES


class GaitMLP(nn.Module):
    def __init__(
        self,
        input_dim=351,  # 340 statistical + 11 tabular
        hidden_dims=(256, 128, 64),
        dropout=DROPOUT,
        num_severity_classes=NUM_SEVERITY_CLASSES,
    ):
        super().__init__()

        # Build hidden layers dynamically
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        self.feature_extractor = nn.Sequential(*layers)

        # Task-specific heads
        self.binary_head = nn.Linear(prev_dim, 1)
        self.severity_head = nn.Linear(prev_dim, num_severity_classes)

    def forward(self, features):
        """
        Args:
            features: (batch, 351) combined statistical + tabular features

        Returns:
            binary_logits:   (batch, 1)
            severity_logits: (batch, N)
        """
        shared = self.feature_extractor(features)
        binary_logits = self.binary_head(shared)
        severity_logits = self.severity_head(shared)
        return binary_logits, severity_logits


if __name__ == "__main__":
    model = GaitMLP(input_dim=351)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: GaitMLP")
    print(f"  Total parameters:     {total:,}")
    print(f"  Trainable parameters: {trainable:,}")
    print(f"\nArchitecture:\n{model}")

    # Test forward pass
    batch = 4
    x = torch.randn(batch, 351)
    b_logits, s_logits = model(x)
    print(f"\nTest forward pass (batch={batch}):")
    print(f"  binary_logits:   {b_logits.shape}")
    print(f"  severity_logits: {s_logits.shape}")
