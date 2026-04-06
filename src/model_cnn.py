"""
1D Convolutional Neural Network for gait analysis.

Architecture:
    Keypoints (batch, 130, 34) → Conv1D blocks → Global Avg/Max Pool
    → Concat with tabular (11-dim) → FC layers
    → binary_head + severity_head

1D-CNN captures local temporal patterns (e.g., a stumble or hesitation)
rather than long-range dependencies like LSTM.

Usage:
    from src.model_cnn import GaitCNN1D
    model = GaitCNN1D()
"""

import torch
import torch.nn as nn

from src.config import (
    NUM_KEYPOINTS, KEYPOINT_DIM, NUM_TABULAR_FEATURES,
    DROPOUT, NUM_SEVERITY_CLASSES,
)


class ConvBlock(nn.Module):
    """Conv1D → BatchNorm → ReLU → Dropout block."""

    def __init__(self, in_channels, out_channels, kernel_size=3, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class GaitCNN1D(nn.Module):
    def __init__(
        self,
        input_channels=NUM_KEYPOINTS * KEYPOINT_DIM,  # 34
        num_tabular=NUM_TABULAR_FEATURES,              # 11
        dropout=DROPOUT,
        num_severity_classes=NUM_SEVERITY_CLASSES,
        use_tabular=True,
        initial_filters=64,                            # Tunable: first conv layer filters
        kernel_size=7,                                 # Tunable: first conv layer kernel size
        num_blocks=3,                                  # Tunable: number of conv block pairs (2, 3, or 4)
    ):
        super().__init__()
        self.use_tabular = use_tabular

        # Build conv layers dynamically based on hyperparameters
        # Conv1D expects (batch, channels, seq_len) so we'll transpose
        layers = []
        in_ch = input_channels
        out_ch = initial_filters
        ks = kernel_size

        for block_idx in range(num_blocks):
            layers.append(ConvBlock(in_ch, out_ch, kernel_size=ks, dropout=dropout))
            in_ch = out_ch
            # Last block reduces channels to 128 for dimensionality reduction
            if block_idx == num_blocks - 1:
                next_ch = min(out_ch, 128)
            else:
                next_ch = min(out_ch * 2, 256)
            ks2 = max(ks - 2, 3)  # Shrink kernel as we go deeper
            layers.append(ConvBlock(in_ch, next_ch, kernel_size=ks2, dropout=dropout))
            layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
            in_ch = next_ch
            out_ch = next_ch
            ks = ks2

        final_ch = in_ch
        self.conv_layers = nn.Sequential(*layers)

        # Global pooling: concatenate avg and max pooling
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)

        pool_dim = final_ch * 2  # avg + max
        fused_dim = pool_dim + (num_tabular if use_tabular else 0)

        # Shared FC layers
        self.shared_fc = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Task heads
        self.binary_head = nn.Linear(64, 1)
        self.severity_head = nn.Linear(64, num_severity_classes)

    def forward(self, keypoints, tabular):
        """
        Args:
            keypoints: (batch, seq_len, 34)
            tabular:   (batch, 11)

        Returns:
            binary_logits:   (batch, 1)
            severity_logits: (batch, N)
        """
        # Transpose for Conv1D: (batch, 34, seq_len)
        x = keypoints.transpose(1, 2)

        # Convolutional feature extraction
        x = self.conv_layers(x)  # (batch, 128, ~32)

        # Global pooling
        avg_pool = self.global_avg_pool(x).squeeze(-1)  # (batch, 128)
        max_pool = self.global_max_pool(x).squeeze(-1)   # (batch, 128)
        cnn_features = torch.cat([avg_pool, max_pool], dim=1)  # (batch, 256)

        # Fuse with tabular
        if self.use_tabular:
            fused = torch.cat([cnn_features, tabular], dim=1)
        else:
            fused = cnn_features

        # Shared FC
        shared = self.shared_fc(fused)

        # Task heads
        binary_logits = self.binary_head(shared)
        severity_logits = self.severity_head(shared)

        return binary_logits, severity_logits


if __name__ == "__main__":
    model = GaitCNN1D()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: GaitCNN1D")
    print(f"  Total parameters:     {total:,}")
    print(f"  Trainable parameters: {trainable:,}")
    print(f"\nArchitecture:\n{model}")

    # Test forward pass
    batch = 4
    kp = torch.randn(batch, 130, 34)
    tab = torch.randn(batch, 11)
    b_logits, s_logits = model(kp, tab)
    print(f"\nTest forward pass (batch={batch}):")
    print(f"  binary_logits:   {b_logits.shape}")
    print(f"  severity_logits: {s_logits.shape}")
