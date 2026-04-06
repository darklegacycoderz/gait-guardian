"""
Step 4: Bidirectional LSTM model with multi-task heads for gait analysis.

Architecture:
    Keypoints (batch, 130, 34) → BiLSTM (2-layer, hidden=128)
    → Last hidden state (256-dim) + Tabular features (11-dim)
    → FC layers → binary_head (normal/abnormal) + severity_head (0-4)
"""

import torch
import torch.nn as nn

from src.config import (
    NUM_KEYPOINTS, KEYPOINT_DIM, NUM_TABULAR_FEATURES,
    HIDDEN_SIZE, NUM_LSTM_LAYERS, DROPOUT, BIDIRECTIONAL,
    NUM_SEVERITY_CLASSES,
)


class GaitLSTM(nn.Module):
    def __init__(
        self,
        input_size=NUM_KEYPOINTS * KEYPOINT_DIM,   # 34
        hidden_size=HIDDEN_SIZE,                     # 128
        num_layers=NUM_LSTM_LAYERS,                  # 2
        dropout=DROPOUT,                             # 0.3
        bidirectional=BIDIRECTIONAL,                  # True
        num_tabular=NUM_TABULAR_FEATURES,            # 11
        num_severity_classes=NUM_SEVERITY_CLASSES,    # 3
        use_tabular=True,                            # Ablation: disable tabular fusion
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.use_tabular = use_tabular

        # LSTM encoder for keypoint sequences
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_size * self.num_directions  # 256

        # Shared feature extractor after LSTM + tabular fusion
        fused_dim = lstm_out_dim + (num_tabular if use_tabular else 0)
        self.shared_fc = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Task-specific heads
        self.binary_head = nn.Linear(64, 1)
        self.severity_head = nn.Linear(64, num_severity_classes)

    def forward(self, keypoints, tabular):
        """
        Args:
            keypoints: (batch, seq_len, 34) - keypoint sequences
            tabular:   (batch, 11) - tabular gait features

        Returns:
            binary_logits:   (batch, 1) - raw logits for binary classification
            severity_logits: (batch, N) - raw logits for severity classification
        """
        # LSTM encoding
        lstm_out, (h_n, _) = self.lstm(keypoints)
        # h_n shape: (num_layers * num_directions, batch, hidden_size)

        # Get final hidden state from both directions of last layer
        if self.bidirectional:
            h_forward = h_n[-2]   # (batch, hidden_size)
            h_backward = h_n[-1]  # (batch, hidden_size)
            lstm_features = torch.cat([h_forward, h_backward], dim=1)  # (batch, 256)
        else:
            lstm_features = h_n[-1]  # (batch, hidden_size)

        # Fuse with tabular features (or skip if ablated)
        if self.use_tabular:
            fused = torch.cat([lstm_features, tabular], dim=1)
        else:
            fused = lstm_features

        # Shared layers
        shared = self.shared_fc(fused)  # (batch, 64)

        # Task heads
        binary_logits = self.binary_head(shared)
        severity_logits = self.severity_head(shared)

        return binary_logits, severity_logits


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    model = GaitLSTM()
    total, trainable = count_parameters(model)
    print(f"Model: GaitLSTM")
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
