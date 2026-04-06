"""
Step 3: PyTorch Dataset and DataLoader for gait analysis.

Supports:
    - Online data augmentation for training set
    - Class weight computation for imbalanced labels
    - Standard and cross-validation data loading

Usage:
    from src.dataset import create_dataloaders
    train_loader, val_loader, test_loader = create_dataloaders()
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.config import (
    KEYPOINTS_NPY, TABULAR_NPY, BINARY_LABELS_NPY,
    SEVERITY_LABELS_NPY, SPLIT_INDICES_NPY, BATCH_SIZE,
    AUGMENTATION_ENABLED, AUGMENT_FACTOR, NUM_SEVERITY_CLASSES,
)
from src.augment import augment_keypoint_sequence


class GaitDataset(Dataset):
    """Dataset for gait keypoint sequences with tabular features and multi-task labels."""

    def __init__(self, keypoints, tabular, binary_labels, severity_labels, augment=False):
        """
        Args:
            keypoints:       (N, 130, 34) keypoint sequences
            tabular:         (N, 11) tabular gait features
            binary_labels:   (N,) binary labels
            severity_labels: (N,) severity class labels
            augment:         If True, apply online augmentation (training only)
        """
        self.keypoints = keypoints.astype(np.float32)
        self.tabular = torch.FloatTensor(tabular)
        self.binary_labels = torch.FloatTensor(binary_labels)
        self.severity_labels = torch.LongTensor(severity_labels)
        self.augment = augment
        self.augment_factor = AUGMENT_FACTOR if augment else 1

    def __len__(self):
        return len(self.binary_labels) * self.augment_factor

    def __getitem__(self, idx):
        # Map augmented index back to real sample
        real_idx = idx % len(self.binary_labels)
        is_augmented = idx >= len(self.binary_labels)

        kp = self.keypoints[real_idx]  # (130, 34)

        # Apply augmentation for non-original copies
        if is_augmented and self.augment:
            kp = augment_keypoint_sequence(kp)

        return {
            "keypoints": torch.FloatTensor(kp),
            "tabular": self.tabular[real_idx],
            "binary_label": self.binary_labels[real_idx],
            "severity_label": self.severity_labels[real_idx],
        }


def compute_class_weights(labels, num_classes):
    """Compute inverse-frequency class weights for imbalanced labels.

    Args:
        labels:      numpy array of class labels (-1 means invalid/missing)
        num_classes: total number of classes

    Returns:
        torch.FloatTensor of shape (num_classes,)
    """
    valid = labels[labels >= 0]
    if len(valid) == 0:
        return torch.ones(num_classes)

    counts = np.bincount(valid, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.FloatTensor(weights)


def compute_binary_pos_weight(labels):
    """Compute positive class weight for BCEWithLogitsLoss.

    Returns:
        torch.FloatTensor scalar (num_neg / num_pos)
    """
    num_pos = (labels == 1).sum()
    num_neg = (labels == 0).sum()
    if num_pos == 0:
        return torch.tensor(1.0)
    return torch.FloatTensor([num_neg / num_pos])


def create_dataloaders(batch_size=BATCH_SIZE, num_workers=0):
    """Create train/val/test DataLoaders from preprocessed .npy files.

    Training set uses online augmentation if AUGMENTATION_ENABLED is True.
    """
    X_kp = np.load(KEYPOINTS_NPY)
    X_tab = np.load(TABULAR_NPY)
    y_bin = np.load(BINARY_LABELS_NPY)
    y_sev = np.load(SEVERITY_LABELS_NPY)

    splits = np.load(SPLIT_INDICES_NPY)
    train_idx = splits["train"]
    val_idx = splits["val"]
    test_idx = splits["test"]

    train_ds = GaitDataset(
        X_kp[train_idx], X_tab[train_idx], y_bin[train_idx], y_sev[train_idx],
        augment=AUGMENTATION_ENABLED,
    )
    val_ds = GaitDataset(X_kp[val_idx], X_tab[val_idx], y_bin[val_idx], y_sev[val_idx])
    test_ds = GaitDataset(X_kp[test_idx], X_tab[test_idx], y_bin[test_idx], y_sev[test_idx])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    orig_size = len(train_idx)
    aug_size = len(train_ds)
    print(f"DataLoaders created: train={aug_size} ({orig_size} original + "
          f"{aug_size - orig_size} augmented), val={len(val_ds)}, test={len(test_ds)}")

    return train_loader, val_loader, test_loader


def create_fold_dataloaders(X_kp, X_tab, y_bin, y_sev, train_idx, val_idx,
                            batch_size=BATCH_SIZE, num_workers=0):
    """Create DataLoaders for a single cross-validation fold.

    Args:
        X_kp, X_tab, y_bin, y_sev: full dataset arrays
        train_idx, val_idx:         fold indices
        batch_size, num_workers:    DataLoader settings

    Returns:
        train_loader, val_loader
    """
    train_ds = GaitDataset(
        X_kp[train_idx], X_tab[train_idx], y_bin[train_idx], y_sev[train_idx],
        augment=AUGMENTATION_ENABLED,
    )
    val_ds = GaitDataset(
        X_kp[val_idx], X_tab[val_idx], y_bin[val_idx], y_sev[val_idx],
        augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader
