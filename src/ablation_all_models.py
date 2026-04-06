"""
Comprehensive Ablation Study for ALL models.

Part 1 - Deep Learning Architectural Ablation (BiLSTM, 1D-CNN, MLP):
    Tests what happens when you remove components from each DL model.

Part 2 - Feature Ablation (all 6 models):
    Tests which feature groups matter by removing them one at a time.

Feature Groups:
    - Tabular features (gait parameters: step length, cadence, velocity, etc.)
    - Positional features (mean/std/min/max/range of joint positions)
    - Velocity features (vel_mean, vel_std, vel_max of joint movements)
    - Acceleration features (acc_mean, acc_std of joint movements)
    - Upper body keypoints (nose, eyes, ears, shoulders, elbows, wrists)
    - Lower body keypoints (hips, knees, ankles)

Usage:
    python -m src.ablation_all_models
    python -m src.ablation_all_models --epochs 60
"""

import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    MODEL_DIR, RESULTS_DIR,
    KEYPOINTS_NPY, TABULAR_NPY, BINARY_LABELS_NPY, SEVERITY_LABELS_NPY,
    SPLIT_INDICES_NPY, TABULAR_FEATURE_COLS,
    LEARNING_RATE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE,
    SEVERITY_LOSS_WEIGHT, NUM_SEVERITY_CLASSES, BATCH_SIZE,
    HIDDEN_SIZE, DROPOUT, RANDOM_SEED,
)
from src.dataset import (
    GaitDataset, compute_class_weights, compute_binary_pos_weight,
)
from src.model import GaitLSTM
from src.model_cnn import GaitCNN1D
from src.model_mlp import GaitMLP
from src.feature_engineering import extract_statistical_features, combine_features
from src.model_traditional import train_and_evaluate_traditional


# ══════════════════════════════════════════════════════════════════════════════
# PART 1: Deep Learning Architectural Ablation
# ══════════════════════════════════════════════════════════════════════════════

# ─── BiLSTM Ablation Variants ────────────────────────────────────────────────
BILSTM_VARIANTS = {
    "Full Model": {
        "use_tabular": True, "augment": True, "bidirectional": True,
        "num_layers": 2, "class_weighting": True,
    },
    "- Tabular": {
        "use_tabular": False, "augment": True, "bidirectional": True,
        "num_layers": 2, "class_weighting": True,
    },
    "- Augmentation": {
        "use_tabular": True, "augment": False, "bidirectional": True,
        "num_layers": 2, "class_weighting": True,
    },
    "- Bidirectional": {
        "use_tabular": True, "augment": True, "bidirectional": False,
        "num_layers": 2, "class_weighting": True,
    },
    "- Deep (1 layer)": {
        "use_tabular": True, "augment": True, "bidirectional": True,
        "num_layers": 1, "class_weighting": True,
    },
    "- Class Weighting": {
        "use_tabular": True, "augment": True, "bidirectional": True,
        "num_layers": 2, "class_weighting": False,
    },
}

# ─── 1D-CNN Ablation Variants ────────────────────────────────────────────────
CNN_VARIANTS = {
    "Full Model": {
        "use_tabular": True, "augment": True, "class_weighting": True,
    },
    "- Tabular": {
        "use_tabular": False, "augment": True, "class_weighting": True,
    },
    "- Augmentation": {
        "use_tabular": True, "augment": False, "class_weighting": True,
    },
    "- Class Weighting": {
        "use_tabular": True, "augment": True, "class_weighting": False,
    },
}

# ─── MLP Ablation Variants ───────────────────────────────────────────────────
MLP_VARIANTS = {
    "Full (256-128-64)": {"hidden_dims": (256, 128, 64), "dropout": DROPOUT},
    "Shallow (128-64)": {"hidden_dims": (128, 64), "dropout": DROPOUT},
    "Deep (512-256-128-64)": {"hidden_dims": (512, 256, 128, 64), "dropout": DROPOUT},
    "No Dropout": {"hidden_dims": (256, 128, 64), "dropout": 0.0},
    "High Dropout (0.5)": {"hidden_dims": (256, 128, 64), "dropout": 0.5},
}


# ═══════════════════════════════════════════════════════════════════════════════
# Training Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def reset_seeds():
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(RANDOM_SEED)


def eval_metrics(bin_probs, bin_labels, sev_preds, sev_labels):
    """Compute evaluation metrics from predictions."""
    bin_preds = (bin_probs > 0.5).astype(int)
    results = {
        "binary_accuracy": round(float(accuracy_score(bin_labels, bin_preds)), 4),
        "binary_f1": round(float(f1_score(bin_labels, bin_preds, zero_division=0)), 4),
    }
    try:
        results["binary_auc_roc"] = round(float(roc_auc_score(bin_labels, bin_probs)), 4)
    except ValueError:
        results["binary_auc_roc"] = 0.0

    sev_mask = sev_labels >= 0
    if sev_mask.any():
        results["severity_accuracy"] = round(float(accuracy_score(sev_labels[sev_mask], sev_preds[sev_mask])), 4)
        results["severity_f1"] = round(float(f1_score(sev_labels[sev_mask], sev_preds[sev_mask], average="weighted", zero_division=0)), 4)
    else:
        results["severity_accuracy"] = 0.0
        results["severity_f1"] = 0.0

    return results


def train_seq_model(model, train_loader, val_loader, test_loader,
                    y_bin_train, y_sev_train, class_weighting, args, device):
    """Train a sequential DL model (BiLSTM or 1D-CNN) and return test metrics."""
    if class_weighting:
        pos_weight = compute_binary_pos_weight(y_bin_train).to(device)
        bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        sev_weights = compute_class_weights(y_sev_train, NUM_SEVERITY_CLASSES).to(device)
        ce_fn = nn.CrossEntropyLoss(weight=sev_weights, ignore_index=-1)
    else:
        bce_fn = nn.BCEWithLogitsLoss()
        ce_fn = nn.CrossEntropyLoss(ignore_index=-1)

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        total_loss, n = 0, 0
        for batch in train_loader:
            kp = batch["keypoints"].to(device)
            tab = batch["tabular"].to(device)
            y_bin = batch["binary_label"].to(device)
            y_sev = batch["severity_label"].to(device)

            optimizer.zero_grad()
            bin_logits, sev_logits = model(kp, tab)
            loss = bce_fn(bin_logits.squeeze(1), y_bin)
            sev_mask = y_sev >= 0
            if sev_mask.any():
                loss += args.alpha * ce_fn(sev_logits[sev_mask], y_sev[sev_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * kp.size(0)
            n += kp.size(0)

        # Validate
        model.eval()
        val_loss, n_val = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                kp = batch["keypoints"].to(device)
                tab = batch["tabular"].to(device)
                y_bin = batch["binary_label"].to(device)
                y_sev = batch["severity_label"].to(device)
                bin_logits, sev_logits = model(kp, tab)
                loss = bce_fn(bin_logits.squeeze(1), y_bin)
                sev_mask = y_sev >= 0
                if sev_mask.any():
                    loss += args.alpha * ce_fn(sev_logits[sev_mask], y_sev[sev_mask])
                val_loss += loss.item() * kp.size(0)
                n_val += kp.size(0)

        val_loss /= n_val
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            break

    # Evaluate on test
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    all_bp, all_bl, all_sp, all_sl = [], [], [], []
    with torch.no_grad():
        for batch in test_loader:
            kp = batch["keypoints"].to(device)
            tab = batch["tabular"].to(device)
            bin_logits, sev_logits = model(kp, tab)
            all_bp.append(torch.sigmoid(bin_logits.squeeze(1)).cpu().numpy())
            all_bl.append(batch["binary_label"].numpy())
            all_sp.append(sev_logits.argmax(dim=1).cpu().numpy())
            all_sl.append(batch["severity_label"].numpy())

    return eval_metrics(
        np.concatenate(all_bp), np.concatenate(all_bl),
        np.concatenate(all_sp), np.concatenate(all_sl),
    )


def train_mlp_variant(model, X_train, X_val, X_test,
                      y_bin_train, y_bin_val, y_bin_test,
                      y_sev_train, y_sev_val, y_sev_test,
                      args, device):
    """Train an MLP variant and return test metrics."""
    def make_loader(X, yb, ys, shuffle=False):
        ds = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(yb), torch.LongTensor(ys))
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_ld = make_loader(X_train, y_bin_train, y_sev_train, shuffle=True)
    val_ld = make_loader(X_val, y_bin_val, y_sev_val)
    test_ld = make_loader(X_test, y_bin_test, y_sev_test)

    pos_weight = compute_binary_pos_weight(y_bin_train).to(device)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    sev_weights = compute_class_weights(y_sev_train, NUM_SEVERITY_CLASSES).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=sev_weights, ignore_index=-1)

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        for X_b, yb_b, ys_b in train_ld:
            X_b, yb_b, ys_b = X_b.to(device), yb_b.to(device), ys_b.to(device)
            optimizer.zero_grad()
            bl, sl = model(X_b)
            loss = bce_fn(bl.squeeze(1), yb_b)
            sm = ys_b >= 0
            if sm.any():
                loss += args.alpha * ce_fn(sl[sm], ys_b[sm])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        vl, nv = 0, 0
        with torch.no_grad():
            for X_b, yb_b, ys_b in val_ld:
                X_b, yb_b, ys_b = X_b.to(device), yb_b.to(device), ys_b.to(device)
                bl, sl = model(X_b)
                loss = bce_fn(bl.squeeze(1), yb_b)
                sm = ys_b >= 0
                if sm.any():
                    loss += args.alpha * ce_fn(sl[sm], ys_b[sm])
                vl += loss.item() * X_b.size(0)
                nv += X_b.size(0)
        vl /= nv
        scheduler.step(vl)

        if vl < best_val_loss:
            best_val_loss = vl
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    all_bp, all_bl, all_sp, all_sl = [], [], [], []
    with torch.no_grad():
        for X_b, yb_b, ys_b in test_ld:
            X_b = X_b.to(device)
            bl, sl = model(X_b)
            all_bp.append(torch.sigmoid(bl.squeeze(1)).cpu().numpy())
            all_bl.append(yb_b.numpy())
            all_sp.append(sl.argmax(dim=1).cpu().numpy())
            all_sl.append(ys_b.numpy())

    return eval_metrics(
        np.concatenate(all_bp), np.concatenate(all_bl),
        np.concatenate(all_sp), np.concatenate(all_sl),
    )


# ══════════════════════════════════════════════════════════════════════════════
# PART 2: Feature Ablation (all models)
# ══════════════════════════════════════════════════════════════════════════════

def get_feature_masks(num_stat_features=340, num_tabular=11):
    """Define which features to ablate.

    Statistical features: 34 channels x 10 stats = 340
    Stats per channel: [mean, std, min, max, range, vel_mean, vel_std, vel_max, acc_mean, acc_std]
    Channels: 17 joints x 2 coords = 34

    Upper body joints (indices in 34-dim): nose(0,1), eyes(2-5), ears(6-9),
        shoulders(10-13), elbows(14-17), wrists(18-21) → channels 0-21
    Lower body joints: hips(22-25), knees(26-29), ankles(30-33) → channels 22-33
    """
    total = num_stat_features + num_tabular  # 351

    # Feature indices per type (within 340 statistical features)
    # Each channel has 10 stats
    positional_stats = [0, 1, 2, 3, 4]   # mean, std, min, max, range
    velocity_stats = [5, 6, 7]             # vel_mean, vel_std, vel_max
    accel_stats = [8, 9]                   # acc_mean, acc_std

    upper_channels = list(range(0, 22))    # 22 channels (nose through wrists)
    lower_channels = list(range(22, 34))   # 12 channels (hips, knees, ankles)

    def stat_indices(channels, stats):
        indices = []
        for ch in channels:
            for s in stats:
                indices.append(ch * 10 + s)
        return indices

    masks = {
        "All Features": np.ones(total, dtype=bool),
        "- Tabular": np.ones(total, dtype=bool),
        "- Velocity Stats": np.ones(total, dtype=bool),
        "- Acceleration Stats": np.ones(total, dtype=bool),
        "- Upper Body KP": np.ones(total, dtype=bool),
        "- Lower Body KP": np.ones(total, dtype=bool),
    }

    # Remove tabular (last 11 features)
    masks["- Tabular"][num_stat_features:] = False

    # Remove velocity stats across all channels
    vel_idx = stat_indices(list(range(34)), velocity_stats)
    masks["- Velocity Stats"][vel_idx] = False

    # Remove acceleration stats across all channels
    acc_idx = stat_indices(list(range(34)), accel_stats)
    masks["- Acceleration Stats"][acc_idx] = False

    # Remove upper body keypoints (all stats for upper channels)
    upper_idx = stat_indices(upper_channels, list(range(10)))
    masks["- Upper Body KP"][upper_idx] = False

    # Remove lower body keypoints (all stats for lower channels)
    lower_idx = stat_indices(lower_channels, list(range(10)))
    masks["- Lower Body KP"][lower_idx] = False

    return masks


# ══════════════════════════════════════════════════════════════════════════════
# Visualization
# ══════════════════════════════════════════════════════════════════════════════

def plot_dl_ablation(all_model_results, save_path):
    """Plot architectural ablation for all DL models side by side."""
    n_models = len(all_model_results)
    fig, axes = plt.subplots(1, n_models, figsize=(8 * n_models, 7), sharey=True)
    if n_models == 1:
        axes = [axes]

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]
    metric_keys = ["binary_accuracy", "binary_f1", "binary_auc_roc", "severity_accuracy", "severity_f1"]
    metric_labels = ["Bin Acc", "Bin F1", "AUC-ROC", "Sev Acc", "Sev F1"]

    for ax_idx, (model_name, results) in enumerate(all_model_results.items()):
        ax = axes[ax_idx]
        variants = [r["variant"] for r in results]
        x = np.arange(len(variants))
        width = 0.15

        for i, (mk, ml, clr) in enumerate(zip(metric_keys, metric_labels, colors)):
            values = [r[mk] for r in results]
            offset = (i - len(metric_keys) / 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=ml, color=clr, alpha=0.85)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=6, fontweight="bold")

        ax.set_title(f"{model_name} Ablation", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3)
        if ax_idx == 0:
            ax.set_ylabel("Score", fontsize=12)
            ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_feature_ablation(all_model_results, save_path):
    """Plot feature ablation for all models."""
    models = list(all_model_results.keys())
    variants = list(all_model_results[models[0]].keys())

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#FF9800", "#9C27B0", "#795548"]

    for ax_idx, (metric_key, metric_label) in enumerate([
        ("binary_f1", "Binary F1"),
        ("severity_f1", "Severity F1"),
    ]):
        ax = axes[ax_idx]
        x = np.arange(len(variants))
        width = 0.12

        for i, (model, clr) in enumerate(zip(models, colors[:len(models)])):
            values = [all_model_results[model][v][metric_key] for v in variants]
            offset = (i - len(models) / 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=model, color=clr, alpha=0.85)

        ax.set_title(f"Feature Ablation - {metric_label}", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_ylabel("Score")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def print_ablation_table(title, results):
    """Print formatted ablation table."""
    print(f"\n{'='*95}")
    print(f"  {title}")
    print(f"{'='*95}")
    print(f"{'Variant':<25} | {'Bin Acc':>8} | {'Bin F1':>8} | {'AUC-ROC':>8} | {'Sev Acc':>8} | {'Sev F1':>8}")
    print(f"{'-'*95}")

    baseline = results[0] if isinstance(results, list) else None

    items = results if isinstance(results, list) else [{"variant": k, **v} for k, v in results.items()]

    for i, r in enumerate(items):
        if isinstance(r, dict) and "variant" in r:
            name = r["variant"]
        else:
            name = str(r)

        if i == 0 or baseline is None:
            print(f"{name:<25} | {r['binary_accuracy']:>8.4f} | {r['binary_f1']:>8.4f} | "
                  f"{r['binary_auc_roc']:>8.4f} | {r['severity_accuracy']:>8.4f} | {r['severity_f1']:>8.4f}")
        else:
            def fmt(v, b):
                d = v - b
                return f"{v:.4f}({d:+.3f})"
            print(f"{name:<25} | {fmt(r['binary_accuracy'], baseline['binary_accuracy']):>14} | "
                  f"{fmt(r['binary_f1'], baseline['binary_f1']):>14} | "
                  f"{fmt(r['binary_auc_roc'], baseline['binary_auc_roc']):>14} | "
                  f"{fmt(r['severity_accuracy'], baseline['severity_accuracy']):>14} | "
                  f"{fmt(r['severity_f1'], baseline['severity_f1']):>14}")

    print(f"{'='*95}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Comprehensive Ablation Study")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--alpha", type=float, default=SEVERITY_LOSS_WEIGHT)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    X_kp = np.load(KEYPOINTS_NPY)
    X_tab = np.load(TABULAR_NPY)
    y_bin = np.load(BINARY_LABELS_NPY)
    y_sev = np.load(SEVERITY_LABELS_NPY)
    splits = np.load(SPLIT_INDICES_NPY)
    train_idx, val_idx, test_idx = splits["train"], splits["val"], splits["test"]

    print(f"Dataset: {len(y_bin)} samples (train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)})")

    # Extract statistical features for MLP + traditional ML
    X_stat = extract_statistical_features(X_kp)
    X_combined = combine_features(X_stat, X_tab)

    total_start = time.time()
    all_arch_results = {}
    all_feat_results = {}

    # ══════════════════════════════════════════════════════════════════════
    # PART 1: BiLSTM Architectural Ablation
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'#'*70}")
    print(f"  PART 1A: BiLSTM ARCHITECTURAL ABLATION")
    print(f"{'#'*70}")

    bilstm_results = []
    for name, config in BILSTM_VARIANTS.items():
        reset_seeds()
        print(f"\n  >> BiLSTM: {name}")

        train_ds = GaitDataset(X_kp[train_idx], X_tab[train_idx], y_bin[train_idx], y_sev[train_idx], augment=config["augment"])
        val_ds = GaitDataset(X_kp[val_idx], X_tab[val_idx], y_bin[val_idx], y_sev[val_idx])
        test_ds = GaitDataset(X_kp[test_idx], X_tab[test_idx], y_bin[test_idx], y_sev[test_idx])

        train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_ld = DataLoader(val_ds, batch_size=args.batch_size)
        test_ld = DataLoader(test_ds, batch_size=args.batch_size)

        model = GaitLSTM(
            bidirectional=config["bidirectional"],
            num_layers=config["num_layers"],
            use_tabular=config["use_tabular"],
        ).to(device)

        metrics = train_seq_model(model, train_ld, val_ld, test_ld,
                                  y_bin[train_idx], y_sev[train_idx],
                                  config["class_weighting"], args, device)
        metrics["variant"] = name
        bilstm_results.append(metrics)
        print(f"     Bin F1={metrics['binary_f1']:.4f} | Sev F1={metrics['severity_f1']:.4f}")

    all_arch_results["BiLSTM"] = bilstm_results
    print_ablation_table("BiLSTM ABLATION", bilstm_results)

    # ══════════════════════════════════════════════════════════════════════
    # PART 1B: 1D-CNN Architectural Ablation
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'#'*70}")
    print(f"  PART 1B: 1D-CNN ARCHITECTURAL ABLATION")
    print(f"{'#'*70}")

    cnn_results = []
    for name, config in CNN_VARIANTS.items():
        reset_seeds()
        print(f"\n  >> 1D-CNN: {name}")

        train_ds = GaitDataset(X_kp[train_idx], X_tab[train_idx], y_bin[train_idx], y_sev[train_idx], augment=config["augment"])
        val_ds = GaitDataset(X_kp[val_idx], X_tab[val_idx], y_bin[val_idx], y_sev[val_idx])
        test_ds = GaitDataset(X_kp[test_idx], X_tab[test_idx], y_bin[test_idx], y_sev[test_idx])

        train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_ld = DataLoader(val_ds, batch_size=args.batch_size)
        test_ld = DataLoader(test_ds, batch_size=args.batch_size)

        model = GaitCNN1D(use_tabular=config["use_tabular"]).to(device)

        metrics = train_seq_model(model, train_ld, val_ld, test_ld,
                                  y_bin[train_idx], y_sev[train_idx],
                                  config["class_weighting"], args, device)
        metrics["variant"] = name
        cnn_results.append(metrics)
        print(f"     Bin F1={metrics['binary_f1']:.4f} | Sev F1={metrics['severity_f1']:.4f}")

    all_arch_results["1D-CNN"] = cnn_results
    print_ablation_table("1D-CNN ABLATION", cnn_results)

    # ══════════════════════════════════════════════════════════════════════
    # PART 1C: MLP Architectural Ablation
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'#'*70}")
    print(f"  PART 1C: MLP ARCHITECTURAL ABLATION")
    print(f"{'#'*70}")

    X_train_ml = X_combined[train_idx]
    X_val_ml = X_combined[val_idx]
    X_test_ml = X_combined[test_idx]

    mlp_results = []
    for name, config in MLP_VARIANTS.items():
        reset_seeds()
        print(f"\n  >> MLP: {name}")

        model = GaitMLP(
            input_dim=X_combined.shape[1],
            hidden_dims=config["hidden_dims"],
            dropout=config["dropout"],
        ).to(device)

        metrics = train_mlp_variant(
            model, X_train_ml, X_val_ml, X_test_ml,
            y_bin[train_idx], y_bin[val_idx], y_bin[test_idx],
            y_sev[train_idx], y_sev[val_idx], y_sev[test_idx],
            args, device,
        )
        metrics["variant"] = name
        mlp_results.append(metrics)
        print(f"     Bin F1={metrics['binary_f1']:.4f} | Sev F1={metrics['severity_f1']:.4f}")

    all_arch_results["MLP"] = mlp_results
    print_ablation_table("MLP ABLATION", mlp_results)

    # ══════════════════════════════════════════════════════════════════════
    # PART 2: Feature Ablation (Traditional ML + MLP)
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'#'*70}")
    print(f"  PART 2: FEATURE ABLATION (All Feature-based Models)")
    print(f"{'#'*70}")

    feature_masks = get_feature_masks()

    for model_name in ["MLP", "random_forest", "xgboost", "svm"]:
        print(f"\n  Feature ablation for: {model_name}")
        model_feat_results = {}

        for feat_name, mask in feature_masks.items():
            reset_seeds()
            X_masked = X_combined[:, mask]

            if model_name == "MLP":
                model = GaitMLP(input_dim=int(mask.sum())).to(device)
                metrics = train_mlp_variant(
                    model, X_masked[train_idx], X_masked[val_idx], X_masked[test_idx],
                    y_bin[train_idx], y_bin[val_idx], y_bin[test_idx],
                    y_sev[train_idx], y_sev[val_idx], y_sev[test_idx],
                    args, device,
                )
            else:
                try:
                    trad_results = train_and_evaluate_traditional(
                        model_name,
                        X_masked[train_idx], X_masked[test_idx],
                        y_bin[train_idx], y_bin[test_idx],
                        y_sev[train_idx], y_sev[test_idx],
                        save_models=False,
                    )
                    metrics = {
                        "binary_accuracy": trad_results["binary_accuracy"],
                        "binary_f1": trad_results["binary_f1"],
                        "binary_auc_roc": trad_results["binary_auc_roc"],
                        "severity_accuracy": trad_results["severity_accuracy"],
                        "severity_f1": trad_results["severity_weighted_f1"],
                    }
                except Exception as e:
                    print(f"    [ERROR] {model_name} + {feat_name}: {e}")
                    continue

            model_feat_results[feat_name] = metrics
            print(f"    {feat_name:<25} | features={int(mask.sum()):>3d} | "
                  f"Bin F1={metrics['binary_f1']:.4f} | Sev F1={metrics['severity_f1']:.4f}")

        all_feat_results[model_name] = model_feat_results

    # ══════════════════════════════════════════════════════════════════════
    # Save and Visualize
    # ══════════════════════════════════════════════════════════════════════
    total_time = time.time() - total_start

    # Save all results
    save_data = {
        "architectural_ablation": {k: v for k, v in all_arch_results.items()},
        "feature_ablation": all_feat_results,
        "total_time_minutes": round(total_time / 60, 1),
    }

    results_path = RESULTS_DIR / "ablation_all_models.json"
    with open(results_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nAll results saved to: {results_path}")

    # Plots
    plot_dl_ablation(all_arch_results, RESULTS_DIR / "ablation_architectural.png")
    if all_feat_results:
        plot_feature_ablation(all_feat_results, RESULTS_DIR / "ablation_features.png")

    print(f"\nTotal ablation study time: {total_time / 60:.1f} minutes")


if __name__ == "__main__":
    main()
