"""
Ablation Study for GaitLSTM.

Systematically removes one component at a time to measure each contribution.
Uses the same train/val/test split for fair comparison across all variants.

Variants:
    1. Full Model          - BiLSTM + Tabular + Augmentation + Class Weights (baseline)
    2. No Tabular          - Remove tabular gait features
    3. No Augmentation     - Disable data augmentation
    4. Unidirectional      - Forward-only LSTM
    5. Single Layer        - 1 LSTM layer instead of 2
    6. No Class Weighting  - Remove class weights from loss functions

Outputs:
    - results/ablation_results.json   — raw metrics per variant
    - results/ablation_table.png      — comparison bar chart
    - Console summary table

Usage:
    python -m src.ablation_study
    python -m src.ablation_study --epochs 60
"""

import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

from src.config import (
    MODEL_DIR, RESULTS_DIR,
    KEYPOINTS_NPY, TABULAR_NPY, BINARY_LABELS_NPY, SEVERITY_LABELS_NPY,
    SPLIT_INDICES_NPY,
    LEARNING_RATE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE,
    SEVERITY_LOSS_WEIGHT, NUM_SEVERITY_CLASSES,
    HIDDEN_SIZE, DROPOUT, RANDOM_SEED,
)
from src.dataset import (
    GaitDataset, compute_class_weights, compute_binary_pos_weight,
)
from src.model import GaitLSTM, count_parameters
from torch.utils.data import DataLoader


# ─── Ablation Configurations ────────────────────────────────────────────────
ABLATION_VARIANTS = {
    "Full Model": {
        "use_tabular": True,
        "augment": True,
        "bidirectional": True,
        "num_layers": 2,
        "class_weighting": True,
    },
    "- Tabular Features": {
        "use_tabular": False,
        "augment": True,
        "bidirectional": True,
        "num_layers": 2,
        "class_weighting": True,
    },
    "- Augmentation": {
        "use_tabular": True,
        "augment": False,
        "bidirectional": True,
        "num_layers": 2,
        "class_weighting": True,
    },
    "- Bidirectional": {
        "use_tabular": True,
        "augment": True,
        "bidirectional": False,
        "num_layers": 2,
        "class_weighting": True,
    },
    "- Deep (1 layer)": {
        "use_tabular": True,
        "augment": True,
        "bidirectional": True,
        "num_layers": 1,
        "class_weighting": True,
    },
    "- Class Weighting": {
        "use_tabular": True,
        "augment": True,
        "bidirectional": True,
        "num_layers": 2,
        "class_weighting": False,
    },
}


def train_one_epoch(model, loader, optimizer, bce_fn, ce_fn, alpha, device):
    model.train()
    total_loss = 0
    n = 0

    for batch in loader:
        kp = batch["keypoints"].to(device)
        tab = batch["tabular"].to(device)
        y_bin = batch["binary_label"].to(device)
        y_sev = batch["severity_label"].to(device)

        optimizer.zero_grad()
        bin_logits, sev_logits = model(kp, tab)

        loss = bce_fn(bin_logits.squeeze(1), y_bin)

        sev_mask = y_sev >= 0
        if sev_mask.any():
            loss = loss + alpha * ce_fn(sev_logits[sev_mask], y_sev[sev_mask])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * kp.size(0)
        n += kp.size(0)

    return total_loss / n


@torch.no_grad()
def evaluate_model(model, loader, bce_fn, ce_fn, alpha, device):
    model.eval()
    total_loss = 0
    n = 0

    for batch in loader:
        kp = batch["keypoints"].to(device)
        tab = batch["tabular"].to(device)
        y_bin = batch["binary_label"].to(device)
        y_sev = batch["severity_label"].to(device)

        bin_logits, sev_logits = model(kp, tab)

        loss = bce_fn(bin_logits.squeeze(1), y_bin)
        sev_mask = y_sev >= 0
        if sev_mask.any():
            loss = loss + alpha * ce_fn(sev_logits[sev_mask], y_sev[sev_mask])

        total_loss += loss.item() * kp.size(0)
        n += kp.size(0)

    return total_loss / n


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_bin_probs, all_bin_labels = [], []
    all_sev_preds, all_sev_labels = [], []

    for batch in loader:
        kp = batch["keypoints"].to(device)
        tab = batch["tabular"].to(device)

        bin_logits, sev_logits = model(kp, tab)

        bin_probs = torch.sigmoid(bin_logits.squeeze(1)).cpu().numpy()
        sev_preds = sev_logits.argmax(dim=1).cpu().numpy()

        all_bin_probs.append(bin_probs)
        all_bin_labels.append(batch["binary_label"].numpy())
        all_sev_preds.append(sev_preds)
        all_sev_labels.append(batch["severity_label"].numpy())

    bin_probs = np.concatenate(all_bin_probs)
    bin_labels = np.concatenate(all_bin_labels)
    sev_preds = np.concatenate(all_sev_preds)
    sev_labels = np.concatenate(all_sev_labels)

    return bin_probs, bin_labels, sev_preds, sev_labels


def run_single_ablation(variant_name, config, X_kp, X_tab, y_bin, y_sev,
                        train_idx, val_idx, test_idx, args, device):
    """Train and evaluate one ablation variant."""

    print(f"\n{'='*60}")
    print(f"  VARIANT: {variant_name}")
    print(f"  Config: {config}")
    print(f"{'='*60}")

    # ─── Create DataLoaders ──────────────────────────────────────────
    train_ds = GaitDataset(
        X_kp[train_idx], X_tab[train_idx], y_bin[train_idx], y_sev[train_idx],
        augment=config["augment"],
    )
    val_ds = GaitDataset(
        X_kp[val_idx], X_tab[val_idx], y_bin[val_idx], y_sev[val_idx],
        augment=False,
    )
    test_ds = GaitDataset(
        X_kp[test_idx], X_tab[test_idx], y_bin[test_idx], y_sev[test_idx],
        augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    print(f"  Data: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # ─── Build Model ─────────────────────────────────────────────────
    model = GaitLSTM(
        bidirectional=config["bidirectional"],
        num_layers=config["num_layers"],
        use_tabular=config["use_tabular"],
    ).to(device)

    total_p, train_p = count_parameters(model)
    print(f"  Parameters: {train_p:,} trainable")

    # ─── Loss Functions ──────────────────────────────────────────────
    if config["class_weighting"]:
        pos_weight = compute_binary_pos_weight(y_bin[train_idx]).to(device)
        bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        sev_weights = compute_class_weights(y_sev[train_idx], NUM_SEVERITY_CLASSES).to(device)
        ce_fn = nn.CrossEntropyLoss(weight=sev_weights, ignore_index=-1)
    else:
        bce_fn = nn.BCEWithLogitsLoss()
        ce_fn = nn.CrossEntropyLoss(ignore_index=-1)

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7, verbose=False)

    # ─── Training Loop ───────────────────────────────────────────────
    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, bce_fn, ce_fn, args.alpha, device
        )
        val_loss = evaluate_model(
            model, val_loader, bce_fn, ce_fn, args.alpha, device
        )
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if patience_counter >= args.patience:
            print(f"    Early stopping at epoch {epoch}")
            break

    # ─── Load Best and Evaluate on Test ──────────────────────────────
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    bin_probs, bin_labels, sev_preds, sev_labels = get_predictions(model, test_loader, device)

    bin_preds = (bin_probs > 0.5).astype(int)
    bin_acc = accuracy_score(bin_labels, bin_preds)
    bin_f1 = f1_score(bin_labels, bin_preds)

    try:
        bin_auc = roc_auc_score(bin_labels, bin_probs)
    except ValueError:
        bin_auc = 0.0

    sev_mask = sev_labels >= 0
    if sev_mask.any():
        sev_acc = accuracy_score(sev_labels[sev_mask], sev_preds[sev_mask])
        sev_f1 = f1_score(sev_labels[sev_mask], sev_preds[sev_mask], average="weighted")
    else:
        sev_acc = 0.0
        sev_f1 = 0.0

    result = {
        "variant": variant_name,
        "binary_accuracy": round(float(bin_acc), 4),
        "binary_f1": round(float(bin_f1), 4),
        "binary_auc_roc": round(float(bin_auc), 4),
        "severity_accuracy": round(float(sev_acc), 4),
        "severity_f1": round(float(sev_f1), 4),
        "trainable_params": train_p,
        "epochs_trained": epoch,
    }

    print(f"  Results: Bin Acc={bin_acc:.4f} | Bin F1={bin_f1:.4f} | "
          f"AUC={bin_auc:.4f} | Sev Acc={sev_acc:.4f} | Sev F1={sev_f1:.4f}")

    return result


def plot_ablation_results(results, save_path):
    """Generate a grouped bar chart comparing all ablation variants."""
    variants = [r["variant"] for r in results]
    metrics = ["binary_accuracy", "binary_f1", "binary_auc_roc", "severity_accuracy", "severity_f1"]
    metric_labels = ["Bin Acc", "Bin F1", "Bin AUC", "Sev Acc", "Sev F1"]

    x = np.arange(len(variants))
    width = 0.15
    n_metrics = len(metrics)

    fig, ax = plt.subplots(figsize=(16, 7))

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]

    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        values = [r[metric] for r in results]
        offset = (i - n_metrics / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=label, color=color, alpha=0.85)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

    ax.set_xlabel("Ablation Variant", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("Ablation Study - Component Contribution Analysis", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=15, ha="right", fontsize=10)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=results[0]["binary_accuracy"], color="blue", linestyle="--", alpha=0.3, linewidth=0.8)
    ax.axhline(y=results[0]["severity_accuracy"], color="red", linestyle="--", alpha=0.3, linewidth=0.8)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nAblation chart saved to: {save_path}")


def print_summary_table(results):
    """Print a formatted comparison table to console."""
    print(f"\n{'='*90}")
    print(f"  ABLATION STUDY RESULTS")
    print(f"{'='*90}")
    header = f"{'Variant':<22} | {'Bin Acc':>8} | {'Bin F1':>8} | {'AUC-ROC':>8} | {'Sev Acc':>8} | {'Sev F1':>8}"
    print(header)
    print("-" * 90)

    baseline = results[0]
    for r in results:
        # Show delta from baseline for non-baseline rows
        if r["variant"] == "Full Model":
            line = (f"{r['variant']:<22} | {r['binary_accuracy']:>8.4f} | {r['binary_f1']:>8.4f} | "
                    f"{r['binary_auc_roc']:>8.4f} | {r['severity_accuracy']:>8.4f} | {r['severity_f1']:>8.4f}")
        else:
            d_ba = r['binary_accuracy'] - baseline['binary_accuracy']
            d_bf = r['binary_f1'] - baseline['binary_f1']
            d_auc = r['binary_auc_roc'] - baseline['binary_auc_roc']
            d_sa = r['severity_accuracy'] - baseline['severity_accuracy']
            d_sf = r['severity_f1'] - baseline['severity_f1']

            def fmt(val, delta):
                sign = "+" if delta >= 0 else ""
                return f"{val:.4f}({sign}{delta:.3f})"

            line = (f"{r['variant']:<22} | {fmt(r['binary_accuracy'], d_ba):>14} | "
                    f"{fmt(r['binary_f1'], d_bf):>14} | {fmt(r['binary_auc_roc'], d_auc):>14} | "
                    f"{fmt(r['severity_accuracy'], d_sa):>14} | {fmt(r['severity_f1'], d_sf):>14}")

        print(line)

    print(f"{'='*90}")

    # Identify biggest drops
    print("\n  Component Impact (drop from Full Model):")
    for r in results[1:]:
        bin_drop = baseline["binary_f1"] - r["binary_f1"]
        sev_drop = baseline["severity_f1"] - r["severity_f1"]
        impact = "HIGH" if (bin_drop > 0.03 or sev_drop > 0.05) else "LOW" if (bin_drop < 0.01 and sev_drop < 0.02) else "MODERATE"
        marker = "🔴" if impact == "HIGH" else "🟡" if impact == "MODERATE" else "🟢"
        print(f"    {marker} {r['variant']:<22} → Bin F1: {-bin_drop:+.4f}, Sev F1: {-sev_drop:+.4f}  [{impact}]")


def main():
    parser = argparse.ArgumentParser(description="Ablation Study for GaitLSTM")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=SEVERITY_LOSS_WEIGHT)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data once (shared across all variants)
    X_kp = np.load(KEYPOINTS_NPY)
    X_tab = np.load(TABULAR_NPY)
    y_bin = np.load(BINARY_LABELS_NPY)
    y_sev = np.load(SEVERITY_LABELS_NPY)
    splits = np.load(SPLIT_INDICES_NPY)
    train_idx, val_idx, test_idx = splits["train"], splits["val"], splits["test"]

    print(f"Dataset: {len(y_bin)} samples (train={len(train_idx)}, "
          f"val={len(val_idx)}, test={len(test_idx)})")

    # Seed for reproducibility
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Run all variants
    start_time = time.time()
    all_results = []

    for name, config in ABLATION_VARIANTS.items():
        # Reset seed before each variant for fair comparison
        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(RANDOM_SEED)

        result = run_single_ablation(
            name, config, X_kp, X_tab, y_bin, y_sev,
            train_idx, val_idx, test_idx, args, device
        )
        all_results.append(result)

    elapsed = time.time() - start_time

    # Print summary table
    print_summary_table(all_results)

    # Save results
    results_path = RESULTS_DIR / "ablation_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    # Plot comparison chart
    plot_ablation_results(all_results, RESULTS_DIR / "ablation_table.png")

    print(f"\nTotal ablation study time: {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
