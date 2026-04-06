"""
Step 5: Multi-task training pipeline for GaitLSTM.

Supports two modes:
    1. Standard train/val/test split (default)
    2. K-Fold cross-validation (--cv flag)

Improvements over v1:
    - Class-weighted BCE for imbalanced binary labels
    - Class-weighted CE for imbalanced severity labels (now 3 classes)
    - Data augmentation (jittering, time warp, scaling) via dataset
    - 5-fold stratified cross-validation
    - ReduceLROnPlateau scheduler
    - Early stopping with best model checkpointing

Usage:
    python -m src.train                    # Standard split
    python -m src.train --cv               # 5-fold cross-validation
    python -m src.train --epochs 80 --lr 0.0005
"""

import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold

from src.config import (
    MODEL_DIR, RESULTS_DIR, PROCESSED_DIR,
    KEYPOINTS_NPY, TABULAR_NPY, BINARY_LABELS_NPY, SEVERITY_LABELS_NPY,
    SPLIT_INDICES_NPY,
    LEARNING_RATE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE,
    SEVERITY_LOSS_WEIGHT, NUM_SEVERITY_CLASSES,
    USE_CROSS_VALIDATION, NUM_CV_FOLDS, RANDOM_SEED,
)
from src.dataset import (
    create_dataloaders, create_fold_dataloaders,
    compute_class_weights, compute_binary_pos_weight,
)
from src.model import GaitLSTM, count_parameters


def train_one_epoch(model, loader, optimizer, bce_loss_fn, ce_loss_fn, alpha, device):
    model.train()
    total_loss = 0
    binary_correct = 0
    severity_correct = 0
    n_binary = 0
    n_severity = 0

    for batch in loader:
        kp = batch["keypoints"].to(device)
        tab = batch["tabular"].to(device)
        y_bin = batch["binary_label"].to(device)
        y_sev = batch["severity_label"].to(device)

        optimizer.zero_grad()

        bin_logits, sev_logits = model(kp, tab)

        # Binary loss (all samples)
        loss_bin = bce_loss_fn(bin_logits.squeeze(1), y_bin)
        loss = loss_bin

        # Severity loss (only for samples with valid severity labels >= 0)
        sev_mask = y_sev >= 0
        if sev_mask.any():
            loss_sev = ce_loss_fn(sev_logits[sev_mask], y_sev[sev_mask])
            loss = loss + alpha * loss_sev

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * kp.size(0)

        # Accuracy tracking
        bin_preds = (torch.sigmoid(bin_logits.squeeze(1)) > 0.5).long()
        binary_correct += (bin_preds == y_bin.long()).sum().item()
        n_binary += kp.size(0)

        if sev_mask.any():
            sev_preds = sev_logits[sev_mask].argmax(dim=1)
            severity_correct += (sev_preds == y_sev[sev_mask]).sum().item()
            n_severity += sev_mask.sum().item()

    avg_loss = total_loss / n_binary
    bin_acc = binary_correct / n_binary if n_binary > 0 else 0
    sev_acc = severity_correct / n_severity if n_severity > 0 else 0
    return avg_loss, bin_acc, sev_acc


@torch.no_grad()
def evaluate(model, loader, bce_loss_fn, ce_loss_fn, alpha, device):
    model.eval()
    total_loss = 0
    binary_correct = 0
    severity_correct = 0
    n_binary = 0
    n_severity = 0

    for batch in loader:
        kp = batch["keypoints"].to(device)
        tab = batch["tabular"].to(device)
        y_bin = batch["binary_label"].to(device)
        y_sev = batch["severity_label"].to(device)

        bin_logits, sev_logits = model(kp, tab)

        loss_bin = bce_loss_fn(bin_logits.squeeze(1), y_bin)
        loss = loss_bin

        sev_mask = y_sev >= 0
        if sev_mask.any():
            loss_sev = ce_loss_fn(sev_logits[sev_mask], y_sev[sev_mask])
            loss = loss + alpha * loss_sev

        total_loss += loss.item() * kp.size(0)

        bin_preds = (torch.sigmoid(bin_logits.squeeze(1)) > 0.5).long()
        binary_correct += (bin_preds == y_bin.long()).sum().item()
        n_binary += kp.size(0)

        if sev_mask.any():
            sev_preds = sev_logits[sev_mask].argmax(dim=1)
            severity_correct += (sev_preds == y_sev[sev_mask]).sum().item()
            n_severity += sev_mask.sum().item()

    avg_loss = total_loss / n_binary if n_binary > 0 else 0
    bin_acc = binary_correct / n_binary if n_binary > 0 else 0
    sev_acc = severity_correct / n_severity if n_severity > 0 else 0
    return avg_loss, bin_acc, sev_acc


def train_single_run(train_loader, val_loader, y_bin_train, y_sev_train,
                     args, device, checkpoint_name="best_model.pt"):
    """Train one model (used for both standard and per-fold training).

    Returns:
        model, history dict, best_val_loss
    """
    model = GaitLSTM().to(device)

    # ─── Class-weighted losses ───────────────────────────────────────
    # Binary: pos_weight handles class imbalance (more normal than abnormal or vice versa)
    pos_weight = compute_binary_pos_weight(y_bin_train).to(device)
    bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"  Binary pos_weight: {pos_weight.item():.3f}")

    # Severity: inverse-frequency class weights
    sev_weights = compute_class_weights(y_sev_train, NUM_SEVERITY_CLASSES).to(device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=sev_weights, ignore_index=-1)
    print(f"  Severity class weights: {sev_weights.cpu().numpy()}")

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7, verbose=False)

    best_val_loss = float("inf")
    patience_counter = 0
    history = {
        "train_loss": [], "val_loss": [],
        "train_bin_acc": [], "val_bin_acc": [],
        "train_sev_acc": [], "val_sev_acc": [],
        "lr": [],
    }

    checkpoint_path = MODEL_DIR / checkpoint_name

    for epoch in range(1, args.epochs + 1):
        train_loss, train_bin_acc, train_sev_acc = train_one_epoch(
            model, train_loader, optimizer, bce_loss_fn, ce_loss_fn, args.alpha, device
        )
        val_loss, val_bin_acc, val_sev_acc = evaluate(
            model, val_loader, bce_loss_fn, ce_loss_fn, args.alpha, device
        )

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_bin_acc"].append(train_bin_acc)
        history["val_bin_acc"].append(val_bin_acc)
        history["train_sev_acc"].append(train_sev_acc)
        history["val_sev_acc"].append(val_sev_acc)
        history["lr"].append(current_lr)

        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_bin_acc": val_bin_acc,
                "val_sev_acc": val_sev_acc,
            }, checkpoint_path)
            improved = " *"
        else:
            patience_counter += 1

        print(
            f"  Epoch {epoch:3d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Bin: {train_bin_acc:.3f}/{val_bin_acc:.3f} | "
            f"Sev: {train_sev_acc:.3f}/{val_sev_acc:.3f} | "
            f"LR: {current_lr:.6f}{improved}"
        )

        if patience_counter >= args.patience:
            print(f"  Early stopping at epoch {epoch}")
            break

    # Reload best model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    return model, history, best_val_loss


def train_standard(args, device):
    """Standard train/val/test split training."""
    print("\n--- Standard Split Training ---\n")

    train_loader, val_loader, test_loader = create_dataloaders(batch_size=args.batch_size)
    model_params_total, model_params_train = count_parameters(GaitLSTM())
    print(f"Model parameters: {model_params_train:,} trainable / {model_params_total:,} total\n")

    # Get train labels for class weighting
    y_bin = np.load(BINARY_LABELS_NPY)
    y_sev = np.load(SEVERITY_LABELS_NPY)
    splits = np.load(SPLIT_INDICES_NPY)
    train_idx = splits["train"]

    model, history, best_val_loss = train_single_run(
        train_loader, val_loader,
        y_bin[train_idx], y_sev[train_idx],
        args, device, checkpoint_name="best_model.pt",
    )

    print(f"\nBest validation loss: {best_val_loss:.4f}")
    print(f"Best model saved to: {MODEL_DIR / 'best_model.pt'}")

    # Save history
    history_path = RESULTS_DIR / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_path}")


def train_cross_validation(args, device):
    """K-Fold stratified cross-validation training."""
    n_folds = args.folds
    print(f"\n--- {n_folds}-Fold Cross-Validation Training ---\n")

    # Load full dataset
    X_kp = np.load(KEYPOINTS_NPY)
    X_tab = np.load(TABULAR_NPY)
    y_bin = np.load(BINARY_LABELS_NPY)
    y_sev = np.load(SEVERITY_LABELS_NPY)

    model_params_total, model_params_train = count_parameters(GaitLSTM())
    print(f"Model parameters: {model_params_train:,} trainable / {model_params_total:,} total")
    print(f"Dataset size: {len(y_bin)} samples\n")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)

    fold_results = []
    all_histories = []
    best_overall_loss = float("inf")
    best_fold = -1

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_kp, y_bin), 1):
        print(f"\n{'='*50}")
        print(f"  FOLD {fold}/{n_folds} (train={len(train_idx)}, val={len(val_idx)})")
        print(f"{'='*50}")

        train_loader, val_loader = create_fold_dataloaders(
            X_kp, X_tab, y_bin, y_sev,
            train_idx, val_idx,
            batch_size=args.batch_size,
        )

        model, history, best_val_loss = train_single_run(
            train_loader, val_loader,
            y_bin[train_idx], y_sev[train_idx],
            args, device,
            checkpoint_name=f"fold_{fold}_model.pt",
        )

        # Evaluate on validation fold
        pos_weight = torch.FloatTensor([1.0]).to(device)
        bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        sev_w = torch.ones(NUM_SEVERITY_CLASSES).to(device)
        ce_fn = nn.CrossEntropyLoss(weight=sev_w, ignore_index=-1)

        val_loss, val_bin_acc, val_sev_acc = evaluate(
            model, val_loader, bce_fn, ce_fn, args.alpha, device
        )

        fold_result = {
            "fold": fold,
            "val_loss": float(best_val_loss),
            "val_bin_acc": float(val_bin_acc),
            "val_sev_acc": float(val_sev_acc),
            "epochs_trained": len(history["train_loss"]),
        }
        fold_results.append(fold_result)
        all_histories.append(history)

        print(f"\n  Fold {fold} Results: Bin Acc={val_bin_acc:.4f}, Sev Acc={val_sev_acc:.4f}")

        if best_val_loss < best_overall_loss:
            best_overall_loss = best_val_loss
            best_fold = fold

    # ─── Summary ─────────────────────────────────────────────────────
    bin_accs = [r["val_bin_acc"] for r in fold_results]
    sev_accs = [r["val_sev_acc"] for r in fold_results]

    cv_summary = {
        "n_folds": n_folds,
        "binary_accuracy_mean": float(np.mean(bin_accs)),
        "binary_accuracy_std": float(np.std(bin_accs)),
        "severity_accuracy_mean": float(np.mean(sev_accs)),
        "severity_accuracy_std": float(np.std(sev_accs)),
        "best_fold": best_fold,
        "fold_results": fold_results,
    }

    print(f"\n{'='*60}")
    print(f"  CROSS-VALIDATION SUMMARY ({n_folds} FOLDS)")
    print(f"{'='*60}")
    print(f"  Binary Accuracy:   {np.mean(bin_accs):.4f} ± {np.std(bin_accs):.4f}")
    print(f"  Severity Accuracy: {np.mean(sev_accs):.4f} ± {np.std(sev_accs):.4f}")
    print(f"  Best fold: {best_fold} (val_loss={best_overall_loss:.4f})")
    print(f"{'='*60}")

    # Copy best fold model as the main model
    import shutil
    best_fold_path = MODEL_DIR / f"fold_{best_fold}_model.pt"
    best_model_path = MODEL_DIR / "best_model.pt"
    shutil.copy2(best_fold_path, best_model_path)
    print(f"\nBest fold model (fold {best_fold}) copied to: {best_model_path}")

    # Save CV results
    cv_path = RESULTS_DIR / "cv_results.json"
    with open(cv_path, "w") as f:
        json.dump(cv_summary, f, indent=2)
    print(f"CV results saved to: {cv_path}")

    # Save best fold history as main training history
    history_path = RESULTS_DIR / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(all_histories[best_fold - 1], f, indent=2)
    print(f"Best fold training history saved to: {history_path}")


def main():
    parser = argparse.ArgumentParser(description="Train GaitLSTM (v2 with improvements)")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=SEVERITY_LOSS_WEIGHT)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--cv", action="store_true", default=USE_CROSS_VALIDATION,
                        help="Use cross-validation instead of standard split")
    parser.add_argument("--no-cv", action="store_false", dest="cv",
                        help="Force standard split (no cross-validation)")
    parser.add_argument("--folds", type=int, default=NUM_CV_FOLDS,
                        help="Number of CV folds (default: 5)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    start_time = time.time()

    if args.cv:
        train_cross_validation(args, device)
    else:
        train_standard(args, device)

    elapsed = time.time() - start_time
    print(f"\nTotal training time: {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
