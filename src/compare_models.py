"""
Multi-model comparison for gait analysis.

Trains and evaluates all 6 models on the same train/test split:
    1. BiLSTM (deep learning - sequential)
    2. 1D-CNN (deep learning - convolutional)
    3. MLP (deep learning - non-sequential)
    4. Random Forest (traditional ML)
    5. XGBoost (traditional ML)
    6. SVM (traditional ML)

Produces a unified comparison table and visualizations.

Usage:
    python -m src.compare_models
    python -m src.compare_models --epochs 80
"""

import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
)

from src.config import (
    MODEL_DIR, RESULTS_DIR, PROCESSED_DIR,
    KEYPOINTS_NPY, TABULAR_NPY, BINARY_LABELS_NPY, SEVERITY_LABELS_NPY,
    SPLIT_INDICES_NPY, TABULAR_FEATURE_COLS,
    LEARNING_RATE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE,
    SEVERITY_LOSS_WEIGHT, NUM_SEVERITY_CLASSES, BATCH_SIZE,
    AUGMENTATION_ENABLED,
)
from src.dataset import (
    create_dataloaders, compute_class_weights, compute_binary_pos_weight,
)
from src.model import GaitLSTM
from src.model_cnn import GaitCNN1D
from src.feature_engineering import extract_statistical_features, combine_features, get_feature_names
from src.model_mlp import GaitMLP
from src.model_traditional import train_and_evaluate_traditional


# ─── Deep learning training helpers ──────────────────────────────────────────

def train_epoch_dl(model, loader, optimizer, bce_fn, ce_fn, alpha, device):
    """Train one epoch for a deep learning model."""
    model.train()
    total_loss, n = 0, 0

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
def eval_epoch_dl(model, loader, bce_fn, ce_fn, alpha, device):
    """Evaluate a deep learning model and return loss."""
    model.eval()
    total_loss, n = 0, 0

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
def collect_dl_predictions(model, loader, device):
    """Collect predictions from a deep learning model."""
    model.eval()
    all_bin_probs, all_bin_labels = [], []
    all_sev_probs, all_sev_labels = [], []

    for batch in loader:
        kp = batch["keypoints"].to(device)
        tab = batch["tabular"].to(device)

        bin_logits, sev_logits = model(kp, tab)

        all_bin_probs.append(torch.sigmoid(bin_logits.squeeze(1)).cpu().numpy())
        all_bin_labels.append(batch["binary_label"].numpy())
        all_sev_probs.append(torch.softmax(sev_logits, dim=1).cpu().numpy())
        all_sev_labels.append(batch["severity_label"].numpy())

    return (
        np.concatenate(all_bin_probs),
        np.concatenate(all_bin_labels),
        np.concatenate(all_sev_probs),
        np.concatenate(all_sev_labels),
    )


def evaluate_dl_metrics(model, loader, device):
    """Get full evaluation metrics for a deep learning model."""
    bin_probs, bin_labels, sev_probs, sev_labels = collect_dl_predictions(model, loader, device)

    bin_preds = (bin_probs > 0.5).astype(int)
    results = {
        "binary_accuracy": float(accuracy_score(bin_labels, bin_preds)),
        "binary_f1": float(f1_score(bin_labels, bin_preds)),
        "binary_auc_roc": float(roc_auc_score(bin_labels, bin_probs)),
    }

    sev_mask = sev_labels >= 0
    if sev_mask.any():
        sev_preds = sev_probs[sev_mask].argmax(axis=1)
        sev_true = sev_labels[sev_mask]
        results["severity_accuracy"] = float(accuracy_score(sev_true, sev_preds))
        results["severity_weighted_f1"] = float(
            f1_score(sev_true, sev_preds, average="weighted", zero_division=0)
        )
    else:
        results["severity_accuracy"] = 0.0
        results["severity_weighted_f1"] = 0.0

    return results


def train_dl_model(model_class, model_name, train_loader, val_loader, test_loader,
                   y_bin_train, y_sev_train, args, device):
    """Full training pipeline for a deep learning model."""
    print(f"\n{'='*60}")
    print(f"  Training: {model_name}")
    print(f"{'='*60}")

    model = model_class().to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {total_params:,}")

    # Loss functions with class weighting
    pos_weight = compute_binary_pos_weight(y_bin_train).to(device)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    sev_weights = compute_class_weights(y_sev_train, NUM_SEVERITY_CLASSES).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=sev_weights, ignore_index=-1)

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7)

    best_val_loss = float("inf")
    patience_counter = 0
    checkpoint_path = MODEL_DIR / f"{model_name}_best.pt"

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch_dl(model, train_loader, optimizer, bce_fn, ce_fn, args.alpha, device)
        val_loss = eval_epoch_dl(model, val_loader, bce_fn, ce_fn, args.alpha, device)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, checkpoint_path)
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if patience_counter >= args.patience:
            print(f"    Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - start_time

    # Load best model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    best_epoch = checkpoint["epoch"]
    print(f"    Best epoch: {best_epoch} | Training time: {elapsed:.1f}s")

    # Evaluate on test set
    results = evaluate_dl_metrics(model, test_loader, device)
    results["model"] = model_name
    results["trainable_params"] = total_params
    results["best_epoch"] = best_epoch
    results["training_time_s"] = round(elapsed, 1)

    print(f"    Test Results: Bin Acc={results['binary_accuracy']:.4f} | "
          f"Bin F1={results['binary_f1']:.4f} | AUC={results['binary_auc_roc']:.4f} | "
          f"Sev Acc={results['severity_accuracy']:.4f} | Sev F1={results['severity_weighted_f1']:.4f}")

    return results


# ─── MLP training (uses statistical features, not raw sequences) ─────────────

def train_mlp_model(X_train, X_val, X_test,
                    y_bin_train, y_bin_val, y_bin_test,
                    y_sev_train, y_sev_val, y_sev_test,
                    input_dim, args, device):
    """Train and evaluate the MLP model on statistical features."""
    from torch.utils.data import TensorDataset, DataLoader

    print(f"\n{'='*60}")
    print(f"  Training: MLP")
    print(f"{'='*60}")

    model = GaitMLP(input_dim=input_dim).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {total_params:,}")
    print(f"  Input dimension: {input_dim}")

    # Create data loaders
    def make_loader(X, y_bin, y_sev, shuffle=False):
        ds = TensorDataset(
            torch.FloatTensor(X),
            torch.FloatTensor(y_bin),
            torch.LongTensor(y_sev),
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_loader = make_loader(X_train, y_bin_train, y_sev_train, shuffle=True)
    val_loader = make_loader(X_val, y_bin_val, y_sev_val)
    test_loader = make_loader(X_test, y_bin_test, y_sev_test)

    # Loss functions
    pos_weight = compute_binary_pos_weight(y_bin_train).to(device)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    sev_weights = compute_class_weights(y_sev_train, NUM_SEVERITY_CLASSES).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=sev_weights, ignore_index=-1)

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7)

    best_val_loss = float("inf")
    patience_counter = 0
    checkpoint_path = MODEL_DIR / "MLP_best.pt"

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        train_loss, n = 0, 0
        for X_batch, y_bin_batch, y_sev_batch in train_loader:
            X_batch = X_batch.to(device)
            y_bin_batch = y_bin_batch.to(device)
            y_sev_batch = y_sev_batch.to(device)

            optimizer.zero_grad()
            bin_logits, sev_logits = model(X_batch)

            loss = bce_fn(bin_logits.squeeze(1), y_bin_batch)
            sev_mask = y_sev_batch >= 0
            if sev_mask.any():
                loss = loss + args.alpha * ce_fn(sev_logits[sev_mask], y_sev_batch[sev_mask])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)
            n += X_batch.size(0)

        train_loss /= n

        # Validate
        model.eval()
        val_loss, n_val = 0, 0
        with torch.no_grad():
            for X_batch, y_bin_batch, y_sev_batch in val_loader:
                X_batch = X_batch.to(device)
                y_bin_batch = y_bin_batch.to(device)
                y_sev_batch = y_sev_batch.to(device)

                bin_logits, sev_logits = model(X_batch)
                loss = bce_fn(bin_logits.squeeze(1), y_bin_batch)
                sev_mask = y_sev_batch >= 0
                if sev_mask.any():
                    loss = loss + args.alpha * ce_fn(sev_logits[sev_mask], y_sev_batch[sev_mask])

                val_loss += loss.item() * X_batch.size(0)
                n_val += X_batch.size(0)

        val_loss /= n_val
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, checkpoint_path)
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if patience_counter >= args.patience:
            print(f"    Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - start_time

    # Load best model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    best_epoch = checkpoint["epoch"]
    print(f"    Best epoch: {best_epoch} | Training time: {elapsed:.1f}s")

    # Evaluate on test set
    model.eval()
    all_bin_probs, all_bin_labels = [], []
    all_sev_probs, all_sev_labels = [], []

    with torch.no_grad():
        for X_batch, y_bin_batch, y_sev_batch in test_loader:
            X_batch = X_batch.to(device)
            bin_logits, sev_logits = model(X_batch)

            all_bin_probs.append(torch.sigmoid(bin_logits.squeeze(1)).cpu().numpy())
            all_bin_labels.append(y_bin_batch.numpy())
            all_sev_probs.append(torch.softmax(sev_logits, dim=1).cpu().numpy())
            all_sev_labels.append(y_sev_batch.numpy())

    bin_probs = np.concatenate(all_bin_probs)
    bin_labels = np.concatenate(all_bin_labels)
    sev_probs = np.concatenate(all_sev_probs)
    sev_labels = np.concatenate(all_sev_labels)

    bin_preds = (bin_probs > 0.5).astype(int)
    results = {
        "model": "MLP",
        "binary_accuracy": float(accuracy_score(bin_labels, bin_preds)),
        "binary_f1": float(f1_score(bin_labels, bin_preds)),
        "binary_auc_roc": float(roc_auc_score(bin_labels, bin_probs)),
        "trainable_params": total_params,
        "best_epoch": best_epoch,
        "training_time_s": round(elapsed, 1),
    }

    sev_mask = sev_labels >= 0
    if sev_mask.any():
        sev_preds = sev_probs[sev_mask].argmax(axis=1)
        sev_true = sev_labels[sev_mask]
        results["severity_accuracy"] = float(accuracy_score(sev_true, sev_preds))
        results["severity_weighted_f1"] = float(
            f1_score(sev_true, sev_preds, average="weighted", zero_division=0)
        )
    else:
        results["severity_accuracy"] = 0.0
        results["severity_weighted_f1"] = 0.0

    print(f"    Test Results: Bin Acc={results['binary_accuracy']:.4f} | "
          f"Bin F1={results['binary_f1']:.4f} | AUC={results['binary_auc_roc']:.4f} | "
          f"Sev Acc={results['severity_accuracy']:.4f} | Sev F1={results['severity_weighted_f1']:.4f}")

    return results


# ─── Main comparison ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compare all models")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--alpha", type=float, default=SEVERITY_LOSS_WEIGHT)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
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

    print(f"Dataset: {len(y_bin)} samples (train={len(train_idx)}, "
          f"val={len(val_idx)}, test={len(test_idx)})")

    all_results = []
    total_start = time.time()

    # ─── 1. BiLSTM ───────────────────────────────────────────────────
    train_loader, val_loader, test_loader = create_dataloaders(batch_size=args.batch_size)
    lstm_results = train_dl_model(
        GaitLSTM, "BiLSTM", train_loader, val_loader, test_loader,
        y_bin[train_idx], y_sev[train_idx], args, device,
    )
    all_results.append(lstm_results)

    # ─── 2. 1D-CNN ───────────────────────────────────────────────────
    cnn_results = train_dl_model(
        GaitCNN1D, "1D-CNN", train_loader, val_loader, test_loader,
        y_bin[train_idx], y_sev[train_idx], args, device,
    )
    all_results.append(cnn_results)

    # ─── 3. Extract statistical features (shared by MLP + traditional ML) ──
    print(f"\n{'='*60}")
    print(f"  Extracting statistical features for MLP + traditional ML...")
    print(f"{'='*60}")

    X_stat = extract_statistical_features(X_kp)
    X_combined = combine_features(X_stat, X_tab)
    print(f"  Feature matrix: {X_combined.shape}")

    X_train_ml = X_combined[train_idx]
    X_val_ml = X_combined[val_idx]
    X_test_ml = X_combined[test_idx]

    # ─── 3. MLP ──────────────────────────────────────────────────────
    mlp_results = train_mlp_model(
        X_train_ml, X_val_ml, X_test_ml,
        y_bin[train_idx], y_bin[val_idx], y_bin[test_idx],
        y_sev[train_idx], y_sev[val_idx], y_sev[test_idx],
        input_dim=X_combined.shape[1],
        args=args, device=device,
    )
    all_results.append(mlp_results)

    # ─── 4-6. Traditional ML Models ─────────────────────────────────
    for model_name in ["random_forest", "xgboost", "svm"]:
        print(f"\n{'='*60}")
        print(f"  Training: {model_name}")
        print(f"{'='*60}")

        start = time.time()
        try:
            ml_results = train_and_evaluate_traditional(
                model_name,
                X_train_ml, X_test_ml,
                y_bin[train_idx], y_bin[test_idx],
                y_sev[train_idx], y_sev[test_idx],
            )
            ml_results["training_time_s"] = round(time.time() - start, 1)
            ml_results["trainable_params"] = "N/A"
            ml_results["best_epoch"] = "N/A"
            all_results.append(ml_results)
        except Exception as e:
            print(f"  [ERROR] {model_name} failed: {e}")

    # ─── Summary Table ───────────────────────────────────────────────
    total_time = time.time() - total_start

    print(f"\n\n{'='*100}")
    print(f"  MODEL COMPARISON RESULTS")
    print(f"{'='*100}")
    print(f"{'Model':<20s} | {'Bin Acc':>8s} | {'Bin F1':>8s} | {'AUC-ROC':>8s} | "
          f"{'Sev Acc':>8s} | {'Sev F1':>8s} | {'Time(s)':>8s}")
    print(f"{'-'*100}")

    for r in all_results:
        name = r["model"]
        print(f"{name:<20s} | {r['binary_accuracy']:>8.4f} | {r['binary_f1']:>8.4f} | "
              f"{r['binary_auc_roc']:>8.4f} | {r['severity_accuracy']:>8.4f} | "
              f"{r['severity_weighted_f1']:>8.4f} | {r['training_time_s']:>8.1f}")

    print(f"{'='*100}")

    # Find best models
    best_bin_f1 = max(all_results, key=lambda x: x["binary_f1"])
    best_sev_f1 = max(all_results, key=lambda x: x["severity_weighted_f1"])
    print(f"\n  Best Binary F1:   {best_bin_f1['model']} ({best_bin_f1['binary_f1']:.4f})")
    print(f"  Best Severity F1: {best_sev_f1['model']} ({best_sev_f1['severity_weighted_f1']:.4f})")
    print(f"  Total comparison time: {total_time/60:.1f} minutes")

    # ─── Save Results ────────────────────────────────────────────────
    comparison_results = {
        "models": all_results,
        "best_binary_model": best_bin_f1["model"],
        "best_severity_model": best_sev_f1["model"],
        "total_time_minutes": round(total_time / 60, 1),
    }

    results_path = RESULTS_DIR / "model_comparison.json"
    with open(results_path, "w") as f:
        json.dump(comparison_results, f, indent=2)
    print(f"\nComparison results saved to: {results_path}")

    # ─── Feature Importance (for tree models) ────────────────────────
    from src.model_traditional import get_feature_importance
    feature_names = get_feature_names(tabular_cols=TABULAR_FEATURE_COLS)

    importance_results = {}
    for name in ["random_forest", "xgboost"]:
        try:
            imp = get_feature_importance(name, feature_names)
            importance_results[name] = imp
            print(f"\n  Top 10 features ({name}):")
            for i, (feat, score) in enumerate(list(imp.items())[:10]):
                print(f"    {i+1}. {feat}: {score:.4f}")
        except Exception:
            pass

    if importance_results:
        imp_path = RESULTS_DIR / "feature_importances.json"
        with open(imp_path, "w") as f:
            json.dump(importance_results, f, indent=2)
        print(f"\nFeature importances saved to: {imp_path}")


if __name__ == "__main__":
    main()
