"""
Step 6: Evaluate trained GaitLSTM model and generate visualizations.

Produces:
    - Classification report (precision, recall, F1 per class)
    - Confusion matrices for both tasks
    - Training curves (loss, accuracy)
    - ROC curves

Usage:
    python -m src.evaluate
"""

import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    accuracy_score, f1_score,
)

from src.config import (
    MODEL_DIR, RESULTS_DIR, SEVERITY_LABELS, NUM_SEVERITY_CLASSES,
)
from src.dataset import create_dataloaders
from src.model import GaitLSTM


def load_best_model(device):
    model = GaitLSTM().to(device)
    checkpoint = torch.load(MODEL_DIR / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded best model from epoch {checkpoint['epoch']} "
          f"(val_loss={checkpoint['val_loss']:.4f})")
    return model


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_bin_probs, all_bin_labels = [], []
    all_sev_probs, all_sev_labels = [], []

    for batch in loader:
        kp = batch["keypoints"].to(device)
        tab = batch["tabular"].to(device)
        y_bin = batch["binary_label"]
        y_sev = batch["severity_label"]

        bin_logits, sev_logits = model(kp, tab)

        bin_probs = torch.sigmoid(bin_logits.squeeze(1)).cpu().numpy()
        sev_probs = torch.softmax(sev_logits, dim=1).cpu().numpy()

        all_bin_probs.append(bin_probs)
        all_bin_labels.append(y_bin.numpy())
        all_sev_probs.append(sev_probs)
        all_sev_labels.append(y_sev.numpy())

    bin_probs = np.concatenate(all_bin_probs)
    bin_labels = np.concatenate(all_bin_labels)
    sev_probs = np.concatenate(all_sev_probs)
    sev_labels = np.concatenate(all_sev_labels)

    return bin_probs, bin_labels, sev_probs, sev_labels


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels,
                yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_roc_curve(y_true, y_prob, title, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="blue", lw=2, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")
    return auc


def plot_training_curves(history_path, save_dir):
    with open(history_path, "r") as f:
        history = json.load(f)

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train", color="blue")
    axes[0].plot(epochs, history["val_loss"], label="Validation", color="red")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Binary accuracy
    axes[1].plot(epochs, history["train_bin_acc"], label="Train", color="blue")
    axes[1].plot(epochs, history["val_bin_acc"], label="Validation", color="red")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Binary Classification Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Severity accuracy
    axes[2].plot(epochs, history["train_sev_acc"], label="Train", color="blue")
    axes[2].plot(epochs, history["val_sev_acc"], label="Validation", color="red")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_title("Severity Classification Accuracy")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_dir / "training_curves.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Load model and data
    model = load_best_model(device)
    _, _, test_loader = create_dataloaders()

    # Collect predictions
    bin_probs, bin_labels, sev_probs, sev_labels = collect_predictions(model, test_loader, device)

    bin_preds = (bin_probs > 0.5).astype(int)

    # ─── Binary Classification Results ───────────────────────────────────
    print("\n" + "=" * 60)
    print("BINARY CLASSIFICATION (Normal vs Abnormal)")
    print("=" * 60)
    print(classification_report(bin_labels.astype(int), bin_preds,
                                target_names=["Normal", "Abnormal"]))

    bin_acc = accuracy_score(bin_labels, bin_preds)
    bin_f1 = f1_score(bin_labels, bin_preds)
    print(f"Accuracy: {bin_acc:.4f} | F1: {bin_f1:.4f}")

    plot_confusion_matrix(
        bin_labels.astype(int), bin_preds,
        labels=["Normal", "Abnormal"],
        title="Binary Classification - Confusion Matrix",
        save_path=RESULTS_DIR / "cm_binary.png",
    )

    auc = plot_roc_curve(
        bin_labels, bin_probs,
        title="Binary Classification - ROC Curve",
        save_path=RESULTS_DIR / "roc_binary.png",
    )
    print(f"AUC-ROC: {auc:.4f}")

    # ─── Severity Classification Results ─────────────────────────────────
    sev_mask = sev_labels >= 0
    if sev_mask.any():
        sev_labels_valid = sev_labels[sev_mask]
        sev_probs_valid = sev_probs[sev_mask]
        sev_preds_valid = sev_probs_valid.argmax(axis=1)

        print("\n" + "=" * 60)
        print(f"SEVERITY CLASSIFICATION ({NUM_SEVERITY_CLASSES} classes)")
        print("=" * 60)

        present_classes = sorted(np.unique(sev_labels_valid))
        target_names = [SEVERITY_LABELS[i] for i in present_classes]

        print(classification_report(sev_labels_valid, sev_preds_valid,
                                    labels=present_classes, target_names=target_names))

        sev_acc = accuracy_score(sev_labels_valid, sev_preds_valid)
        sev_f1 = f1_score(sev_labels_valid, sev_preds_valid, average="weighted")
        print(f"Accuracy: {sev_acc:.4f} | Weighted F1: {sev_f1:.4f}")

        plot_confusion_matrix(
            sev_labels_valid, sev_preds_valid,
            labels=target_names,
            title="Severity Classification - Confusion Matrix",
            save_path=RESULTS_DIR / "cm_severity.png",
        )
    else:
        print("\nNo severity labels available in test set - skipping severity evaluation.")
        sev_acc = 0
        sev_f1 = 0

    # ─── Training Curves ─────────────────────────────────────────────────
    history_path = RESULTS_DIR / "training_history.json"
    if history_path.exists():
        print("\nPlotting training curves...")
        plot_training_curves(history_path, RESULTS_DIR)

    # ─── Summary ─────────────────────────────────────────────────────────
    summary = {
        "binary_accuracy": float(bin_acc),
        "binary_f1": float(bin_f1),
        "binary_auc_roc": float(auc),
        "severity_accuracy": float(sev_acc),
        "severity_weighted_f1": float(sev_f1),
    }
    summary_path = RESULTS_DIR / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEvaluation summary saved to: {summary_path}")
    print("\nAll results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
