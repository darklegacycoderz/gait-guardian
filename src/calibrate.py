"""
Confidence Calibration for Gait Guardian models.

Post-hoc calibration ensures that model confidence scores reflect actual accuracy.
For example, when the model says "90% confident", it should be correct ~90% of the time.

Methods:
    - Temperature Scaling (deep learning models): learns a single temperature T
      that divides logits before softmax/sigmoid
    - Isotonic Regression (traditional ML models): non-parametric monotonic mapping
      from raw probabilities to calibrated probabilities

Usage:
    python -m src.calibrate              # Calibrate all 6 models
    python -m src.calibrate --model BiLSTM  # Calibrate one model
    python -m src.calibrate --plot       # Generate reliability diagrams only
"""

import argparse
import json
import numpy as np
import torch
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve

from src.config import (
    MODEL_DIR, PROCESSED_DIR, RESULTS_DIR,
    KEYPOINTS_NPY, TABULAR_NPY, BINARY_LABELS_NPY, SEVERITY_LABELS_NPY,
    SPLIT_INDICES_NPY, SEQUENCE_LENGTH,
    SEVERITY_LABELS, NUM_SEVERITY_CLASSES,
)
from src.feature_engineering import extract_statistical_features
from src.model import GaitLSTM
from src.model_cnn import GaitCNN1D
from src.model_mlp import GaitMLP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CALIBRATION_DIR = MODEL_DIR / "calibration"
CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)

ALL_MODELS = ["BiLSTM", "1D-CNN", "MLP", "random_forest", "xgboost", "svm"]
DL_MODELS = ["BiLSTM", "1D-CNN", "MLP"]
TRAD_MODELS = ["random_forest", "xgboost", "svm"]


# ─── Data Loading ──────────────────────────────────────────────────────────────

def load_validation_data():
    """Load the validation split data for calibration fitting."""
    X_kp = np.load(KEYPOINTS_NPY)    # (N, 130, 34)
    X_tab = np.load(TABULAR_NPY)     # (N, 11)
    y_bin = np.load(BINARY_LABELS_NPY)  # (N,)
    y_sev = np.load(SEVERITY_LABELS_NPY)  # (N,)
    splits = np.load(SPLIT_INDICES_NPY)

    val_idx = splits["val"]

    # Statistical features for MLP/traditional models
    X_stat = extract_statistical_features(X_kp[val_idx])  # (N_val, 340)
    X_combined = np.hstack([X_stat, X_tab[val_idx]])  # (N_val, 351)

    return {
        "kp": X_kp[val_idx],      # (N_val, 130, 34)
        "tab": X_tab[val_idx],     # (N_val, 11)
        "combined": X_combined,     # (N_val, 351)
        "y_bin": y_bin[val_idx],
        "y_sev": y_sev[val_idx],
    }


# ─── Model Loading ────────────────────────────────────────────────────────────

def load_model(model_name):
    """Load a trained model."""
    if model_name == "BiLSTM":
        model = GaitLSTM().to(DEVICE)
        ckpt_path = MODEL_DIR / "BiLSTM_best.pt"
        if not ckpt_path.exists():
            ckpt_path = MODEL_DIR / "best_model.pt"
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return ("sequential", model)

    elif model_name == "1D-CNN":
        model = GaitCNN1D().to(DEVICE)
        ckpt = torch.load(MODEL_DIR / "1D-CNN_best.pt", map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return ("sequential", model)

    elif model_name == "MLP":
        tab_mean = np.load(PROCESSED_DIR / "tabular_mean.npy")
        input_dim = 340 + len(tab_mean)
        model = GaitMLP(input_dim=input_dim).to(DEVICE)
        ckpt = torch.load(MODEL_DIR / "MLP_best.pt", map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return ("mlp", model)

    elif model_name in TRAD_MODELS:
        model_dir = MODEL_DIR / model_name
        bin_model = joblib.load(model_dir / "binary_model.pkl")
        sev_model = joblib.load(model_dir / "severity_model.pkl")
        return ("traditional", (bin_model, sev_model))

    else:
        raise ValueError(f"Unknown model: {model_name}")


# ─── Collect Raw Predictions ──────────────────────────────────────────────────

def collect_predictions(model_name, val_data):
    """Get raw predictions (logits for DL, probabilities for traditional) on validation set."""
    model_type, model = load_model(model_name)

    if model_type == "sequential":
        kp_tensor = torch.FloatTensor(val_data["kp"]).to(DEVICE)
        tab_tensor = torch.FloatTensor(val_data["tab"]).to(DEVICE)
        with torch.no_grad():
            bin_logits, sev_logits = model(kp_tensor, tab_tensor)
        bin_logits_np = bin_logits.squeeze(1).cpu().numpy()
        sev_logits_np = sev_logits.cpu().numpy()
        bin_probs = 1.0 / (1.0 + np.exp(-bin_logits_np))  # sigmoid
        sev_probs = _softmax(sev_logits_np)
        return {
            "bin_logits": bin_logits_np,
            "sev_logits": sev_logits_np,
            "bin_probs": bin_probs,
            "sev_probs": sev_probs,
            "has_logits": True,
        }

    elif model_type == "mlp":
        combined_tensor = torch.FloatTensor(val_data["combined"]).to(DEVICE)
        with torch.no_grad():
            bin_logits, sev_logits = model(combined_tensor)
        bin_logits_np = bin_logits.squeeze(1).cpu().numpy()
        sev_logits_np = sev_logits.cpu().numpy()
        bin_probs = 1.0 / (1.0 + np.exp(-bin_logits_np))
        sev_probs = _softmax(sev_logits_np)
        return {
            "bin_logits": bin_logits_np,
            "sev_logits": sev_logits_np,
            "bin_probs": bin_probs,
            "sev_probs": sev_probs,
            "has_logits": True,
        }

    elif model_type == "traditional":
        bin_model, sev_model = model
        features = val_data["combined"]
        bin_probs = bin_model.predict_proba(features)[:, 1]
        sev_probs = sev_model.predict_proba(features)
        # Pad if needed
        if sev_probs.shape[1] < NUM_SEVERITY_CLASSES:
            padded = np.zeros((sev_probs.shape[0], NUM_SEVERITY_CLASSES))
            padded[:, :sev_probs.shape[1]] = sev_probs
            sev_probs = padded
        return {
            "bin_probs": bin_probs,
            "sev_probs": sev_probs,
            "has_logits": False,
        }


def _softmax(logits):
    """Numerically stable softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


# ─── Temperature Scaling ──────────────────────────────────────────────────────

def fit_temperature_binary(logits, labels):
    """Find optimal temperature T for binary sigmoid calibration.

    Minimizes negative log-likelihood: -[y*log(σ(z/T)) + (1-y)*log(1-σ(z/T))]
    """
    def nll(T):
        scaled = logits / T
        probs = 1.0 / (1.0 + np.exp(-scaled))
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        return -np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))

    result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return result.x


def fit_temperature_multiclass(logits, labels):
    """Find optimal temperature T for multiclass softmax calibration.

    Minimizes negative log-likelihood: -log(softmax(z/T)[y])
    """
    valid_mask = labels >= 0
    if not valid_mask.any():
        return 1.0

    valid_logits = logits[valid_mask]
    valid_labels = labels[valid_mask].astype(int)

    def nll(T):
        scaled = valid_logits / T
        probs = _softmax(scaled)
        probs = np.clip(probs, 1e-7, 1.0)
        log_probs = np.log(probs[np.arange(len(valid_labels)), valid_labels])
        return -np.mean(log_probs)

    result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return result.x


def apply_temperature_binary(logits, temperature):
    """Apply temperature scaling to binary logits."""
    scaled = logits / temperature
    return 1.0 / (1.0 + np.exp(-scaled))


def apply_temperature_multiclass(logits, temperature):
    """Apply temperature scaling to multiclass logits."""
    scaled = logits / temperature
    return _softmax(scaled)


# ─── Isotonic Regression ──────────────────────────────────────────────────────

def fit_isotonic_binary(probs, labels):
    """Fit isotonic regression for binary probability calibration."""
    ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    ir.fit(probs, labels)
    return ir


def fit_isotonic_multiclass(probs, labels):
    """Fit per-class isotonic regression for multiclass calibration."""
    valid_mask = labels >= 0
    if not valid_mask.any():
        return None

    valid_probs = probs[valid_mask]
    valid_labels = labels[valid_mask].astype(int)

    calibrators = []
    for c in range(NUM_SEVERITY_CLASSES):
        binary_labels = (valid_labels == c).astype(float)
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        ir.fit(valid_probs[:, c], binary_labels)
        calibrators.append(ir)

    return calibrators


def apply_isotonic_multiclass(probs, calibrators):
    """Apply per-class isotonic regression and renormalize."""
    calibrated = np.zeros_like(probs)
    for c, ir in enumerate(calibrators):
        calibrated[:, c] = ir.transform(probs[:, c])
    # Renormalize to sum to 1
    row_sums = calibrated.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    calibrated = calibrated / row_sums
    return calibrated


# ─── Metrics ──────────────────────────────────────────────────────────────────

def expected_calibration_error(probs, labels, n_bins=10):
    """Compute Expected Calibration Error (ECE).

    ECE = Σ (|bin_count|/N) * |accuracy(bin) - confidence(bin)|
    Lower is better. 0 = perfectly calibrated.
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(labels)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (probs > lo) & (probs <= hi) if i > 0 else (probs >= lo) & (probs <= hi)

        if in_bin.sum() == 0:
            continue

        bin_acc = labels[in_bin].mean()
        bin_conf = probs[in_bin].mean()
        ece += (in_bin.sum() / total) * abs(bin_acc - bin_conf)

    return ece


def multiclass_ece(probs, labels, n_bins=10):
    """ECE for multiclass: average per-class ECE weighted by class frequency."""
    valid_mask = labels >= 0
    if not valid_mask.any():
        return 0.0

    valid_probs = probs[valid_mask]
    valid_labels = labels[valid_mask].astype(int)

    ece_total = 0.0
    total_weight = 0.0

    for c in range(NUM_SEVERITY_CLASSES):
        class_mask = valid_labels == c
        if class_mask.sum() < 2:
            continue
        # Treat as binary: this class vs rest
        binary_labels = class_mask.astype(float)
        class_probs = valid_probs[:, c]
        class_ece = expected_calibration_error(class_probs, binary_labels, n_bins=n_bins)
        weight = class_mask.sum()
        ece_total += class_ece * weight
        total_weight += weight

    return ece_total / total_weight if total_weight > 0 else 0.0


# ─── Main Calibration Pipeline ───────────────────────────────────────────────

def calibrate_model(model_name, val_data):
    """Calibrate a single model. Returns calibration results dict."""
    print(f"\n{'─'*50}")
    print(f"  Calibrating: {model_name}")
    print(f"{'─'*50}")

    preds = collect_predictions(model_name, val_data)
    y_bin = val_data["y_bin"]
    y_sev = val_data["y_sev"]

    result = {"model": model_name}

    # ─── Binary Calibration ─────────────────────────────────────────
    raw_bin_probs = preds["bin_probs"]

    # ECE before calibration
    bin_preds = (raw_bin_probs > 0.5).astype(float)
    max_probs = np.where(bin_preds == 1, raw_bin_probs, 1 - raw_bin_probs)
    ece_before_bin = expected_calibration_error(max_probs, (bin_preds == y_bin).astype(float))

    if preds["has_logits"]:
        # Temperature scaling for DL models
        T_bin = fit_temperature_binary(preds["bin_logits"], y_bin)
        cal_bin_probs = apply_temperature_binary(preds["bin_logits"], T_bin)
        calibrator_bin = {"method": "temperature_scaling", "temperature": float(T_bin)}
        print(f"  Binary temperature: T = {T_bin:.4f}")
    else:
        # Isotonic regression for traditional models
        ir_bin = fit_isotonic_binary(raw_bin_probs, y_bin)
        cal_bin_probs = ir_bin.transform(raw_bin_probs)
        calibrator_bin = {"method": "isotonic_regression", "model": ir_bin}
        print(f"  Binary: Isotonic regression fitted")

    # ECE after calibration
    cal_bin_preds = (cal_bin_probs > 0.5).astype(float)
    cal_max_probs = np.where(cal_bin_preds == 1, cal_bin_probs, 1 - cal_bin_probs)
    ece_after_bin = expected_calibration_error(cal_max_probs, (cal_bin_preds == y_bin).astype(float))

    result["binary"] = {
        "ece_before": round(float(ece_before_bin), 6),
        "ece_after": round(float(ece_after_bin), 6),
        "improvement": round(float(ece_before_bin - ece_after_bin), 6),
        "method": calibrator_bin["method"],
    }
    if "temperature" in calibrator_bin:
        result["binary"]["temperature"] = calibrator_bin["temperature"]

    print(f"  Binary ECE: {ece_before_bin:.4f} → {ece_after_bin:.4f} "
          f"({'↓' if ece_after_bin < ece_before_bin else '↑'} "
          f"{abs(ece_before_bin - ece_after_bin):.4f})")

    # ─── Severity Calibration ───────────────────────────────────────
    raw_sev_probs = preds["sev_probs"]
    ece_before_sev = multiclass_ece(raw_sev_probs, y_sev)

    if preds["has_logits"]:
        T_sev = fit_temperature_multiclass(preds["sev_logits"], y_sev)
        cal_sev_probs = apply_temperature_multiclass(preds["sev_logits"], T_sev)
        calibrator_sev = {"method": "temperature_scaling", "temperature": float(T_sev)}
        print(f"  Severity temperature: T = {T_sev:.4f}")
    else:
        ir_sev = fit_isotonic_multiclass(raw_sev_probs, y_sev)
        if ir_sev is not None:
            cal_sev_probs = apply_isotonic_multiclass(raw_sev_probs, ir_sev)
            calibrator_sev = {"method": "isotonic_regression", "models": ir_sev}
        else:
            cal_sev_probs = raw_sev_probs
            calibrator_sev = {"method": "none"}
        print(f"  Severity: Isotonic regression fitted")

    ece_after_sev = multiclass_ece(cal_sev_probs, y_sev)

    result["severity"] = {
        "ece_before": round(float(ece_before_sev), 6),
        "ece_after": round(float(ece_after_sev), 6),
        "improvement": round(float(ece_before_sev - ece_after_sev), 6),
        "method": calibrator_sev["method"],
    }
    if "temperature" in calibrator_sev:
        result["severity"]["temperature"] = calibrator_sev["temperature"]

    print(f"  Severity ECE: {ece_before_sev:.4f} → {ece_after_sev:.4f} "
          f"({'↓' if ece_after_sev < ece_before_sev else '↑'} "
          f"{abs(ece_before_sev - ece_after_sev):.4f})")

    # ─── Save Calibrators ──────────────────────────────────────────
    save_calibrator(model_name, "binary", calibrator_bin)
    save_calibrator(model_name, "severity", calibrator_sev)

    # Store raw/calibrated probs for plotting
    result["_raw_bin_probs"] = raw_bin_probs
    result["_cal_bin_probs"] = cal_bin_probs
    result["_raw_sev_probs"] = raw_sev_probs
    result["_cal_sev_probs"] = cal_sev_probs

    return result


def save_calibrator(model_name, task, calibrator_info):
    """Save calibrator to disk."""
    save_data = {"method": calibrator_info["method"]}

    if calibrator_info["method"] == "temperature_scaling":
        save_data["temperature"] = calibrator_info["temperature"]
    elif calibrator_info["method"] == "isotonic_regression":
        if "model" in calibrator_info:
            save_data["model"] = calibrator_info["model"]
        elif "models" in calibrator_info:
            save_data["models"] = calibrator_info["models"]

    path = CALIBRATION_DIR / f"{model_name}_{task}_calibrator.pkl"
    joblib.dump(save_data, path)
    print(f"  Saved: {path.name}")


def load_calibrator(model_name, task):
    """Load a saved calibrator. Returns None if not found."""
    path = CALIBRATION_DIR / f"{model_name}_{task}_calibrator.pkl"
    if not path.exists():
        return None
    return joblib.load(path)


# ─── Public API for predict.py ───────────────────────────────────────────────

def calibrate_binary_prob(model_name, raw_prob, raw_logit=None):
    """Calibrate a single binary probability.

    Args:
        model_name: model identifier
        raw_prob: raw sigmoid/predict_proba output (float)
        raw_logit: raw logit before sigmoid (float, optional for DL models)

    Returns:
        calibrated probability (float), or raw_prob if no calibrator found
    """
    cal = load_calibrator(model_name, "binary")
    if cal is None:
        return float(raw_prob)

    if cal["method"] == "temperature_scaling" and raw_logit is not None:
        scaled = raw_logit / cal["temperature"]
        return float(1.0 / (1.0 + np.exp(-scaled)))
    elif cal["method"] == "isotonic_regression":
        return float(cal["model"].transform([raw_prob])[0])

    return float(raw_prob)


def calibrate_severity_probs(model_name, raw_probs, raw_logits=None):
    """Calibrate severity class probabilities.

    Args:
        model_name: model identifier
        raw_probs: raw softmax/predict_proba output, shape (num_classes,)
        raw_logits: raw logits before softmax, shape (num_classes,), optional

    Returns:
        calibrated probabilities (numpy array), or raw_probs if no calibrator
    """
    cal = load_calibrator(model_name, "severity")
    if cal is None:
        return raw_probs

    if cal["method"] == "temperature_scaling" and raw_logits is not None:
        scaled = raw_logits / cal["temperature"]
        # softmax
        shifted = scaled - np.max(scaled)
        exp = np.exp(shifted)
        return exp / np.sum(exp)
    elif cal["method"] == "isotonic_regression" and "models" in cal:
        calibrated = np.zeros_like(raw_probs)
        for c, ir in enumerate(cal["models"]):
            calibrated[c] = ir.transform([raw_probs[c]])[0]
        total = calibrated.sum()
        if total > 0:
            calibrated = calibrated / total
        return calibrated

    return raw_probs


# ─── Plotting ────────────────────────────────────────────────────────────────

def plot_reliability_diagrams(all_results, y_bin, y_sev):
    """Generate reliability diagrams (calibration curves) for all models."""
    n_models = len(all_results)
    fig, axes = plt.subplots(2, n_models, figsize=(5 * n_models, 10))

    if n_models == 1:
        axes = axes.reshape(2, 1)

    model_colors = {
        "BiLSTM": "#2196F3", "1D-CNN": "#FF5722", "MLP": "#4CAF50",
        "random_forest": "#FF9800", "xgboost": "#9C27B0", "svm": "#795548",
    }

    for i, result in enumerate(all_results):
        model_name = result["model"]
        color = model_colors.get(model_name, "#333333")

        # ─── Binary reliability diagram (top row) ────────────────
        ax = axes[0, i]
        raw_probs = result["_raw_bin_probs"]
        cal_probs = result["_cal_bin_probs"]

        # Raw calibration curve
        try:
            frac_pos_raw, mean_pred_raw = calibration_curve(y_bin, raw_probs, n_bins=8)
            ax.plot(mean_pred_raw, frac_pos_raw, "s-", color=color, alpha=0.6,
                    label=f"Raw (ECE={result['binary']['ece_before']:.3f})")
        except ValueError:
            pass

        # Calibrated calibration curve
        try:
            frac_pos_cal, mean_pred_cal = calibration_curve(y_bin, cal_probs, n_bins=8)
            ax.plot(mean_pred_cal, frac_pos_cal, "o-", color=color,
                    label=f"Calibrated (ECE={result['binary']['ece_after']:.3f})")
        except ValueError:
            pass

        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Perfect")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(f"{model_name}\nBinary Calibration")
        ax.legend(fontsize=7, loc="upper left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.2)

        # ─── Severity reliability diagram (bottom row) ───────────
        ax = axes[1, i]
        raw_sev = result["_raw_sev_probs"]
        cal_sev = result["_cal_sev_probs"]

        valid_mask = y_sev >= 0
        if valid_mask.any():
            for c in range(NUM_SEVERITY_CLASSES):
                class_labels = (y_sev[valid_mask] == c).astype(float)
                sev_colors = ["#4CAF50", "#FF9800", "#F44336"]

                try:
                    frac_raw, mean_raw = calibration_curve(
                        class_labels, raw_sev[valid_mask, c], n_bins=5)
                    ax.plot(mean_raw, frac_raw, "s--", color=sev_colors[c], alpha=0.4,
                            markersize=4)
                except ValueError:
                    pass

                try:
                    frac_cal, mean_cal = calibration_curve(
                        class_labels, cal_sev[valid_mask, c], n_bins=5)
                    ax.plot(mean_cal, frac_cal, "o-", color=sev_colors[c],
                            label=f"Class {c}", markersize=5)
                except ValueError:
                    pass

        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(f"{model_name}\nSeverity Calibration")
        ax.legend(fontsize=7, loc="upper left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.2)

    plt.suptitle("Reliability Diagrams (Calibration Curves)\n"
                 "Dashed = Raw | Solid = Calibrated | Diagonal = Perfect",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    save_path = RESULTS_DIR / "calibration_curves.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nReliability diagrams saved to: {save_path}")


def plot_ece_comparison(all_results):
    """Bar chart comparing ECE before and after calibration."""
    models = [r["model"] for r in all_results]
    ece_before_bin = [r["binary"]["ece_before"] for r in all_results]
    ece_after_bin = [r["binary"]["ece_after"] for r in all_results]
    ece_before_sev = [r["severity"]["ece_before"] for r in all_results]
    ece_after_sev = [r["severity"]["ece_after"] for r in all_results]

    x = np.arange(len(models))
    width = 0.2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Binary ECE
    bars1 = ax1.bar(x - width/2, ece_before_bin, width, label="Before", color="#ef5350", alpha=0.7)
    bars2 = ax1.bar(x + width/2, ece_after_bin, width, label="After", color="#66BB6A", alpha=0.7)
    ax1.set_xlabel("Model")
    ax1.set_ylabel("Expected Calibration Error (ECE)")
    ax1.set_title("Binary Classification - Calibration Improvement")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15, ha="right")
    ax1.legend()
    ax1.grid(True, alpha=0.2, axis="y")

    # Add value labels
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)

    # Severity ECE
    bars3 = ax2.bar(x - width/2, ece_before_sev, width, label="Before", color="#ef5350", alpha=0.7)
    bars4 = ax2.bar(x + width/2, ece_after_sev, width, label="After", color="#66BB6A", alpha=0.7)
    ax2.set_xlabel("Model")
    ax2.set_ylabel("Expected Calibration Error (ECE)")
    ax2.set_title("Severity Classification - Calibration Improvement")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=15, ha="right")
    ax2.legend()
    ax2.grid(True, alpha=0.2, axis="y")

    for bar in bars3:
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
    for bar in bars4:
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)

    plt.suptitle("Expected Calibration Error: Before vs After Calibration\n(Lower is Better)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    save_path = RESULTS_DIR / "calibration_ece_comparison.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"ECE comparison chart saved to: {save_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Calibrate model confidence scores")
    parser.add_argument("--model", type=str, default="all",
                        choices=ALL_MODELS + ["all"],
                        help="Model to calibrate (default: all)")
    parser.add_argument("--plot", action="store_true",
                        help="Only generate plots from existing calibration data")
    args = parser.parse_args()

    print("=" * 60)
    print("  Gait Guardian - Confidence Calibration")
    print("=" * 60)
    print(f"  Device: {DEVICE}")
    print(f"  Calibration dir: {CALIBRATION_DIR}")

    # Load validation data
    print("\nLoading validation data...")
    val_data = load_validation_data()
    n_val = len(val_data["y_bin"])
    print(f"  Validation samples: {n_val}")
    print(f"  Binary distribution: {(val_data['y_bin']==0).sum()} normal, "
          f"{(val_data['y_bin']==1).sum()} abnormal")

    valid_sev = val_data["y_sev"][val_data["y_sev"] >= 0]
    if len(valid_sev) > 0:
        for c in range(NUM_SEVERITY_CLASSES):
            print(f"  Severity class {c} ({SEVERITY_LABELS[c]}): {(valid_sev==c).sum()}")

    # Calibrate models
    models_to_calibrate = ALL_MODELS if args.model == "all" else [args.model]
    all_results = []

    for model_name in models_to_calibrate:
        try:
            result = calibrate_model(model_name, val_data)
            all_results.append(result)
        except Exception as e:
            print(f"\n  [ERROR] Failed to calibrate {model_name}: {e}")
            import traceback
            traceback.print_exc()

    if not all_results:
        print("\nNo models were successfully calibrated.")
        return

    # ─── Summary Table ────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  CALIBRATION SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Model':<16} {'Binary ECE':<22} {'Severity ECE':<22} {'Method'}")
    print(f"  {'─'*14}   {'─'*20}   {'─'*20}   {'─'*15}")

    for r in all_results:
        b = r["binary"]
        s = r["severity"]
        b_arrow = "↓" if b["ece_after"] < b["ece_before"] else "↑"
        s_arrow = "↓" if s["ece_after"] < s["ece_before"] else "↑"
        print(f"  {r['model']:<16} "
              f"{b['ece_before']:.4f} → {b['ece_after']:.4f} {b_arrow}  "
              f"{s['ece_before']:.4f} → {s['ece_after']:.4f} {s_arrow}  "
              f"{b['method'][:15]}")
    print(f"{'='*70}")

    # ─── Save Summary ────────────────────────────────────────────
    summary = {
        "num_validation_samples": n_val,
        "models": [{k: v for k, v in r.items() if not k.startswith("_")}
                   for r in all_results],
    }
    summary_path = RESULTS_DIR / "calibration_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nCalibration summary saved to: {summary_path}")

    # ─── Generate Plots ──────────────────────────────────────────
    print("\nGenerating calibration plots...")
    plot_reliability_diagrams(all_results, val_data["y_bin"], val_data["y_sev"])
    plot_ece_comparison(all_results)

    print("\nCalibration complete! Predictions will now include calibrated confidence scores.")
    print("Run `python demo.py` or `python app.py` to see calibrated predictions.")


if __name__ == "__main__":
    main()
