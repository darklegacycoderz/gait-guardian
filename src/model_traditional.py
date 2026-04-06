"""
Traditional ML models for gait analysis: Random Forest, XGBoost, SVM.

These models operate on fixed-length statistical feature vectors
extracted from keypoint sequences (not the raw sequences themselves).

Each model solves both tasks:
    1. Binary classification (Normal vs Abnormal)
    2. Severity classification (3-class)

Usage:
    from src.model_traditional import train_traditional_model
    results = train_traditional_model("random_forest", X_train, y_bin_train, ...)
"""

import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("[WARNING] xgboost not installed. Run: pip install xgboost")

from src.config import MODEL_DIR, NUM_SEVERITY_CLASSES, RANDOM_SEED


def create_model(model_name: str, task: str = "binary"):
    """Create a scikit-learn compatible model.

    Args:
        model_name: "random_forest", "xgboost", or "svm"
        task: "binary" or "severity"

    Returns:
        sklearn Pipeline (with scaler for SVM)
    """
    if model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        return clf

    elif model_name == "xgboost":
        if not HAS_XGBOOST:
            raise ImportError("xgboost is not installed. Run: pip install xgboost")
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=RANDOM_SEED,
            eval_metric="logloss" if task == "binary" else "mlogloss",
            use_label_encoder=False,
        )
        return clf

    elif model_name == "svm":
        clf = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_SEED,
        )
        # SVM needs feature scaling
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svm", clf),
        ])

    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_and_evaluate_traditional(
    model_name: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_bin_train: np.ndarray,
    y_bin_test: np.ndarray,
    y_sev_train: np.ndarray,
    y_sev_test: np.ndarray,
    save_models: bool = True,
) -> dict:
    """Train and evaluate a traditional ML model on both tasks.

    Args:
        model_name: "random_forest", "xgboost", or "svm"
        X_train, X_test: feature matrices (N, D)
        y_bin_train, y_bin_test: binary labels
        y_sev_train, y_sev_test: severity labels
        save_models: whether to save trained models to disk

    Returns:
        dict with all evaluation metrics
    """
    results = {"model": model_name}

    # ─── Binary Classification ───────────────────────────────────────
    print(f"\n  Training {model_name} - Binary Classification...")
    bin_model = create_model(model_name, task="binary")
    bin_model.fit(X_train, y_bin_train)

    bin_preds = bin_model.predict(X_test)
    bin_probs = bin_model.predict_proba(X_test)[:, 1]

    results["binary_accuracy"] = float(accuracy_score(y_bin_test, bin_preds))
    results["binary_f1"] = float(f1_score(y_bin_test, bin_preds))
    results["binary_auc_roc"] = float(roc_auc_score(y_bin_test, bin_probs))

    print(f"    Bin Acc: {results['binary_accuracy']:.4f} | "
          f"Bin F1: {results['binary_f1']:.4f} | "
          f"AUC: {results['binary_auc_roc']:.4f}")

    # ─── Severity Classification ─────────────────────────────────────
    # Filter to valid severity labels
    sev_train_mask = y_sev_train >= 0
    sev_test_mask = y_sev_test >= 0

    if sev_train_mask.any() and sev_test_mask.any():
        print(f"  Training {model_name} - Severity Classification...")
        sev_model = create_model(model_name, task="severity")
        sev_model.fit(X_train[sev_train_mask], y_sev_train[sev_train_mask])

        sev_preds = sev_model.predict(X_test[sev_test_mask])
        sev_labels_test = y_sev_test[sev_test_mask]

        results["severity_accuracy"] = float(accuracy_score(sev_labels_test, sev_preds))
        results["severity_weighted_f1"] = float(
            f1_score(sev_labels_test, sev_preds, average="weighted", zero_division=0)
        )

        print(f"    Sev Acc: {results['severity_accuracy']:.4f} | "
              f"Sev F1: {results['severity_weighted_f1']:.4f}")
    else:
        print("  [WARN] Not enough severity labels for evaluation.")
        results["severity_accuracy"] = 0.0
        results["severity_weighted_f1"] = 0.0

    # ─── Save Models ─────────────────────────────────────────────────
    if save_models:
        model_dir = MODEL_DIR / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bin_model, model_dir / "binary_model.pkl")
        if sev_train_mask.any():
            joblib.dump(sev_model, model_dir / "severity_model.pkl")
        print(f"  Models saved to: {model_dir}")

    return results


def get_feature_importance(model_name: str, feature_names: list = None) -> dict:
    """Load a trained model and extract feature importances.

    Works with Random Forest and XGBoost (not SVM).
    """
    model_dir = MODEL_DIR / model_name
    bin_model = joblib.load(model_dir / "binary_model.pkl")

    if model_name == "svm":
        return {"note": "SVM does not provide direct feature importances"}

    if model_name == "random_forest":
        importances = bin_model.feature_importances_
    elif model_name == "xgboost":
        importances = bin_model.feature_importances_
    else:
        return {}

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    # Sort by importance
    indices = np.argsort(importances)[::-1]
    top_20 = {
        feature_names[i]: float(importances[i])
        for i in indices[:20]
    }

    return top_20
