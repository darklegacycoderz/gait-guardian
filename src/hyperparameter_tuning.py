"""
Optuna-based hyperparameter tuning for all 6 gait analysis models.

Systematically searches hyperparameter spaces for:
    1. BiLSTM (deep learning - sequential)
    2. 1D-CNN (deep learning - convolutional)
    3. MLP (deep learning - non-sequential)
    4. Random Forest (traditional ML)
    5. XGBoost (traditional ML)
    6. SVM (traditional ML)

Optimizes for binary F1-score (most clinically relevant metric).
Uses Optuna with MedianPruner for early trial termination.

Usage:
    python -m src.hyperparameter_tuning --model BiLSTM --trials 5      # Quick test
    python -m src.hyperparameter_tuning --model random_forest --trials 100
    python -m src.hyperparameter_tuning --all --trials 100             # All models
    python -m src.hyperparameter_tuning --report                       # Generate plots only
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
except ImportError:
    raise ImportError(
        "Optuna is required for hyperparameter tuning.\n"
        "Install it with: pip install optuna>=3.0.0"
    )

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src.config import (
    MODEL_DIR, RESULTS_DIR, PROCESSED_DIR,
    KEYPOINTS_NPY, TABULAR_NPY, BINARY_LABELS_NPY, SEVERITY_LABELS_NPY,
    SPLIT_INDICES_NPY, NUM_SEVERITY_CLASSES, RANDOM_SEED,
)
from src.model import GaitLSTM
from src.model_cnn import GaitCNN1D
from src.model_mlp import GaitMLP
from src.dataset import GaitDataset, compute_class_weights, compute_binary_pos_weight
from src.feature_engineering import extract_statistical_features, combine_features

warnings.filterwarnings("ignore", category=UserWarning)

# ─── Constants ────────────────────────────────────────────────────────────────
TUNING_DIR = RESULTS_DIR / "tuning"
TUNING_DIR.mkdir(parents=True, exist_ok=True)

SEARCH_EPOCHS = 30        # Reduced epochs during search (speed)
SEARCH_PATIENCE = 7       # Early stopping patience during search
RETRAIN_EPOCHS = 100      # Full epochs for final retrain
RETRAIN_PATIENCE = 15     # Full patience for final retrain

ALL_MODELS = ["BiLSTM", "1D-CNN", "MLP", "random_forest", "xgboost", "svm"]
DL_MODELS = ["BiLSTM", "1D-CNN", "MLP"]
TRAD_MODELS = ["random_forest", "xgboost", "svm"]

# Default hyperparameters (current baselines for comparison)
DEFAULT_PARAMS = {
    "BiLSTM": {
        "hidden_size": 128, "num_layers": 2, "dropout": 0.3,
        "bidirectional": True, "lr": 1e-3, "batch_size": 32,
        "weight_decay": 1e-4, "alpha": 1.0,
    },
    "1D-CNN": {
        "initial_filters": 64, "num_blocks": 3, "kernel_size": 7,
        "dropout": 0.3, "lr": 1e-3, "batch_size": 32,
        "weight_decay": 1e-4, "alpha": 1.0,
    },
    "MLP": {
        "n_layers": 3, "hidden_dim_0": 256, "hidden_dim_1": 128,
        "hidden_dim_2": 64, "dropout": 0.3, "lr": 1e-3,
        "batch_size": 32, "weight_decay": 1e-4, "alpha": 1.0,
    },
    "random_forest": {
        "n_estimators": 300, "max_depth": 15,
        "min_samples_split": 5, "min_samples_leaf": 2,
    },
    "xgboost": {
        "n_estimators": 300, "max_depth": 6, "learning_rate": 0.1,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.1, "reg_lambda": 1.0,
    },
    "svm": {
        "C": 10.0, "gamma": "scale", "kernel": "rbf",
    },
}


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_data():
    """Load all preprocessed data and return as a dict."""
    X_kp = np.load(KEYPOINTS_NPY)
    X_tab = np.load(TABULAR_NPY)
    y_bin = np.load(BINARY_LABELS_NPY)
    y_sev = np.load(SEVERITY_LABELS_NPY)
    splits = np.load(SPLIT_INDICES_NPY)

    train_idx = splits["train"]
    val_idx = splits["val"]
    test_idx = splits["test"]

    # Extract statistical features for MLP + traditional ML
    X_stat = extract_statistical_features(X_kp)
    X_combined = combine_features(X_stat, X_tab)

    return {
        "X_kp": X_kp, "X_tab": X_tab, "X_combined": X_combined,
        "y_bin": y_bin, "y_sev": y_sev,
        "train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx,
    }


# ─── DL Training Helpers ─────────────────────────────────────────────────────

def train_dl_trial(model, train_loader, val_loader, y_bin_train, y_sev_train,
                   lr, weight_decay, alpha, max_epochs, patience, device, trial=None):
    """Train a DL model for a single Optuna trial. Returns best val F1."""
    pos_weight = compute_binary_pos_weight(y_bin_train).to(device)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    sev_weights = compute_class_weights(y_sev_train, NUM_SEVERITY_CLASSES).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=sev_weights, ignore_index=-1)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val_f1 = 0.0
    patience_counter = 0
    best_val_loss = float("inf")

    for epoch in range(1, max_epochs + 1):
        # Train
        model.train()
        for batch in train_loader:
            kp = batch["keypoints"].to(device)
            tab = batch["tabular"].to(device)
            y_b = batch["binary_label"].to(device)
            y_s = batch["severity_label"].to(device)

            optimizer.zero_grad()
            bin_logits, sev_logits = model(kp, tab)
            loss = bce_fn(bin_logits.squeeze(1), y_b)
            sev_mask = y_s >= 0
            if sev_mask.any():
                loss = loss + alpha * ce_fn(sev_logits[sev_mask], y_s[sev_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Validate
        model.eval()
        val_probs, val_labels = [], []
        val_loss_sum, n_val = 0, 0

        with torch.no_grad():
            for batch in val_loader:
                kp = batch["keypoints"].to(device)
                tab = batch["tabular"].to(device)
                y_b = batch["binary_label"].to(device)
                y_s = batch["severity_label"].to(device)

                bin_logits, sev_logits = model(kp, tab)
                loss = bce_fn(bin_logits.squeeze(1), y_b)
                sev_mask = y_s >= 0
                if sev_mask.any():
                    loss = loss + alpha * ce_fn(sev_logits[sev_mask], y_s[sev_mask])

                val_loss_sum += loss.item() * kp.size(0)
                n_val += kp.size(0)

                val_probs.append(torch.sigmoid(bin_logits.squeeze(1)).cpu().numpy())
                val_labels.append(y_b.cpu().numpy())

        val_loss = val_loss_sum / n_val
        scheduler.step(val_loss)

        val_probs = np.concatenate(val_probs)
        val_labels = np.concatenate(val_labels)
        val_preds = (val_probs > 0.5).astype(int)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        # Optuna pruning
        if trial is not None:
            trial.report(val_f1, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if patience_counter >= patience:
            break

    return best_val_f1


def train_mlp_trial(model, X_train, X_val, y_bin_train, y_bin_val,
                    y_sev_train, y_sev_val, lr, weight_decay, alpha,
                    batch_size, max_epochs, patience, device, trial=None):
    """Train MLP model for a single Optuna trial. Returns best val F1."""
    pos_weight = compute_binary_pos_weight(y_bin_train).to(device)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    sev_weights = compute_class_weights(y_sev_train, NUM_SEVERITY_CLASSES).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=sev_weights, ignore_index=-1)

    train_ds = TensorDataset(
        torch.FloatTensor(X_train), torch.FloatTensor(y_bin_train), torch.LongTensor(y_sev_train)
    )
    val_ds = TensorDataset(
        torch.FloatTensor(X_val), torch.FloatTensor(y_bin_val), torch.LongTensor(y_sev_val)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val_f1 = 0.0
    patience_counter = 0
    best_val_loss = float("inf")

    for epoch in range(1, max_epochs + 1):
        # Train
        model.train()
        for X_batch, y_b_batch, y_s_batch in train_loader:
            X_batch = X_batch.to(device)
            y_b_batch = y_b_batch.to(device)
            y_s_batch = y_s_batch.to(device)

            optimizer.zero_grad()
            bin_logits, sev_logits = model(X_batch)
            loss = bce_fn(bin_logits.squeeze(1), y_b_batch)
            sev_mask = y_s_batch >= 0
            if sev_mask.any():
                loss = loss + alpha * ce_fn(sev_logits[sev_mask], y_s_batch[sev_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Validate
        model.eval()
        val_probs, val_labels_list = [], []
        val_loss_sum, n_val = 0, 0

        with torch.no_grad():
            for X_batch, y_b_batch, y_s_batch in val_loader:
                X_batch = X_batch.to(device)
                y_b_batch = y_b_batch.to(device)
                y_s_batch = y_s_batch.to(device)

                bin_logits, sev_logits = model(X_batch)
                loss = bce_fn(bin_logits.squeeze(1), y_b_batch)
                sev_mask = y_s_batch >= 0
                if sev_mask.any():
                    loss = loss + alpha * ce_fn(sev_logits[sev_mask], y_s_batch[sev_mask])

                val_loss_sum += loss.item() * X_batch.size(0)
                n_val += X_batch.size(0)

                val_probs.append(torch.sigmoid(bin_logits.squeeze(1)).cpu().numpy())
                val_labels_list.append(y_b_batch.cpu().numpy())

        val_loss = val_loss_sum / n_val
        scheduler.step(val_loss)

        val_probs = np.concatenate(val_probs)
        val_labels = np.concatenate(val_labels_list)
        val_preds = (val_probs > 0.5).astype(int)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if trial is not None:
            trial.report(val_f1, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if patience_counter >= patience:
            break

    return best_val_f1


# ─── Objective Functions ──────────────────────────────────────────────────────

def create_bilstm_objective(data, device):
    """Create Optuna objective for BiLSTM."""
    def objective(trial):
        # Sample hyperparameters
        hidden_size = trial.suggest_categorical("hidden_size", [64, 128, 256])
        num_layers = trial.suggest_int("num_layers", 1, 3)
        dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.05)
        bidirectional = trial.suggest_categorical("bidirectional", [True, False])
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
        alpha = trial.suggest_float("alpha", 0.3, 2.0, step=0.1)

        train_idx, val_idx = data["train_idx"], data["val_idx"]

        # Create data loaders
        train_ds = GaitDataset(
            data["X_kp"][train_idx], data["X_tab"][train_idx],
            data["y_bin"][train_idx], data["y_sev"][train_idx], augment=True,
        )
        val_ds = GaitDataset(
            data["X_kp"][val_idx], data["X_tab"][val_idx],
            data["y_bin"][val_idx], data["y_sev"][val_idx], augment=False,
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        # Build model
        model = GaitLSTM(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        ).to(device)

        val_f1 = train_dl_trial(
            model, train_loader, val_loader,
            data["y_bin"][train_idx], data["y_sev"][train_idx],
            lr=lr, weight_decay=weight_decay, alpha=alpha,
            max_epochs=SEARCH_EPOCHS, patience=SEARCH_PATIENCE,
            device=device, trial=trial,
        )
        return val_f1

    return objective


def create_cnn_objective(data, device):
    """Create Optuna objective for 1D-CNN."""
    def objective(trial):
        initial_filters = trial.suggest_categorical("initial_filters", [32, 64, 128])
        num_blocks = trial.suggest_int("num_blocks", 2, 4)
        kernel_size = trial.suggest_categorical("kernel_size", [3, 5, 7])
        dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.05)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
        alpha = trial.suggest_float("alpha", 0.3, 2.0, step=0.1)

        train_idx, val_idx = data["train_idx"], data["val_idx"]

        train_ds = GaitDataset(
            data["X_kp"][train_idx], data["X_tab"][train_idx],
            data["y_bin"][train_idx], data["y_sev"][train_idx], augment=True,
        )
        val_ds = GaitDataset(
            data["X_kp"][val_idx], data["X_tab"][val_idx],
            data["y_bin"][val_idx], data["y_sev"][val_idx], augment=False,
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = GaitCNN1D(
            initial_filters=initial_filters,
            num_blocks=num_blocks,
            kernel_size=kernel_size,
            dropout=dropout,
        ).to(device)

        val_f1 = train_dl_trial(
            model, train_loader, val_loader,
            data["y_bin"][train_idx], data["y_sev"][train_idx],
            lr=lr, weight_decay=weight_decay, alpha=alpha,
            max_epochs=SEARCH_EPOCHS, patience=SEARCH_PATIENCE,
            device=device, trial=trial,
        )
        return val_f1

    return objective


def create_mlp_objective(data, device):
    """Create Optuna objective for MLP."""
    def objective(trial):
        n_layers = trial.suggest_int("n_layers", 2, 4)
        hidden_dims = []
        for i in range(n_layers):
            dim = trial.suggest_categorical(f"hidden_dim_{i}", [64, 128, 256, 512])
            hidden_dims.append(dim)

        dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.05)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
        alpha = trial.suggest_float("alpha", 0.3, 2.0, step=0.1)

        train_idx, val_idx = data["train_idx"], data["val_idx"]
        X_combined = data["X_combined"]
        input_dim = X_combined.shape[1]

        model = GaitMLP(
            input_dim=input_dim,
            hidden_dims=tuple(hidden_dims),
            dropout=dropout,
        ).to(device)

        val_f1 = train_mlp_trial(
            model,
            X_combined[train_idx], X_combined[val_idx],
            data["y_bin"][train_idx], data["y_bin"][val_idx],
            data["y_sev"][train_idx], data["y_sev"][val_idx],
            lr=lr, weight_decay=weight_decay, alpha=alpha,
            batch_size=batch_size, max_epochs=SEARCH_EPOCHS,
            patience=SEARCH_PATIENCE, device=device, trial=trial,
        )
        return val_f1

    return objective


def create_rf_objective(data):
    """Create Optuna objective for Random Forest using 3-fold CV."""
    def objective(trial):
        n_estimators = trial.suggest_int("n_estimators", 100, 1000, step=50)
        max_depth = trial.suggest_int("max_depth", 5, 30)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10)

        train_idx = data["train_idx"]
        X_train = data["X_combined"][train_idx]
        y_train = data["y_bin"][train_idx]

        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )

        # 3-fold CV on training set
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        f1_scores = []
        for fold_train, fold_val in skf.split(X_train, y_train):
            clf_fold = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth,
                min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
            )
            clf_fold.fit(X_train[fold_train], y_train[fold_train])
            preds = clf_fold.predict(X_train[fold_val])
            f1_scores.append(f1_score(y_train[fold_val], preds, zero_division=0))

        return np.mean(f1_scores)

    return objective


def create_xgboost_objective(data):
    """Create Optuna objective for XGBoost using 3-fold CV."""
    def objective(trial):
        n_estimators = trial.suggest_int("n_estimators", 100, 1000, step=50)
        max_depth = trial.suggest_int("max_depth", 3, 12)
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        subsample = trial.suggest_float("subsample", 0.6, 1.0, step=0.05)
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.6, 1.0, step=0.05)
        reg_alpha = trial.suggest_float("reg_alpha", 0.0, 1.0, step=0.1)
        reg_lambda = trial.suggest_float("reg_lambda", 0.5, 5.0, step=0.5)

        train_idx = data["train_idx"]
        X_train = data["X_combined"][train_idx]
        y_train = data["y_bin"][train_idx]

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        f1_scores = []
        for fold_train, fold_val in skf.split(X_train, y_train):
            clf = XGBClassifier(
                n_estimators=n_estimators, max_depth=max_depth,
                learning_rate=learning_rate, subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_alpha=reg_alpha, reg_lambda=reg_lambda,
                random_state=RANDOM_SEED, eval_metric="logloss",
                use_label_encoder=False, verbosity=0,
            )
            clf.fit(X_train[fold_train], y_train[fold_train])
            preds = clf.predict(X_train[fold_val])
            f1_scores.append(f1_score(y_train[fold_val], preds, zero_division=0))

        return np.mean(f1_scores)

    return objective


def create_svm_objective(data):
    """Create Optuna objective for SVM using 3-fold CV."""
    def objective(trial):
        C = trial.suggest_float("C", 0.1, 100.0, log=True)
        kernel = trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"])
        gamma_type = trial.suggest_categorical("gamma_type", ["scale", "auto", "float"])
        if gamma_type == "float":
            gamma = trial.suggest_float("gamma_float", 1e-4, 1.0, log=True)
        else:
            gamma = gamma_type

        train_idx = data["train_idx"]
        X_train = data["X_combined"][train_idx]
        y_train = data["y_bin"][train_idx]

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        f1_scores = []
        for fold_train, fold_val in skf.split(X_train, y_train):
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(
                    kernel=kernel, C=C, gamma=gamma,
                    class_weight="balanced", probability=True,
                    random_state=RANDOM_SEED,
                )),
            ])
            clf.fit(X_train[fold_train], y_train[fold_train])
            preds = clf.predict(X_train[fold_val])
            f1_scores.append(f1_score(y_train[fold_val], preds, zero_division=0))

        return np.mean(f1_scores)

    return objective


# ─── Main Tuning Functions ───────────────────────────────────────────────────

def tune_model(model_name, data, n_trials=100, device=None):
    """Run Optuna hyperparameter search for a single model.

    Args:
        model_name: One of ALL_MODELS
        data: Dict from load_data()
        n_trials: Number of Optuna trials
        device: torch device (for DL models)

    Returns:
        dict with best_params, best_value, study stats
    """
    print(f"\n{'='*70}")
    print(f"  TUNING: {model_name} ({n_trials} trials)")
    print(f"{'='*70}")

    # Create study with SQLite storage for resumability
    storage_path = TUNING_DIR / "optuna_studies.db"
    storage = f"sqlite:///{storage_path}"
    study_name = f"gait_{model_name}"

    # Create the objective
    if model_name == "BiLSTM":
        objective = create_bilstm_objective(data, device)
    elif model_name == "1D-CNN":
        objective = create_cnn_objective(data, device)
    elif model_name == "MLP":
        objective = create_mlp_objective(data, device)
    elif model_name == "random_forest":
        objective = create_rf_objective(data)
    elif model_name == "xgboost":
        if not HAS_XGBOOST:
            print("  [SKIP] XGBoost not installed")
            return None
        objective = create_xgboost_objective(data)
    elif model_name == "svm":
        objective = create_svm_objective(data)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Create or load study
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=5) if model_name in DL_MODELS else None
    sampler = TPESampler(seed=RANDOM_SEED)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",  # Maximize F1-score
        pruner=pruner,
        sampler=sampler,
        load_if_exists=True,
    )

    # Calculate remaining trials
    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, n_trials - completed)

    if remaining == 0:
        print(f"  Already completed {completed} trials. Use --reset to start fresh.")
    else:
        print(f"  Running {remaining} trials ({completed} already completed)...")
        start_time = time.time()

        # Suppress Optuna's verbose output
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        study.optimize(objective, n_trials=remaining, show_progress_bar=True)

        elapsed = time.time() - start_time
        print(f"\n  Tuning completed in {elapsed/60:.1f} minutes")

    # Results
    best = study.best_trial
    print(f"\n  Best trial #{best.number}:")
    print(f"    Val F1: {best.value:.4f}")
    print(f"    Parameters:")
    for key, value in best.params.items():
        print(f"      {key}: {value}")

    result = {
        "model": model_name,
        "best_value": best.value,
        "best_params": best.params,
        "best_trial_number": best.number,
        "n_trials_total": len(study.trials),
        "n_trials_completed": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
        "n_trials_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
    }

    # Get parameter importance
    try:
        importance = optuna.importance.get_param_importances(study)
        result["param_importance"] = {k: float(v) for k, v in importance.items()}
        print(f"\n  Parameter importance:")
        for param, imp in importance.items():
            print(f"    {param}: {imp:.4f}")
    except Exception:
        result["param_importance"] = {}

    return result


def tune_all_models(n_trials=100, device=None):
    """Tune all 6 models and save results."""
    print("\n" + "=" * 70)
    print("  HYPERPARAMETER TUNING - ALL MODELS")
    print("=" * 70)

    data = load_data()
    print(f"  Dataset: {len(data['y_bin'])} samples")
    print(f"  Train: {len(data['train_idx'])}, Val: {len(data['val_idx'])}, "
          f"Test: {len(data['test_idx'])}")

    all_results = {}
    total_start = time.time()

    for model_name in ALL_MODELS:
        result = tune_model(model_name, data, n_trials=n_trials, device=device)
        if result is not None:
            all_results[model_name] = result

    total_time = time.time() - total_start

    # Save results
    results_path = TUNING_DIR / "tuning_results.json"
    output = {
        "results": all_results,
        "default_params": DEFAULT_PARAMS,
        "total_time_minutes": round(total_time / 60, 1),
        "n_trials_per_model": n_trials,
    }
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to: {results_path}")

    # Print comparison table
    print_comparison_table(all_results)

    # Generate plots
    generate_tuning_report(all_results)

    return all_results


def print_comparison_table(all_results):
    """Print a formatted comparison table."""
    print(f"\n{'='*80}")
    print(f"  TUNING RESULTS SUMMARY")
    print(f"{'='*80}")
    print(f"  {'Model':<20s} | {'Best Val F1':>12s} | {'Trials':>8s} | {'Pruned':>8s}")
    print(f"  {'-'*60}")

    for model_name, result in all_results.items():
        print(f"  {model_name:<20s} | {result['best_value']:>12.4f} | "
              f"{result['n_trials_completed']:>8d} | {result['n_trials_pruned']:>8d}")

    print(f"  {'='*60}")

    best_model = max(all_results.items(), key=lambda x: x[1]["best_value"])
    print(f"\n  Best overall: {best_model[0]} (F1 = {best_model[1]['best_value']:.4f})")


# ─── Visualization ───────────────────────────────────────────────────────────

def generate_tuning_report(all_results=None):
    """Generate comparison and analysis plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Load results if not provided
    if all_results is None:
        results_path = TUNING_DIR / "tuning_results.json"
        if not results_path.exists():
            print("No tuning results found. Run tuning first.")
            return
        with open(results_path) as f:
            data = json.load(f)
        all_results = data["results"]

    sns.set_style("whitegrid")

    # ─── 1. Tuned F1 Scores Bar Chart ────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))

    models = list(all_results.keys())
    f1_scores = [all_results[m]["best_value"] for m in models]
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#FF9800", "#9C27B0", "#795548"]

    bars = ax.bar(models, f1_scores, color=colors[:len(models)], edgecolor="white", linewidth=1.5)

    for bar, score in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{score:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_ylabel("Best Validation F1-Score", fontsize=13)
    ax.set_title("Hyperparameter Tuning Results - Best F1 per Model", fontsize=15, fontweight="bold")
    ax.set_ylim(0, max(f1_scores) * 1.12)

    plt.tight_layout()
    plt.savefig(TUNING_DIR / "tuning_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {TUNING_DIR / 'tuning_comparison.png'}")

    # ─── 2. Parameter Importance Heatmap ─────────────────────────────
    importance_data = {}
    for model_name, result in all_results.items():
        if result.get("param_importance"):
            importance_data[model_name] = result["param_importance"]

    if importance_data:
        # Get all unique params
        all_params = set()
        for imp in importance_data.values():
            all_params.update(imp.keys())
        all_params = sorted(all_params)

        # Build matrix
        matrix = np.zeros((len(importance_data), len(all_params)))
        model_names = list(importance_data.keys())

        for i, model in enumerate(model_names):
            for j, param in enumerate(all_params):
                matrix[i, j] = importance_data[model].get(param, 0)

        fig, ax = plt.subplots(figsize=(max(14, len(all_params) * 0.8), len(model_names) * 1.2 + 2))
        sns.heatmap(
            matrix, annot=True, fmt=".3f", cmap="YlOrRd",
            xticklabels=all_params, yticklabels=model_names,
            ax=ax, cbar_kws={"label": "Importance"},
        )
        ax.set_title("Hyperparameter Importance per Model", fontsize=15, fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(TUNING_DIR / "tuning_importance.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {TUNING_DIR / 'tuning_importance.png'}")

    # ─── 3. Optimization History per Model ───────────────────────────
    storage_path = TUNING_DIR / "optuna_studies.db"
    if storage_path.exists():
        storage = f"sqlite:///{storage_path}"

        n_models = len(all_results)
        cols = min(3, n_models)
        rows = (n_models + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
        if n_models == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx, model_name in enumerate(all_results.keys()):
            ax = axes[idx]
            try:
                study = optuna.load_study(
                    study_name=f"gait_{model_name}",
                    storage=storage,
                )
                trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
                if trials:
                    values = [t.value for t in trials]
                    best_so_far = [max(values[:i+1]) for i in range(len(values))]

                    ax.plot(range(1, len(values) + 1), values, "o", alpha=0.3,
                            markersize=4, color=colors[idx % len(colors)])
                    ax.plot(range(1, len(best_so_far) + 1), best_so_far, "-",
                            linewidth=2, color=colors[idx % len(colors)], label="Best so far")
                    ax.set_xlabel("Trial")
                    ax.set_ylabel("Val F1")
                    ax.legend(fontsize=8)
            except Exception:
                pass
            ax.set_title(model_name, fontweight="bold")

        # Hide unused axes
        for idx in range(len(all_results), len(axes)):
            axes[idx].set_visible(False)

        fig.suptitle("Optimization History", fontsize=15, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(TUNING_DIR / "tuning_history.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {TUNING_DIR / 'tuning_history.png'}")

    # ─── 4. Best Parameters Summary Table ────────────────────────────
    fig, ax = plt.subplots(figsize=(16, len(all_results) * 1.5 + 2))
    ax.axis("off")

    table_data = []
    for model_name, result in all_results.items():
        params_str = ", ".join(f"{k}={v}" for k, v in list(result["best_params"].items())[:5])
        if len(result["best_params"]) > 5:
            params_str += ", ..."
        table_data.append([
            model_name,
            f"{result['best_value']:.4f}",
            str(result['n_trials_completed']),
            str(result['n_trials_pruned']),
            params_str,
        ])

    table = ax.table(
        cellText=table_data,
        colLabels=["Model", "Best F1", "Completed", "Pruned", "Top Parameters"],
        loc="center",
        cellLoc="left",
        colWidths=[0.12, 0.08, 0.08, 0.08, 0.64],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)

    # Style header
    for j in range(5):
        table[0, j].set_facecolor("#2196F3")
        table[0, j].set_text_props(color="white", fontweight="bold")

    ax.set_title("Hyperparameter Tuning Summary", fontsize=15, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(TUNING_DIR / "tuning_summary_table.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {TUNING_DIR / 'tuning_summary_table.png'}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Optuna hyperparameter tuning for Gait Guardian models"
    )
    parser.add_argument(
        "--model", type=str, choices=ALL_MODELS,
        help="Tune a specific model"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Tune all 6 models"
    )
    parser.add_argument(
        "--trials", type=int, default=100,
        help="Number of Optuna trials per model (default: 100)"
    )
    parser.add_argument(
        "--report", action="store_true",
        help="Generate tuning report plots only (no training)"
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Delete existing studies and start fresh"
    )
    args = parser.parse_args()

    if args.report:
        generate_tuning_report()
        return

    if args.reset:
        db_path = TUNING_DIR / "optuna_studies.db"
        if db_path.exists():
            db_path.unlink()
            print("Existing studies deleted.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.all:
        tune_all_models(n_trials=args.trials, device=device)
    elif args.model:
        data = load_data()
        result = tune_model(args.model, data, n_trials=args.trials, device=device)
        if result:
            # Save single model result
            results_path = TUNING_DIR / f"tuning_{args.model}.json"
            with open(results_path, "w") as f:
                json.dump(result, f, indent=2, default=str)
            print(f"\nResult saved to: {results_path}")
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python -m src.hyperparameter_tuning --model BiLSTM --trials 5")
        print("  python -m src.hyperparameter_tuning --all --trials 100")
        print("  python -m src.hyperparameter_tuning --report")


if __name__ == "__main__":
    main()
