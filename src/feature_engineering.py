"""
Feature engineering for traditional ML models.

Extracts statistical features from keypoint sequences so that
non-sequential models (Random Forest, XGBoost, SVM) can operate
on fixed-length feature vectors instead of variable-length time series.

Features per joint (17 joints x 2 coords = 34 channels):
    - Mean, Std, Min, Max, Range
    - Velocity: mean, std, max of frame-to-frame differences
    - Acceleration: mean, std of second-order differences

Total features: 34 channels x 10 stats = 340 + 11 tabular = 351

Usage:
    from src.feature_engineering import extract_statistical_features
    X_features = extract_statistical_features(X_keypoints)
"""

import numpy as np


def extract_statistical_features(X_keypoints: np.ndarray) -> np.ndarray:
    """Extract statistical features from keypoint sequences.

    Args:
        X_keypoints: (N, T, 34) keypoint sequences

    Returns:
        X_features: (N, 340) statistical feature matrix
    """
    N, T, D = X_keypoints.shape
    features = []

    for i in range(N):
        seq = X_keypoints[i]  # (T, 34)
        sample_features = []

        for d in range(D):
            channel = seq[:, d]  # (T,)

            # Basic statistics
            mean = np.mean(channel)
            std = np.std(channel)
            min_val = np.min(channel)
            max_val = np.max(channel)
            range_val = max_val - min_val

            # Velocity (first-order difference)
            velocity = np.diff(channel)
            vel_mean = np.mean(np.abs(velocity)) if len(velocity) > 0 else 0
            vel_std = np.std(velocity) if len(velocity) > 0 else 0
            vel_max = np.max(np.abs(velocity)) if len(velocity) > 0 else 0

            # Acceleration (second-order difference)
            accel = np.diff(velocity) if len(velocity) > 1 else np.array([0])
            acc_mean = np.mean(np.abs(accel))
            acc_std = np.std(accel)

            sample_features.extend([
                mean, std, min_val, max_val, range_val,
                vel_mean, vel_std, vel_max,
                acc_mean, acc_std,
            ])

        features.append(sample_features)

    return np.array(features, dtype=np.float32)


def combine_features(X_statistical: np.ndarray, X_tabular: np.ndarray) -> np.ndarray:
    """Combine statistical keypoint features with tabular gait features.

    Args:
        X_statistical: (N, 340) from extract_statistical_features
        X_tabular:     (N, 11)  from preprocessing

    Returns:
        X_combined: (N, 351)
    """
    return np.hstack([X_statistical, X_tabular]).astype(np.float32)


def get_feature_names(num_keypoint_dims: int = 34, tabular_cols: list = None) -> list:
    """Get human-readable feature names for the combined feature vector."""
    stat_names = ["mean", "std", "min", "max", "range",
                  "vel_mean", "vel_std", "vel_max",
                  "acc_mean", "acc_std"]

    joint_names = [
        "nose_x", "nose_y",
        "l_eye_x", "l_eye_y", "r_eye_x", "r_eye_y",
        "l_ear_x", "l_ear_y", "r_ear_x", "r_ear_y",
        "l_shoulder_x", "l_shoulder_y", "r_shoulder_x", "r_shoulder_y",
        "l_elbow_x", "l_elbow_y", "r_elbow_x", "r_elbow_y",
        "l_wrist_x", "l_wrist_y", "r_wrist_x", "r_wrist_y",
        "l_hip_x", "l_hip_y", "r_hip_x", "r_hip_y",
        "l_knee_x", "l_knee_y", "r_knee_x", "r_knee_y",
        "l_ankle_x", "l_ankle_y", "r_ankle_x", "r_ankle_y",
    ]

    names = []
    for jn in joint_names[:num_keypoint_dims]:
        for sn in stat_names:
            names.append(f"{jn}_{sn}")

    if tabular_cols:
        names.extend(tabular_cols)

    return names


if __name__ == "__main__":
    # Test with dummy data
    X_kp = np.random.randn(10, 130, 34).astype(np.float32)
    X_tab = np.random.randn(10, 11).astype(np.float32)

    X_stat = extract_statistical_features(X_kp)
    X_combined = combine_features(X_stat, X_tab)

    print(f"Keypoint sequences: {X_kp.shape}")
    print(f"Statistical features: {X_stat.shape}")
    print(f"Combined features: {X_combined.shape}")
    print(f"Feature names count: {len(get_feature_names())}")
