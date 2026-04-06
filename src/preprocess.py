"""
Step 2: Preprocess extracted keypoints and build training-ready arrays.

- Loads per-video keypoint .npy files (from extract_keypoints.py)
- Normalizes coordinates relative to bounding box
- Resamples to fixed sequence length (130 frames)
- Loads tabular features and labels from Excel files
- Saves processed arrays as .npy files

Usage:
    python -m src.preprocess
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import (
    PROCESSED_DIR, KEYPOINTS_JSON, LABEL_ABNORMAL_XLSX, SEVERITY_XLSX,
    SEQUENCE_LENGTH, NUM_KEYPOINTS, KEYPOINT_DIM,
    TABULAR_FEATURE_COLS, KEYPOINTS_NPY, TABULAR_NPY,
    BINARY_LABELS_NPY, SEVERITY_LABELS_NPY, VIDEO_IDS_NPY,
    SPLIT_INDICES_NPY, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED,
    SEVERITY_REMAP,
)

RAW_KP_DIR = PROCESSED_DIR / "keypoints_raw"


def normalize_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """Normalize keypoints to [0, 1] using per-frame bounding box."""
    normalized = np.zeros_like(keypoints)
    for t in range(keypoints.shape[0]):
        frame = keypoints[t]  # (17, 2)
        nonzero_mask = np.any(frame != 0, axis=1)
        if not nonzero_mask.any():
            continue
        valid = frame[nonzero_mask]
        x_min, y_min = valid.min(axis=0)
        x_max, y_max = valid.max(axis=0)
        w = x_max - x_min if x_max > x_min else 1.0
        h = y_max - y_min if y_max > y_min else 1.0
        normalized[t, :, 0] = (frame[:, 0] - x_min) / w
        normalized[t, :, 1] = (frame[:, 1] - y_min) / h
        normalized[t][~nonzero_mask] = 0.0
    return normalized


def resample_sequence(keypoints: np.ndarray, target_len: int) -> np.ndarray:
    """Resample a keypoint sequence to a fixed number of frames using interpolation."""
    T = keypoints.shape[0]
    if T == target_len:
        return keypoints
    if T < 2:
        return np.zeros((target_len, keypoints.shape[1], keypoints.shape[2]), dtype=np.float32)

    flat = keypoints.reshape(T, -1)  # (T, 34)
    x_old = np.linspace(0, 1, T)
    x_new = np.linspace(0, 1, target_len)
    interpolator = interp1d(x_old, flat, axis=0, kind="linear")
    resampled = interpolator(x_new)  # (target_len, 34)
    return resampled.reshape(target_len, keypoints.shape[1], keypoints.shape[2]).astype(np.float32)


def load_keypoints_from_json() -> dict:
    """Load keypoints from the existing keyPoints.json and group by video ID."""
    print("Loading keyPoints.json...")
    with open(KEYPOINTS_JSON, "r") as f:
        data = json.load(f)

    imgnames = data["imgname"]
    parts = data["part"]

    video_frames = {}
    for i, name in enumerate(imgnames):
        # Format: "001_color_down27.jpg" → video_id = "001"
        video_id = name.split("_color")[0]
        if video_id not in video_frames:
            video_frames[video_id] = []
        kp = np.array(parts[i], dtype=np.float32)  # (17, 2)
        video_frames[video_id].append(kp)

    result = {}
    for vid, frames in video_frames.items():
        result[vid] = np.array(frames, dtype=np.float32)  # (T, 17, 2)

    print(f"  Loaded {len(result)} videos from keyPoints.json")
    return result


def load_keypoints_from_npy() -> dict:
    """Load per-video keypoint .npy files from MediaPipe extraction."""
    result = {}
    if not RAW_KP_DIR.exists():
        return result

    for f in sorted(RAW_KP_DIR.glob("*.npy")):
        video_id = f.stem  # e.g., "001"
        kp = np.load(f)  # (T, 17, 2)
        if kp.shape[0] > 0:
            result[video_id] = kp

    print(f"  Loaded {len(result)} videos from MediaPipe .npy files")
    return result


def load_labels() -> tuple:
    """Load binary and severity labels, return aligned DataFrames."""
    # Binary labels
    df_binary = pd.read_excel(LABEL_ABNORMAL_XLSX, sheet_name="Machine automatic")
    df_binary["video_id"] = df_binary["NO."].astype(str).str.replace("_color.json", "", regex=False)
    df_binary["video_id"] = df_binary["video_id"].str.zfill(3)

    # Severity labels
    df_severity = pd.read_excel(SEVERITY_XLSX)
    df_severity["video_id"] = df_severity["Video Name"].astype(str).str.replace(".mp4", "", regex=False)
    df_severity["video_id"] = df_severity["video_id"].str.zfill(3)

    return df_binary, df_severity


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Load all keypoint sources
    kp_json = load_keypoints_from_json()
    kp_npy = load_keypoints_from_npy()

    # Merge: prefer MediaPipe .npy if available, fallback to JSON
    all_keypoints = {**kp_json, **kp_npy}
    print(f"Total videos with keypoints: {len(all_keypoints)}")

    # Load labels
    df_binary, df_severity = load_labels()

    # Find videos that have both keypoints and at least one label
    binary_ids = set(df_binary["video_id"].values)
    severity_ids = set(df_severity["video_id"].values)
    kp_ids = set(all_keypoints.keys())

    # Use videos that have keypoints AND at least binary label
    valid_ids = sorted(kp_ids & binary_ids)
    print(f"Videos with keypoints + binary labels: {len(valid_ids)}")

    # Build arrays
    X_keypoints_list = []
    X_tabular_list = []
    y_binary_list = []
    y_severity_list = []
    used_ids = []

    for vid in tqdm(valid_ids, desc="Processing sequences"):
        kp = all_keypoints[vid]  # (T, 17, 2)

        # Normalize
        kp_norm = normalize_keypoints(kp)

        # Resample to fixed length
        kp_resampled = resample_sequence(kp_norm, SEQUENCE_LENGTH)  # (130, 17, 2)

        # Flatten keypoints: (130, 17, 2) → (130, 34)
        kp_flat = kp_resampled.reshape(SEQUENCE_LENGTH, -1)

        # Get binary label
        row_b = df_binary[df_binary["video_id"] == vid]
        if row_b.empty:
            continue
        binary_label = int(row_b.iloc[0]["Gait abnormal(golden)"])

        # Get tabular features
        tabular = []
        for col in TABULAR_FEATURE_COLS:
            val = row_b.iloc[0].get(col, 0)
            tabular.append(float(val) if pd.notna(val) else 0.0)
        tabular = np.array(tabular, dtype=np.float32)

        # Get severity label (default to -1 if not available)
        # Then remap from 5-class → 3-class
        row_s = df_severity[df_severity["video_id"] == vid]
        if not row_s.empty:
            sev_val = row_s.iloc[0]["Severity Classification"]
            severity_label_raw = int(sev_val) if pd.notna(sev_val) else -1
        else:
            severity_label_raw = -1
        severity_label = SEVERITY_REMAP.get(severity_label_raw, -1)

        X_keypoints_list.append(kp_flat)
        X_tabular_list.append(tabular)
        y_binary_list.append(binary_label)
        y_severity_list.append(severity_label)
        used_ids.append(vid)

    X_keypoints = np.array(X_keypoints_list, dtype=np.float32)  # (N, 130, 34)
    X_tabular = np.array(X_tabular_list, dtype=np.float32)      # (N, 11)
    y_binary = np.array(y_binary_list, dtype=np.int64)           # (N,)
    y_severity = np.array(y_severity_list, dtype=np.int64)       # (N,)
    video_ids = np.array(used_ids)

    print(f"\nFinal dataset shapes:")
    print(f"  X_keypoints: {X_keypoints.shape}")
    print(f"  X_tabular:   {X_tabular.shape}")
    print(f"  y_binary:    {y_binary.shape} | classes: {np.unique(y_binary, return_counts=True)}")
    print(f"  y_severity:  {y_severity.shape} | classes: {np.unique(y_severity, return_counts=True)}")

    # Normalize tabular features (z-score)
    tab_mean = X_tabular.mean(axis=0)
    tab_std = X_tabular.std(axis=0)
    tab_std[tab_std == 0] = 1.0
    X_tabular = (X_tabular - tab_mean) / tab_std

    # Save normalization stats for inference
    np.save(PROCESSED_DIR / "tabular_mean.npy", tab_mean)
    np.save(PROCESSED_DIR / "tabular_std.npy", tab_std)

    # Train/val/test split (stratified by binary label)
    indices = np.arange(len(y_binary))
    train_idx, temp_idx = train_test_split(
        indices, test_size=(1 - TRAIN_RATIO), stratify=y_binary, random_state=RANDOM_SEED
    )
    val_ratio_adjusted = VAL_RATIO / (1 - TRAIN_RATIO)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=(1 - val_ratio_adjusted), stratify=y_binary[temp_idx], random_state=RANDOM_SEED
    )

    print(f"\nSplit sizes: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # Save everything
    np.save(KEYPOINTS_NPY, X_keypoints)
    np.save(TABULAR_NPY, X_tabular)
    np.save(BINARY_LABELS_NPY, y_binary)
    np.save(SEVERITY_LABELS_NPY, y_severity)
    np.save(VIDEO_IDS_NPY, video_ids)
    np.savez(SPLIT_INDICES_NPY, train=train_idx, val=val_idx, test=test_idx)

    print(f"\nAll data saved to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
