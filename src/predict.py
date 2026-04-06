"""
Predict gait abnormality and severity from a new video.

Supports all 6 trained models:
    - BiLSTM, 1D-CNN (deep learning, sequential)
    - MLP (deep learning, statistical features)
    - Random Forest, XGBoost, SVM (traditional ML)

If the video has tabular gait features in the Excel file, those are used.
Otherwise, zeros (population mean) are used as fallback.

Usage:
    python -m src.predict --video path/to/video.mp4
    python -m src.predict --video path/to/video.mp4 --model xgboost
    python -m src.predict --video path/to/video.mp4 --model all
"""

import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
import joblib
from pathlib import Path

from src.config import (
    MODEL_DIR, PROCESSED_DIR, RESULTS_DIR,
    SEQUENCE_LENGTH, SEVERITY_LABELS, NUM_SEVERITY_CLASSES,
    LABEL_ABNORMAL_XLSX, TABULAR_FEATURE_COLS,
)
from src.extract_keypoints import extract_keypoints_from_video
from src.preprocess import normalize_keypoints, resample_sequence
from src.feature_engineering import extract_statistical_features, combine_features
from src.model import GaitLSTM
from src.model_cnn import GaitCNN1D
from src.model_mlp import GaitMLP
from src.calibrate import calibrate_binary_prob, calibrate_severity_probs, load_calibrator

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AVAILABLE_MODELS = ["BiLSTM", "1D-CNN", "MLP", "random_forest", "xgboost", "svm"]


def lookup_tabular_features(video_name):
    """Try to find tabular gait features for this video from the Excel file.

    Matches by video ID (e.g., "001" from "001_color.mp4").
    Returns numpy array of shape (11,) with z-scored features, or None if not found.
    """
    try:
        if not LABEL_ABNORMAL_XLSX.exists():
            return None

        df = pd.read_excel(LABEL_ABNORMAL_XLSX, sheet_name="Machine automatic")

        # Extract video ID from filename: "001_color.mp4" → "001"
        video_id = video_name.split("_color")[0]
        video_id = video_id.replace(".mp4", "").replace(".avi", "").replace(".mov", "")
        video_id = video_id.zfill(3)  # Pad to 3 digits

        # Match in the Excel file
        df["video_id"] = df["NO."].astype(str).str.replace("_color.json", "", regex=False)
        df["video_id"] = df["video_id"].str.zfill(3)

        row = df[df["video_id"] == video_id]
        if row.empty:
            return None

        # Extract tabular features
        tabular = []
        for col in TABULAR_FEATURE_COLS:
            val = row.iloc[0].get(col, 0)
            tabular.append(float(val) if pd.notna(val) else 0.0)
        tabular = np.array(tabular, dtype=np.float32)

        # Z-score normalize using the same stats from training
        tab_mean = np.load(PROCESSED_DIR / "tabular_mean.npy")
        tab_std = np.load(PROCESSED_DIR / "tabular_std.npy")
        tabular = (tabular - tab_mean) / tab_std

        return tabular

    except Exception as e:
        print(f"  [WARN] Could not load tabular features: {e}")
        return None


def preprocess_video(video_path):
    """Extract keypoints and preprocess a video file.

    Returns dict with all preprocessed formats needed by different models,
    or None if no pose is detected.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        return None

    print(f"Processing: {video_path.name}")
    print("  Extracting keypoints with MediaPipe...")
    keypoints = extract_keypoints_from_video(video_path)  # (T, 17, 2)

    if keypoints.shape[0] == 0:
        print("[ERROR] No pose detected in video. Ensure the person is visible.")
        return None

    print(f"  Extracted {keypoints.shape[0]} frames")

    # Normalize and resample
    kp_norm = normalize_keypoints(keypoints)
    kp_resampled = resample_sequence(kp_norm, SEQUENCE_LENGTH)  # (130, 17, 2)
    kp_flat = kp_resampled.reshape(SEQUENCE_LENGTH, -1)          # (130, 34)

    # Try to look up real tabular features from the Excel file
    tabular = lookup_tabular_features(video_path.name)
    has_tabular = tabular is not None

    if has_tabular:
        print("  Tabular features found in Excel - using real gait parameters")
    else:
        # Fallback: zeros = population mean after z-score
        tab_mean = np.load(PROCESSED_DIR / "tabular_mean.npy")
        tabular = np.zeros(len(tab_mean), dtype=np.float32)
        print("  No tabular features found - using population mean (zeros)")

    # Statistical features for MLP/traditional models
    kp_expanded = kp_flat[np.newaxis, ...]  # (1, 130, 34)
    stat_features = extract_statistical_features(kp_expanded)[0]  # (340,)
    combined = np.concatenate([stat_features, tabular])  # (351,)

    return {
        "kp_flat": kp_flat,
        "tabular": tabular,
        "combined": combined,
        "num_frames": int(keypoints.shape[0]),
        "video_name": video_path.name,
        "has_tabular": has_tabular,
    }


def load_model(model_name):
    """Load a trained model from disk."""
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
        ckpt = torch.load(MODEL_DIR / "1D-CNN_best.pt", map_location=DEVICE)
        state = ckpt["model_state_dict"]

        # Auto-detect architecture from checkpoint keys
        # Try hyperparams stored in checkpoint first
        hp = ckpt.get("hyperparameters", {})
        if hp:
            model = GaitCNN1D(
                initial_filters=hp.get("initial_filters", 64),
                kernel_size=hp.get("kernel_size", 7),
                num_blocks=hp.get("num_blocks", 3),
                dropout=hp.get("dropout", 0.3),
            ).to(DEVICE)
        else:
            # Try common hyperparameter combinations until one matches
            configs = [
                {"initial_filters": 64, "num_blocks": 3, "kernel_size": 7},
                {"initial_filters": 128, "num_blocks": 3, "kernel_size": 5},
                {"initial_filters": 128, "num_blocks": 4, "kernel_size": 5},
                {"initial_filters": 64, "num_blocks": 2, "kernel_size": 7},
                {"initial_filters": 128, "num_blocks": 2, "kernel_size": 5},
                {"initial_filters": 64, "num_blocks": 4, "kernel_size": 7},
                {"initial_filters": 128, "num_blocks": 3, "kernel_size": 7},
                {"initial_filters": 64, "num_blocks": 3, "kernel_size": 5},
                {"initial_filters": 128, "num_blocks": 4, "kernel_size": 7},
                {"initial_filters": 128, "num_blocks": 2, "kernel_size": 7},
            ]
            model = None
            for cfg in configs:
                try:
                    candidate = GaitCNN1D(**cfg).to(DEVICE)
                    candidate.load_state_dict(state)
                    model = candidate
                    print(f"[1D-CNN] Matched architecture: {cfg}")
                    break
                except RuntimeError:
                    continue
            if model is None:
                raise RuntimeError(
                    "Could not find matching architecture for 1D-CNN checkpoint. "
                    "The saved weights don't match any known hyperparameter configuration."
                )

        if model is not None and hp:
            model.load_state_dict(state)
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

    elif model_name in ("random_forest", "xgboost", "svm"):
        model_dir = MODEL_DIR / model_name
        bin_model = joblib.load(model_dir / "binary_model.pkl")
        sev_model = joblib.load(model_dir / "severity_model.pkl")
        return ("traditional", (bin_model, sev_model))

    else:
        raise ValueError(f"Unknown model: {model_name}. Choose from: {AVAILABLE_MODELS}")


def predict_single(model_name, preprocessed):
    """Run prediction with a single model. Returns result dict."""
    model_type, model = load_model(model_name)
    start = time.time()

    bin_logit = None
    sev_logits_np = None

    if model_type == "sequential":
        kp_tensor = torch.FloatTensor(preprocessed["kp_flat"]).unsqueeze(0).to(DEVICE)
        tab_tensor = torch.FloatTensor(preprocessed["tabular"]).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            bin_logits, sev_logits = model(kp_tensor, tab_tensor)
        bin_logit = bin_logits.item()
        sev_logits_np = sev_logits.squeeze(0).cpu().numpy()
        bin_prob = torch.sigmoid(bin_logits).item()
        sev_probs = torch.softmax(sev_logits, dim=1).squeeze(0).cpu().numpy()

    elif model_type == "mlp":
        combined_tensor = torch.FloatTensor(preprocessed["combined"]).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            bin_logits, sev_logits = model(combined_tensor)
        bin_logit = bin_logits.item()
        sev_logits_np = sev_logits.squeeze(0).cpu().numpy()
        bin_prob = torch.sigmoid(bin_logits).item()
        sev_probs = torch.softmax(sev_logits, dim=1).squeeze(0).cpu().numpy()

    elif model_type == "traditional":
        bin_model, sev_model = model
        features = preprocessed["combined"].reshape(1, -1)
        bin_prob = float(bin_model.predict_proba(features)[0, 1])
        sev_probs = sev_model.predict_proba(features)[0]
        if len(sev_probs) < NUM_SEVERITY_CLASSES:
            padded = np.zeros(NUM_SEVERITY_CLASSES)
            padded[:len(sev_probs)] = sev_probs
            sev_probs = padded

    inference_ms = (time.time() - start) * 1000
    sev_class = int(np.argmax(sev_probs))

    # Apply calibration if available
    cal_bin_prob = calibrate_binary_prob(model_name, bin_prob, raw_logit=bin_logit)
    cal_sev_probs = calibrate_severity_probs(model_name, sev_probs, raw_logits=sev_logits_np)
    cal_sev_class = int(np.argmax(cal_sev_probs))

    has_calibration = load_calibrator(model_name, "binary") is not None

    result = {
        "model": model_name,
        "video": preprocessed["video_name"],
        "total_frames": preprocessed["num_frames"],
        "inference_time_ms": round(inference_ms, 1),
        "has_tabular_features": preprocessed.get("has_tabular", False),
        "is_calibrated": has_calibration,
        "binary_prediction": {
            "label": "Abnormal" if bin_prob > 0.5 else "Normal",
            "confidence": round(float(max(bin_prob, 1 - bin_prob)), 4),
            "abnormal_probability": round(float(bin_prob), 4),
            "calibrated_confidence": round(float(max(cal_bin_prob, 1 - cal_bin_prob)), 4),
            "calibrated_abnormal_probability": round(float(cal_bin_prob), 4),
        },
        "severity_prediction": {
            "class": sev_class,
            "label": SEVERITY_LABELS[sev_class],
            "confidence": round(float(sev_probs[sev_class]), 4),
            "calibrated_class": cal_sev_class,
            "calibrated_label": SEVERITY_LABELS[cal_sev_class],
            "calibrated_confidence": round(float(cal_sev_probs[cal_sev_class]), 4),
            "all_probabilities": {
                SEVERITY_LABELS[i]: round(float(sev_probs[i]), 4)
                for i in range(min(len(sev_probs), NUM_SEVERITY_CLASSES))
            },
            "calibrated_probabilities": {
                SEVERITY_LABELS[i]: round(float(cal_sev_probs[i]), 4)
                for i in range(min(len(cal_sev_probs), NUM_SEVERITY_CLASSES))
            },
        },
    }

    return result


def print_result(result):
    """Print prediction results to console."""
    tab_status = "Real gait parameters" if result.get("has_tabular_features") else "Keypoints only (no tabular)"
    cal_status = "Calibrated" if result.get("is_calibrated") else "Uncalibrated"
    print(f"\n{'='*55}")
    print(f"  PREDICTION RESULTS - {result['video']}")
    print(f"  Model: {result['model']} | Inference: {result['inference_time_ms']}ms")
    print(f"  Features: {tab_status} | {cal_status}")
    print(f"{'='*55}")
    print(f"  Gait Status:  {result['binary_prediction']['label']}")
    print(f"  Confidence:   {result['binary_prediction']['confidence']:.1%}")
    if result.get("is_calibrated"):
        cal_conf = result['binary_prediction'].get('calibrated_confidence', 0)
        print(f"  Calibrated:   {cal_conf:.1%}")
    print(f"  Severity:     {result['severity_prediction']['label']}")
    print(f"  Severity Conf:{result['severity_prediction']['confidence']:.1%}")
    if result.get("is_calibrated"):
        cal_sev_conf = result['severity_prediction'].get('calibrated_confidence', 0)
        print(f"  Cal. Sev Conf:{cal_sev_conf:.1%}")
    print(f"\n  Severity Breakdown:")
    for label, prob in result["severity_prediction"]["all_probabilities"].items():
        bar = "#" * int(prob * 30)
        print(f"    {label:24s} {prob:6.1%} {bar}")
    if result.get("is_calibrated"):
        print(f"\n  Calibrated Severity Breakdown:")
        for label, prob in result["severity_prediction"]["calibrated_probabilities"].items():
            bar = "#" * int(prob * 30)
            print(f"    {label:24s} {prob:6.1%} {bar}")
    print(f"{'='*55}")


def predict_video(video_path, model_name="BiLSTM", output_path=None):
    """Full pipeline: preprocess video and predict with chosen model."""
    preprocessed = preprocess_video(video_path)
    if preprocessed is None:
        return None

    if model_name == "all":
        results = []
        for m in AVAILABLE_MODELS:
            try:
                result = predict_single(m, preprocessed)
                results.append(result)
                print_result(result)
            except Exception as e:
                print(f"  [{m}] Error: {e}")
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\nAll results saved to: {output_path}")
        return results
    else:
        result = predict_single(model_name, preprocessed)
        print_result(result)
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(result, f, indent=2)
            print(f"\nResults saved to: {output_path}")
        return result


def main():
    parser = argparse.ArgumentParser(description="Predict gait from a new video")
    parser.add_argument("--video", type=str, required=True, help="Path to video file")
    parser.add_argument("--model", type=str, default="BiLSTM",
                        choices=AVAILABLE_MODELS + ["all"],
                        help="Model to use (default: BiLSTM, or 'all' for comparison)")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save prediction JSON (optional)")
    args = parser.parse_args()

    if args.output is None:
        video_stem = Path(args.video).stem
        suffix = f"_{args.model}" if args.model != "all" else "_all"
        args.output = str(RESULTS_DIR / f"prediction_{video_stem}{suffix}.json")

    predict_video(args.video, args.model, args.output)


if __name__ == "__main__":
    main()
